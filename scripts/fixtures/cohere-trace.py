"""Cohere Transcribe 2.0 Nano bring-up trace from the authors' code.

Runs transformers' CohereAsrV2ForConditionalGeneration (cohere_asr_v2) on the
CPU in F32 with the feature extractor's dither set to 0, and pins what nuclis
checks its CPU reference against: the normalized log-mel features, the
subsampling's rows, the rows after encoder blocks 0, 8, 18 and 23 and after
the final norm, the projector's rows, the timestamp heads' logits, and each
greedy decoding step's five largest logits. Writes one directory per clip and
index.json (shapes, dtypes, SHA-256, rows, versions, token ids and text).

Usage (in .reference/venv-transformers):
  python -I scripts/fixtures/cohere-trace.py CHECKPOINT_DIR OUT_DIR \
      NAME=WAV:LANGUAGE[:SOURCE_JSON] ...
LANGUAGE is a code the model knows; every clip is also decoded with the
language left to the model (prompt <|unklang|>). WAV is 16-bit mono 16 kHz.
"""

# numpy, torch and transformers exist only in .reference/venv-transformers.
# pyright: reportMissingImports=false
import hashlib
import json
import os
import sys
import wave

import numpy as np
import torch
import transformers
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

PINNED_BLOCKS = (0, 8, 18, 23)
EDGE_ROWS = 8
TOP = 5


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_wav(path):
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != 16000:
            raise SystemExit(f"{path}: not 16-bit mono 16 kHz")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / np.float32(32768.0)


class Writer:
    def __init__(self, out, clip):
        self.dir = os.path.join(out, clip)
        os.makedirs(self.dir, exist_ok=True)
        self.clip = clip
        self.arrays = []

    def put(self, name, array, rows=None):
        array = np.ascontiguousarray(array)
        if array.dtype == np.float32:
            dtype = "f32"
        elif array.dtype == np.int32:
            dtype = "i32"
        else:
            raise SystemExit(f"{name}: dtype {array.dtype}")
        file = os.path.join(self.clip, name + "." + dtype)
        path = os.path.join(self.dir, name + "." + dtype)
        array.astype("<" + array.dtype.str[1:]).tofile(path)
        entry = {"name": name, "file": file, "shape": list(array.shape), "dtype": dtype, "sha256": sha256(path)}
        if rows is not None:
            entry["rows"] = [int(r) for r in rows]
        self.arrays.append(entry)


def edge_rows(n):
    return sorted(set(range(min(EDGE_ROWS, n))) | set(range(max(0, n - EDGE_ROWS), n)))


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    checkpoint, out = sys.argv[1], sys.argv[2]
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(checkpoint)
    processor.feature_extractor.dither = 0.0
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32)
    model.eval()
    encoder = model.model.encoder

    captured = {}

    def keep(name):
        def hook(_module, _inputs, output):
            if name not in captured:
                captured[name] = (output[0] if isinstance(output, tuple) else output).detach().clone()

        return hook

    encoder.subsampler.register_forward_hook(keep("subsampling"))
    for b in PINNED_BLOCKS:
        encoder.layers[b].register_forward_hook(keep(f"block{b}"))
    encoder.out_norm.register_forward_hook(keep("final"))
    model.model.multi_modal_projector.register_forward_hook(keep("projector"))

    os.makedirs(out, exist_ok=True)
    clips = []
    for spec in sys.argv[3:]:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        wav, language = parts[0], parts[1]
        source = json.loads(open(parts[2]).read()) if len(parts) > 2 else None
        samples = read_wav(wav)
        writer = Writer(out, name)
        decodes = {}
        for prompt_language in (language, None):
            captured.clear()
            inputs = processor.apply_transcription_request(
                audio=samples, language=prompt_language, transcript_mode="verbatim", sampling_rate=16000
            )
            if inputs["audio_chunk_index"] != [(0, None)]:
                raise SystemExit(f"{name}: chunked; the trace pins clips of one chunk")
            with torch.no_grad():
                result = model.generate(
                    input_features=inputs["input_features"],
                    attention_mask=inputs["attention_mask"],
                    decoder_input_ids=inputs["decoder_input_ids"],
                    return_alignment_logits=True,
                    output_logits=True,
                    do_sample=False,
                    num_beams=1,
                )
            prompt = inputs["decoder_input_ids"][0].tolist()
            sequence = result.sequences[0].tolist()
            logits = torch.stack(result.logits, dim=1)[0]  # (steps, vocab)
            top = torch.topk(logits, TOP, dim=-1)
            key = prompt_language or "auto"
            decodes[key] = {
                "prompt": prompt,
                "ids": sequence[len(prompt) :],
                "steps": logits.shape[0],
                "text": processor.decode(result.sequences[0], skip_special_tokens=True),
            }
            writer.put(f"top_ids_{key}", top.indices.to(torch.int32).numpy())
            writer.put(f"top_logits_{key}", top.values.numpy().astype(np.float32))
            if prompt_language is None:
                continue

            features = inputs["input_features"][0].numpy()
            valid = int(inputs["attention_mask"][0].sum())
            writer.put("features", features)
            rows = captured["final"].shape[1]
            pinned = edge_rows(rows)
            for stage in ("subsampling", *[f"block{b}" for b in PINNED_BLOCKS], "final", "projector"):
                writer.put(stage, captured[stage][0, pinned].numpy(), rows=pinned)
            ctc = result.alignment_logits.word_timestamp_logits[0]
            ctc_top = torch.topk(ctc, TOP, dim=-1)
            writer.put("ctc_top_ids", ctc_top.indices.to(torch.int32).numpy())
            writer.put("ctc_top_logits", ctc_top.values.numpy().astype(np.float32))
            writer.put("boundary", result.alignment_logits.word_boundary_logits[0].numpy())
            clip = {
                "name": name,
                "wav": os.path.relpath(os.path.abspath(wav), os.path.abspath(out)),
                "wav_sha256": sha256(wav),
                "samples": int(samples.shape[0]),
                "frames": int(features.shape[0]),
                "valid_frames": valid,
                "rows": int(rows),
                "language": language,
            }
            if source is not None:
                clip["source"] = source
        clip["arrays"] = writer.arrays
        clip["decodes"] = decodes
        clips.append(clip)
        print(name, {k: v["text"] for k, v in decodes.items()})

    config = os.path.join(checkpoint, "config.json")
    index = {
        "$comment": "Cohere Transcribe 2.0 Nano bring-up trace: scripts/fixtures/cohere-trace.py. Arrays are little-endian, row-major; rows names the encoder rows pinned. top_ids_X, top_logits_X: each greedy step's five largest logits, largest first, under the prompt language X (auto: <|unklang|>). ctc_top_*: the word timestamp head's five largest logits per encoder row; boundary: the word boundary head's two logits per feature frame.",
        "model": {
            "repository": "CohereLabs/cohere-transcribe-2.0-nano",
            "revision": "d99838e261282b5198596c33d7a106ca66230ff0",
            "sha256": sha256(os.path.join(checkpoint, "model.safetensors")),
            "config_sha256": sha256(config),
        },
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "dither": 0.0,
        "clips": clips,
    }
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(index, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
