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

  python -I scripts/fixtures/cohere-trace.py --times CHECKPOINT_DIR OUT_DIR \
      NAME=WAV:LANGUAGE[:SOURCE_JSON] ...

writes OUT_DIR/times.json alone (torchaudio needed): per clip and prompt the
words align_word_timestamps times in the text generate returned, with their
CTC labels, and the labels of the sentences in LABEL_TEXTS.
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


# Texts whose words and labels are pinned without audio, by language: what the
# alignment tokenizer's normalizer and BPE do that a token-by-token map does
# not (capitals, "ß", the final sigma, decimals, symbols, byte fallback).
LABEL_TEXTS = [
    ("en", "Well, I'd pay $3.50 (or 1,200.75) for version 2.0 -- wouldn't you?"),
    ("en", "The U.S.A. e-mail: info@example.com, 50% off... #1 AT&T"),
    ("de", "Die Straße in Österreich ist 12,5 km lang – Grüße aus Köln!"),
    ("fr", "L'Œuvre d'Émile coûte 3,20 €, n'est-ce pas ?"),
    ("es", "¿Dónde están los Estados Unidos? ¡Aquí, señor Ñúñez!"),
    ("it", "Perché l'Unione Europea è così? È già il 25 aprile."),
    ("pt", "A Comissão Europeia e a União: não há opções."),
    ("nl", "Zo'n 's-Hertogenbosch, zei IJsbrand."),
    ("pl", "Źródło, Łódź i Żółć są w Świętokrzyskiem."),
    ("el", "Ο Οδυσσέας και οι Έλληνες της Ευρωπαϊκής Ένωσης."),
    ("el", "Στις 5 Μαΐου πραΰνω τον θυμό. Τῶν ἀνθρώπων τῇ ᾠδῇ."),
    ("es", "El n.º 5, la 1.ª vez, 10 m² y 3.½ tazas."),
    ("pt", "A 2ª Guerra, o 3º lugar, H₂O, x³ e ¾ de 25 ℃."),
    ("en", "Acme™ № 7: ⅔ cup, 2⁵, and ＡＢＣ１２．５."),
    ("vi", "Ở Việt Nam, Ổ khóa và Đường Ấn Độ rất đẹp."),
    ("ko", "안녕하세요, 저는 3.5킬로미터를 뛰었습니다. 뷁!"),
    ("ar", "أهلاً وسهلاً، كيف حالُكَ؟ عندي meeting الساعة 10:30."),
    ("ar", "قال: «مُحَمَّدٌ» ذهب إلى القاهرة ٣٫٥ مرات ؟"),
    ("ja", "東京タワーは333メートル、つまり0.333kmです。「AI と ML」の話。"),
    ("zh", "他说：“龘字很难写”，价格是3.14元。OK吗？"),
    (None, "これは日本語です。"),
    (None, "This is mostly English, 日本."),
    ("en", "... -- !?"),
]


# Texts too long for the first clip: its own this many times over (one fits, one
# needs the rows cut in two, one cannot be aligned), and 100 short words that
# have no room for the shortest word and keep the CTC head's times.
GIVEN_REPEATS = (4, 6, 9)
GIVEN_SHORT = " ".join(["a", "be"] * 50)


def path_of(processor, text, logits, mask, language):
    """The CTC path _align_row takes for `text`, with the F32 log probabilities it is taken on."""
    from torchaudio.functional import forced_align, merge_tokens

    blank = processor.alignment_tokenizer.convert_tokens_to_ids(processor.word_start_token)
    rows = -(-int(mask[0].sum()) // processor.subsampling_factor)
    _, labels, repeats = processor._alignment_targets(text, language)
    steps = next(n for n in (1, 2) if rows * n >= len(labels) + repeats)
    log_probs = logits.word_timestamp_logits[0, :rows].detach().float().log_softmax(-1).cpu()
    path, scores = forced_align(log_probs.repeat_interleave(steps, dim=0)[None], torch.tensor([labels]), blank=blank)
    columns = sorted(set(labels)) + [blank]
    return {
        "columns": columns,
        "steps": steps,
        "log_probs": log_probs[:, columns].tolist(),
        "spans": [[s.start, s.end] for s in merge_tokens(path[0], scores[0], blank=blank)],
    }


def given(processor, text, logits, mask, language):
    aligned = processor.align_word_timestamps(text, logits, mask, language=language)
    if aligned["unaligned_words"]:
        return {"text": text, "source": "none", "words": []}
    source = "ctc" if aligned["alignment_error"] else "boundary"
    entry = {"text": text, "source": source, "words": words_of(processor, aligned, text, language)}
    if source == "ctc":
        entry["path"] = path_of(processor, text, logits, mask, language)
    return entry


def label_words(processor, text, language):
    """Each word of `text` with its labels, as the text writes it: the processor gives its NFKC ("n.o" for "n.º")."""
    no_space = language in ("ja", "zh") or (language is None and is_chinese_or_japanese(text))
    words = processor._map_to_ctc_labels(text, no_space)
    written = [w for w, _ in words]
    if not no_space and len(text.split()) == len(words):
        written = text.split()
    return [{"text": w, "labels": ids} for w, (_, ids) in zip(written, words) if ids]


def words_of(processor, aligned, text, language):
    no_space = language in ("ja", "zh") or (language is None and is_chinese_or_japanese(text))
    words = [(w, labels) for w, labels in processor._map_to_ctc_labels(text, no_space) if labels]
    timed = aligned["chunks"]
    if [w for w, _ in words] != [c["text"] for c in timed]:
        raise SystemExit(f"{text}: not every word was timed")
    return [
        {"text": w, "labels": labels, "start": round(c["timestamp"][0] * 100), "end": round(c["timestamp"][1] * 100)}
        for (w, labels), c in zip(words, timed)
    ]


def is_chinese_or_japanese(text):
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as processing

    return processing._is_chinese_or_japanese_script(text)


def times(checkpoint, out, specs):
    import torchaudio

    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(checkpoint)
    processor.feature_extractor.dither = 0.0
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32)
    model.eval()
    clips = []
    for spec in specs:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        wav, language = parts[0], parts[1]
        samples = read_wav(wav)
        prompts = {}
        fitted = []
        for prompt_language in (language, None):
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
                    do_sample=False,
                    num_beams=1,
                )
            text = processor.decode(result.sequences[0], skip_special_tokens=True)
            aligned = processor.align_word_timestamps(
                text, result.alignment_logits, inputs["attention_mask"], language=prompt_language
            )
            if aligned["unaligned_words"] or aligned["alignment_error"]:
                raise SystemExit(f"{name}: {aligned['alignment_error']}")
            if not clips and prompt_language:
                texts = [" ".join([text] * n) for n in GIVEN_REPEATS] + [GIVEN_SHORT]
                fitted = [
                    given(processor, t, result.alignment_logits, inputs["attention_mask"], prompt_language)
                    for t in texts
                ]
                print(name, [(len(g["words"]), sum(len(w["labels"]) for w in g["words"]), g["source"]) for g in fitted])
            prompts[prompt_language or "auto"] = {
                "text": text,
                "words": words_of(processor, aligned, text, prompt_language),
            }
        clip = {
            "name": name,
            "wav": os.path.relpath(os.path.abspath(wav), os.path.abspath(out)),
            "wav_sha256": sha256(wav),
            "samples": int(samples.shape[0]),
            "language": language,
            "prompts": prompts,
        }
        if fitted:
            clip["given"] = fitted
        if len(parts) > 2:
            clip["source"] = json.loads(open(parts[2]).read())
        clips.append(clip)
        print(name, {k: [(w["text"], w["start"], w["end"]) for w in v["words"]] for k, v in prompts.items()})
    labels = [
        {"language": language, "text": text, "words": label_words(processor, text, language)}
        for language, text in LABEL_TEXTS
    ]
    index = {
        "$comment": "Cohere Transcribe 2.0 Nano word times: scripts/fixtures/cohere-trace.py --times. Per clip and prompt language (auto: <|unklang|>), the text generate returned and align_word_timestamps's words: CTC labels, start and end in 10 ms frames. given: texts aligned to the clip though it does not say them, with where the times come from; path, for times kept from the CTC head: the F32 log probabilities by row (columns: labels, the blank last), the steps each row is cut in, and forced_align's span of each label in steps. labels: the words of texts without audio. Words without a label are left out, as the processor leaves them out.",
        "model": {
            "repository": "CohereLabs/cohere-transcribe-2.0-nano",
            "revision": "d99838e261282b5198596c33d7a106ca66230ff0",
            "sha256": sha256(os.path.join(checkpoint, "model.safetensors")),
            "alignment_tokenizer_sha256": sha256(os.path.join(checkpoint, "alignment_tokenizer", "tokenizer.json")),
        },
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "numpy": np.__version__,
        "dither": 0.0,
        "clips": clips,
        "labels": labels,
    }
    with open(os.path.join(out, "times.json"), "w") as f:
        json.dump(index, f, indent=1, ensure_ascii=False)
        f.write("\n")


def main():
    if len(sys.argv) > 4 and sys.argv[1] == "--times":
        return times(sys.argv[2], sys.argv[3], sys.argv[4:])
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
