#!/usr/bin/env python3
"""Generate pinned F32 module fixtures for Qwen4 35B-A3B from upstream
Hugging Face `transformers` (`qwen4_moe`) using weights decoded from the pinned
GGUF shard set by nuclis's own CPU decoders (`zig build dump-tensor`).

Run once inside the throwaway `.zig-cache/qwen4-ref/` virtual environment
(Python 3.12, CPU `torch`, `transformers` at the pinned `5.26.0.dev0` commit).
The script stays in the tree as the reproducible provenance record; the virtual
environment and decoded weight scratch directory live under `.zig-cache/` and
are never committed.

Deterministic inputs use a cross-language SplitMix64 generator producing exact
dyadic F32 values in `[-1.0, 1.0)`:
    u = splitmix64(seed ^ ((row * 0x9E3779B97F4A7C15 + col) & 0xFFFFFFFFFFFFFFFF))
    val = float32((u >> 40) * (1.0 / 8388608.0) - 1.0)
Every generated input's SHA-256 is recorded in the fixture JSON so Zig tests can
verify bit-exact input reconstruction without committing multi-megabyte inputs.

Usage:
    .zig-cache/qwen4-ref/bin/python scripts/fixtures/qwen4-modules.py \\
        --model ~/.nuclis/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \\
        --config .zig-cache/qwen4-ref/config.json \\
        --out tests/fixtures/qwen4-modules
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
import torch  # type: ignore[import-not-found]
import torch.nn.functional as F  # type: ignore[import-not-found]
import transformers  # type: ignore[import-not-found]
from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]
from transformers.masking_utils import (  # type: ignore[import-not-found]
    build_attention_mask_from_topk,
    create_compression_mask,
)
from transformers.models.qwen4_moe.configuration_qwen4_moe import (  # type: ignore[import-not-found]
    Qwen4MoeConfig,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # type: ignore[import-not-found]
    Qwen4MoeTextAttention,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextNGramEmbedding,
    Qwen4MoeTextPLELayer,
    Qwen4MoeTextQSAIndexer,
    Qwen4MoeTextRMSNorm,
    Qwen4MoeTextRotaryEmbedding,
    Qwen4MoeTextTopKRouter,
    _build_layer_multipliers,
    apply_rotary_pos_emb,
    eager_attention_forward,
    prepare_compression_groups,
    select_topk_indices,
)

SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
ROW_STRIDE = 0x9E3779B97F4A7C15


def splitmix64_array(seed: int, rows: int, cols: int) -> np.ndarray:
    """Exact dyadic F32 matrix in [-1.0, 1.0) identical in Python and Zig."""
    r = np.arange(rows, dtype=np.uint64)[:, None]
    c = np.arange(cols, dtype=np.uint64)[None, :]
    x = np.uint64(seed) ^ (r * np.uint64(ROW_STRIDE) + c)
    x = x + np.uint64(SPLITMIX_GAMMA)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(SPLITMIX_M1)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(SPLITMIX_M2)
    x = x ^ (x >> np.uint64(31))
    mant = (x >> np.uint64(40)).astype(np.float32)
    return mant * np.float32(1.0 / 8388608.0) - np.float32(1.0)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def f32_bytes(arr: np.ndarray | torch.Tensor) -> bytes:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().to(torch.float32).contiguous().numpy()
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite values detected in array of shape {arr.shape}")
    return arr.astype("<f4", copy=False).tobytes()


class PackedF32:
    """Packs named little-endian F32 tensors into one `.f32` file with a JSON index."""

    def __init__(self) -> None:
        self._chunks: list[bytes] = []
        self._offset = 0
        self.index: dict[str, dict[str, Any]] = {}

    def add(self, name: str, arr: np.ndarray | torch.Tensor) -> None:
        if isinstance(arr, torch.Tensor):
            np_arr = arr.detach().cpu().to(torch.float32).contiguous().numpy()
        else:
            np_arr = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(np_arr).all():
            raise ValueError(f"non-finite values in tensor {name!r} shape={np_arr.shape}")
        raw = np_arr.astype("<f4", copy=False).tobytes()
        self.index[name] = {
            "offset_bytes": self._offset,
            "bytes": len(raw),
            "shape": list(np_arr.shape),
            "elements": int(np_arr.size),
            "sha256": sha256_bytes(raw),
        }
        self._chunks.append(raw)
        self._offset += len(raw)

    def write(self, path: Path) -> str:
        blob = b"".join(self._chunks)
        path.write_bytes(blob)
        return sha256_bytes(blob)


def dump_weights(model_path: Path, dump_bin: list[str], manifest: list[dict[str, Any]], work_dir: Path) -> None:
    manifest_path = work_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    cmd = [*dump_bin, str(model_path), "--manifest", str(manifest_path)]
    subprocess.run(cmd, check=True)


def load_f32(path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    arr = np.fromfile(path, dtype="<f4").copy()
    expected = math.prod(shape)
    if arr.size != expected:
        raise ValueError(f"{path}: expected {expected} floats for shape {shape}, got {arr.size}")
    return torch.from_numpy(arr.reshape(shape))


def load_norm_into_hf(norm: Qwen4MoeTextRMSNorm, gguf_weight: torch.Tensor) -> None:
    """GGUF stores +1-folded weights; HF Qwen4MoeTextRMSNorm applies (1 + weight)."""
    with torch.no_grad():
        norm.weight.copy_(gguf_weight - 1.0)


def build_meta_ngram_embedding(cfg: Any, layer_idx: int = 1, ple_layer_index: int = 0) -> Qwen4MoeTextNGramEmbedding:
    """Construct Qwen4MoeTextNGramEmbedding without allocating its 82 GB table."""
    with torch.device("meta"):
        emb = Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx=layer_idx, ple_layer_index=ple_layer_index)
    mults = _build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed)
    emb.layer_multipliers = torch.nn.Buffer(mults)
    emb.ngram_heads_vocab_sizes = torch.nn.Buffer(torch.tensor(emb.head_vocab_sizes, dtype=torch.long))
    emb.ngram_heads_offsets = torch.nn.Buffer(torch.tensor(emb.head_offsets, dtype=torch.long))
    return emb


def compute_ngram_row_ids(emb: Qwen4MoeTextNGramEmbedding, token_ids: list[int]) -> list[list[int]]:
    """Run upstream Qwen4MoeTextNGramEmbedding hash logic (exact int64)."""
    ids = torch.tensor([token_ids], dtype=torch.long)
    previous_context = ids.new_full((1, emb.context_len), emb.eos_token_id)
    token_history = torch.cat([previous_context, ids], dim=-1)
    shifted = [emb._shift_right_ignore_eos(token_history, shift) for shift in range(emb.ngram_size)]
    blocks = []
    for ngram in range(2, emb.ngram_size + 1):
        start_idx = (ngram - 2) * emb.heads_per_ngram
        end_idx = start_idx + emb.heads_per_ngram
        mixed_ids = shifted[0] * emb.layer_multipliers[0]
        for pos in range(1, ngram):
            mixed_ids = torch.bitwise_xor(mixed_ids, shifted[pos] * emb.layer_multipliers[pos])
        head_vocab_sizes = emb.ngram_heads_vocab_sizes[start_idx:end_idx]
        head_offsets = emb.ngram_heads_offsets[start_idx:end_idx]
        ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
        blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
    rows = torch.cat(blocks, dim=-1)[:, -ids.shape[1] :][0]
    return rows.tolist()


class IndexedRowLookup(torch.nn.Module):
    """Drop-in replacement for nn.Embedding holding only the rows used in a test."""

    def __init__(self, row_map: dict[int, torch.Tensor]) -> None:
        super().__init__()
        self._row_map = row_map
        self.weight = torch.nn.Parameter(torch.zeros(1, 1), requires_grad=False)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.reshape(-1).tolist()
        gathered = torch.stack([self._row_map[int(idx)] for idx in flat], dim=0)
        return gathered.reshape(*indices.shape, -1)


def generate_engram_hash(cfg: Any, out_dir: Path) -> dict[str, Any]:
    emb = build_meta_ngram_embedding(cfg)
    cases = {
        "plain": [9707, 11, 1265, 279, 1083, 198, 220, 16],
        "cross_eos": [100, 200, 300, 248044, 400, 500, 600, 248044, 248044, 700],
        "with_image": [10, 248053, 248056, 248056, 248056, 248054, 20],
        "prefix_3": [151644, 872, 198],
    }
    results = {}
    for name, toks in cases.items():
        results[name] = {
            "token_ids": toks,
            "table_rows": compute_ngram_row_ids(emb, toks),
        }
    # Verify reset is strictly AFTER EOS: at pos 3 (token 248044), shifted[1] == 300,
    # whereas at pos 4 (token 400), shifted[1] == 248044 (fresh segment).
    eos_rows = results["cross_eos"]["table_rows"]
    fresh_400 = compute_ngram_row_ids(emb, [400])[0]
    if eos_rows[4] != fresh_400:
        raise AssertionError("expected token immediately after EOS to hash identically to position 0")
    eos_alone = compute_ngram_row_ids(emb, [248044])[0]
    if eos_rows[3] == eos_alone:
        raise AssertionError("expected EOS token itself to still hash with its preceding segment")

    payload = {
        "module": "Qwen4MoeTextNGramEmbedding",
        "eos_token_id": int(emb.eos_token_id),
        "image_token_id": 248056,
        "ngram_size": int(emb.ngram_size),
        "heads_per_ngram": int(emb.heads_per_ngram),
        "layer_multipliers": emb.layer_multipliers.tolist(),
        "head_offsets": emb.head_offsets,
        "head_vocab_sizes": emb.head_vocab_sizes,
        "reset_semantics": "after_eos",
        "cases": results,
    }
    (out_dir / "engram-hash.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def generate_engram_block(
    cfg: Any,
    model_path: Path,
    dump_bin: list[str],
    weights_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    # 10 positions so dilation=3, kernel=4 hits all 4 taps (0, -3, -6, -9),
    # with EOS at pos 3 (proving conv1d does NOT reset on EOS) and image id at pos 6.
    token_ids = [9707, 11, 1265, 248044, 400, 500, 248056, 700, 800, 900]
    seed = 0x5157_454E_0001
    hidden_in_np = splitmix64_array(seed, len(token_ids), cfg.hc_count * cfg.hidden_size)
    hidden_in = torch.from_numpy(hidden_in_np).unsqueeze(0)  # [1, 10, 8192]

    emb_meta = build_meta_ngram_embedding(cfg)
    table_rows = compute_ngram_row_ids(emb_meta, token_ids)
    unique_rows = sorted({r for pos_rows in table_rows for r in pos_rows})

    rows_file = weights_dir / "engram_selected_rows.f32"
    dump_weights(
        model_path,
        dump_bin,
        [{"tensor": "per_layer_token_embd.weight", "out": str(rows_file), "rows": unique_rows}],
        weights_dir,
    )
    decoded_rows = load_f32(rows_file, (len(unique_rows), 128))
    row_map = {row_id: decoded_rows[i] for i, row_id in enumerate(unique_rows)}

    with torch.device("meta"):
        ple = Qwen4MoeTextPLELayer(cfg, layer_idx=1, ple_layer_index=0)
    # Detach the 82 GB meta n-gram table BEFORE `to_empty(device="cpu")` so
    # materializing the small PLE weights never requests an 82 GB CPU allocation.
    ple.ple_embedding = torch.nn.Module()  # type: ignore[assignment]
    ple = ple.to_empty(device="cpu")
    ple.ple_embedding = emb_meta
    ple.ple_embedding.ngram_embedding = IndexedRowLookup(row_map)

    with torch.no_grad():
        ple.key_proj.weight.copy_(load_f32(weights_dir / "blk1_ple_key.f32", (8192, 2048)))
        ple.value_proj.weight.copy_(load_f32(weights_dir / "blk1_ple_value.f32", (2048, 2048)))
        ple.conv1d.weight.copy_(load_f32(weights_dir / "blk1_ple_conv1d.f32", (8192, 4)).unsqueeze(1))
    load_norm_into_hf(ple.norm_key, load_f32(weights_dir / "blk1_ple_norm_key.f32", (8192,)))
    load_norm_into_hf(ple.norm_query, load_f32(weights_dir / "blk1_ple_norm_query.f32", (8192,)))
    load_norm_into_hf(ple.norm_conv, load_f32(weights_dir / "blk1_ple_norm_conv.f32", (8192,)))
    ple.eval()

    ids_t = torch.tensor([token_ids], dtype=torch.long)
    with torch.no_grad():
        embeddings = ple.ple_embedding(ids_t, cache=None)  # [1, 10, 2048]
        key_normed = ple.norm_key(ple.key_proj(embeddings)).unflatten(-1, (cfg.hc_count, cfg.hidden_size))
        value = ple.value_proj(embeddings)  # [1, 10, 2048]
        query_normed = ple.norm_query(hidden_in).unflatten(-1, (cfg.hc_count, cfg.hidden_size))
        raw_s = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(cfg.hidden_size)
        gate_pre = raw_s.abs().clamp_min(1e-6).sqrt() * raw_s.sign()
        gate_sig = torch.sigmoid(gate_pre)  # [1, 10, 4, 1]
        gated_value = (gate_sig * value.unsqueeze(-2)).flatten(-2)  # [1, 10, 8192]
        gated_value_normed = ple.norm_conv(gated_value)
        conv_out = ple._short_conv(gated_value_normed, cache=None)
        ple_out_direct = ple(hidden_in, ids_t, cache=None)
        max_manual_diff = float((ple_out_direct - (gated_value + conv_out)).abs().max().item())
        if max_manual_diff > 1e-6:
            raise AssertionError(f"PLE decomposition mismatch: {max_manual_diff}")
        hidden_out = hidden_in + ple_out_direct

        # Cross-check step-by-step cached decode parity (confirming 9-row dilated conv state).
        cache = DynamicCache(config=cfg)
        step_outs = []
        for t in range(len(token_ids)):
            step_out = ple(hidden_in[:, t : t + 1, :], ids_t[:, t : t + 1], cache=cache)
            step_outs.append(step_out)
        cached_ple_out = torch.cat(step_outs, dim=1)
        cached_max_diff = float((cached_ple_out - ple_out_direct).abs().max().item())
        if cached_max_diff > 1e-5:
            raise AssertionError(f"PLE cached decode mismatch: {cached_max_diff}")

        # Verify conv_out at pos 6 depends on pos 0 (before EOS at pos 3), proving conv does not reset on EOS.
        ids_alt = list(token_ids)
        ids_alt[0] = 42
        rows_alt = compute_ngram_row_ids(emb_meta, ids_alt)
        extra_rows = sorted({r for pos_rows in rows_alt for r in pos_rows} - set(row_map))
        if extra_rows:
            alt_file = weights_dir / "engram_alt_rows.f32"
            dump_weights(
                model_path,
                dump_bin,
                [{"tensor": "per_layer_token_embd.weight", "out": str(alt_file), "rows": extra_rows}],
                weights_dir,
            )
            alt_dec = load_f32(alt_file, (len(extra_rows), 128))
            for i, r in enumerate(extra_rows):
                row_map[r] = alt_dec[i]
        ple_out_alt = ple(hidden_in, torch.tensor([ids_alt], dtype=torch.long), cache=None)
        cross_eos_conv_delta_pos6 = float((ple_out_alt[0, 6] - ple_out_direct[0, 6]).abs().max().item())
        if cross_eos_conv_delta_pos6 <= 0.0:
            raise AssertionError("expected ple_conv1d at pos 6 to reflect pos 0 across EOS at pos 3")

    packed = PackedF32()
    packed.add("hidden_in", hidden_in[0])
    packed.add("embeddings", embeddings[0])
    packed.add("value", value[0])
    packed.add("gate", gate_sig[0, :, :, 0])
    packed.add("gated_value", gated_value[0])
    packed.add("conv_out", conv_out[0])
    packed.add("ple_out", ple_out_direct[0])
    packed.add("hidden_out", hidden_out[0])
    bin_sha = packed.write(out_dir / "engram-block.f32")

    meta = {
        "module": "Qwen4MoeTextPLELayer",
        "block": 1,
        "dtype": "f32",
        "data_file": "engram-block.f32",
        "data_sha256": bin_sha,
        "input_spec": {
            "generator": "splitmix64_dyadic_f32",
            "seed": seed,
            "shape": [len(token_ids), cfg.hc_count * cfg.hidden_size],
            "sha256": packed.index["hidden_in"]["sha256"],
        },
        "token_ids": token_ids,
        "table_rows": table_rows,
        "conv_dilation": int(ple.conv1d.dilation[0]),
        "conv_kernel_size": int(ple.conv1d.kernel_size[0]),
        "conv_state_rows": int(ple.short_conv_state_len),
        "conv_resets_on_eos": False,
        "cross_eos_conv_delta_pos6": cross_eos_conv_delta_pos6,
        "step_decode_max_abs_diff": cached_max_diff,
        "tensors": packed.index,
    }
    (out_dir / "engram-block.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def generate_hc_block(cfg: Any, weights_dir: Path, out_dir: Path) -> dict[str, Any]:
    seq_len = 4
    seed_h = 0x5157_454E_0002
    seed_a = 0x5157_454E_0003
    seed_f = 0x5157_454E_0004
    h_in = torch.from_numpy(splitmix64_array(seed_h, seq_len, 8192)).unsqueeze(0)
    attn_out = torch.from_numpy(splitmix64_array(seed_a, seq_len, 2048)).unsqueeze(0)
    ffn_out = torch.from_numpy(splitmix64_array(seed_f, seq_len, 2048)).unsqueeze(0)

    hc_attn = Qwen4MoeTextGatedResidual(cfg, use_combine=True).float().eval()
    hc_ffn = Qwen4MoeTextGatedResidual(cfg, use_combine=True).float().eval()
    hc_head = Qwen4MoeTextGatedResidual(cfg, use_combine=False).float().eval()

    attn_di = load_f32(weights_dir / "blk0_hc_attn_down_inject.f32", (260, 8192))
    ffn_di = load_f32(weights_dir / "blk0_hc_ffn_down_inject.f32", (260, 8192))
    with torch.no_grad():
        load_norm_into_hf(hc_attn.hc_norm, load_f32(weights_dir / "blk0_hc_attn_norm.f32", (8192,)))
        hc_attn.input_mix_weight_down.weight.copy_(attn_di[:256])
        assert hc_attn.block_inject_weight is not None
        hc_attn.block_inject_weight.weight.copy_(attn_di[256:])
        hc_attn.input_mix_weight_up.weight.copy_(load_f32(weights_dir / "blk0_hc_attn_up.f32", (8192, 256)))

        load_norm_into_hf(hc_ffn.hc_norm, load_f32(weights_dir / "blk0_hc_ffn_norm.f32", (8192,)))
        hc_ffn.input_mix_weight_down.weight.copy_(ffn_di[:256])
        assert hc_ffn.block_inject_weight is not None
        hc_ffn.block_inject_weight.weight.copy_(ffn_di[256:])
        hc_ffn.input_mix_weight_up.weight.copy_(load_f32(weights_dir / "blk0_hc_ffn_up.f32", (8192, 256)))

        load_norm_into_hf(hc_head.hc_norm, load_f32(weights_dir / "output_hc_norm.f32", (8192,)))
        hc_head.input_mix_weight_down.weight.copy_(load_f32(weights_dir / "output_hc_down.f32", (256, 8192)))
        hc_head.input_mix_weight_up.weight.copy_(load_f32(weights_dir / "output_hc_up.f32", (8192, 256)))

        attn_mixed, attn_hyper, attn_alpha = hc_attn(h_in)
        after_attn = attn_hyper + (attn_out.unsqueeze(-2) * attn_alpha.unsqueeze(-1)).flatten(-2)

        ffn_mixed, ffn_hyper, ffn_alpha = hc_ffn(after_attn)
        after_ffn = ffn_hyper + (ffn_out.unsqueeze(-2) * ffn_alpha.unsqueeze(-1)).flatten(-2)

        head_input = hc_head(after_ffn)

    packed = PackedF32()
    packed.add("hidden_in", h_in[0])
    packed.add("attn_layer_out", attn_out[0])
    packed.add("ffn_layer_out", ffn_out[0])
    packed.add("attn_mixed_in", attn_mixed[0])
    packed.add("attn_inject_alpha", attn_alpha[0])
    packed.add("after_attn_streams", after_attn[0])
    packed.add("ffn_mixed_in", ffn_mixed[0])
    packed.add("ffn_inject_alpha", ffn_alpha[0])
    packed.add("after_ffn_streams", after_ffn[0])
    packed.add("head_input", head_input[0])
    bin_sha = packed.write(out_dir / "hc-block.f32")

    meta = {
        "module": "Qwen4MoeTextGatedResidual",
        "block": 0,
        "dtype": "f32",
        "data_file": "hc-block.f32",
        "data_sha256": bin_sha,
        "seeds": {"hidden_in": seed_h, "attn_layer_out": seed_a, "ffn_layer_out": seed_f},
        "tensors": packed.index,
    }
    (out_dir / "hc-block.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def generate_indexer_and_sparse_attn(
    cfg: Any, weights_dir: Path, out_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    seq_len = 3000
    seed = 0x5157_454E_0005
    probe_positions = [500, 2100, 2600, 2602, 2999]

    hidden_np = splitmix64_array(seed, seq_len, 2048)
    input_sha = sha256_bytes(f32_bytes(hidden_np))
    hidden = torch.from_numpy(hidden_np).unsqueeze(0)  # [1, 3000, 2048]

    cfg._attn_implementation = "eager"
    rotary = Qwen4MoeTextRotaryEmbedding(cfg).float().eval()
    attn = Qwen4MoeTextAttention(cfg, layer_idx=3).float().eval()
    indexer: Qwen4MoeTextQSAIndexer = attn.indexer

    idx_q_w = load_f32(weights_dir / "blk3_indexer_q_proj.f32", (512, 2048))
    idx_k_w = load_f32(weights_dir / "blk3_indexer_k_proj.f32", (128, 2048))
    with torch.no_grad():
        indexer.index_qk_proj.weight.copy_(torch.cat([idx_q_w, idx_k_w], dim=0))
        load_norm_into_hf(indexer.q_layernorm, load_f32(weights_dir / "blk3_indexer_q_norm.f32", (128,)))
        load_norm_into_hf(indexer.k_layernorm, load_f32(weights_dir / "blk3_indexer_k_norm.f32", (128,)))

        attn.q_proj.weight.copy_(load_f32(weights_dir / "blk3_attn_q.f32", (8192, 2048)))
        attn.k_proj.weight.copy_(load_f32(weights_dir / "blk3_attn_k.f32", (512, 2048)))
        attn.v_proj.weight.copy_(load_f32(weights_dir / "blk3_attn_v.f32", (512, 2048)))
        attn.o_proj.weight.copy_(load_f32(weights_dir / "blk3_attn_output.f32", (2048, 4096)))
        load_norm_into_hf(attn.q_norm, load_f32(weights_dir / "blk3_attn_q_norm.f32", (256,)))
        load_norm_into_hf(attn.k_norm, load_f32(weights_dir / "blk3_attn_k_norm.f32", (256,)))

        pos_1d = torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = rotary(hidden, pos_1d)
        comp_mask = create_compression_mask(cfg, hidden, attention_mask=None)

        # Compute full indexer intermediates to pin block keys, probe queries, and block scores.
        qk = indexer.index_qk_proj(hidden)
        q_raw, k_raw = torch.split(qk, [512, 128], dim=-1)
        q_idx = indexer.q_layernorm(q_raw.reshape(1, seq_len, 4, 128))
        q_idx = apply_rotary_pos_emb(q_idx, cos=cos, sin=sin, unsqueeze_dim=2)
        k_idx = k_raw.reshape(1, seq_len, 128)
        rope_dim = cos.shape[-1]
        states = torch.cat((k_idx, cos, sin), dim=-1)
        groups, _ = prepare_compression_groups(states, comp_mask, group_size=4, tail=None)
        keys_g, cos_g, sin_g = groups.split([128, rope_dim, rope_dim], dim=-1)
        block_keys = indexer.k_layernorm(keys_g.float().mean(dim=2))
        block_keys = apply_rotary_pos_emb(
            block_keys.unsqueeze(2), cos=cos_g[:, :, 0], sin=sin_g[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)  # [1, 750, 128]

        probe_t = torch.tensor(probe_positions, dtype=torch.long)
        probe_q = q_idx[:, probe_t]  # [1, P, 4, 128]
        probe_scores_raw = torch.matmul(probe_q.float(), block_keys.transpose(-1, -2).float().unsqueeze(1))
        probe_scores = probe_scores_raw.relu().sum(dim=-2) / math.sqrt(128.0)  # [1, P, 750]

        # Run upstream Qwen4MoeTextQSAIndexer.forward for exact selected token indices.
        topk_tokens_all = indexer(hidden, (cos, sin), comp_mask)  # [1, 3000, 2051]

        # Also extract per-probe selected complete block IDs (deterministic vs default topk).
        num_blocks = block_keys.shape[1]
        block_ids_range = torch.arange(num_blocks)
        probe_scores_masked = probe_scores.clone()
        selected_blocks: dict[str, list[int]] = {}
        selected_tokens: dict[str, list[int]] = {}
        tail_tokens: dict[str, list[int]] = {}
        for i, pos in enumerate(probe_positions):
            complete_blocks = (pos + 1) // 4
            invalid = block_ids_range >= complete_blocks
            probe_scores_masked[0, i, invalid] = float("-inf")
            blk_det = select_topk_indices(probe_scores_masked[:, i : i + 1, :], 512, deterministic=True)[0, 0].tolist()
            blk_raw = select_topk_indices(probe_scores_masked[:, i : i + 1, :], 512, deterministic=False)[0, 0].tolist()
            if blk_det != blk_raw:
                raise AssertionError(f"unexpected tie difference at real pos {pos}")
            valid_blks = [b for b in blk_det if b >= 0]
            selected_blocks[str(pos)] = valid_blks
            toks = topk_tokens_all[0, pos].tolist()
            selected_tokens[str(pos)] = toks
            # Verify expansion matches select_compression_indices output.
            expected_from_blks = [b * 4 + o for b in valid_blks for o in range(4)]
            tail_start = complete_blocks * 4
            tail = list(range(tail_start, pos + 1))
            tail_tokens[str(pos)] = tail
            if [t for t in toks[:2048] if t >= 0] != expected_from_blks:
                raise AssertionError(f"selected block expansion mismatch at pos {pos}")
            if [t for t in toks[2048:] if t >= 0] != tail:
                raise AssertionError(f"tail mismatch at pos {pos}")

        # Synthetic non-contiguous equal-score tie-break case: 600 blocks,
        # 506 strictly above 1.5, 20 scattered blocks tied at exactly 1.5, 74 below 1.5.
        tie_scores = torch.full((1, 1, 600), 0.25, dtype=torch.float32)
        tied_indices = [5, 17, 42, 88, 123, 199, 250, 301, 333, 389, 410, 444, 477, 501, 512, 525, 550, 566, 580, 599]
        tied_set = set(tied_indices)
        high_val = 10.0
        high_count = 0
        for idx in range(600):
            if idx in tied_set:
                tie_scores[0, 0, idx] = 1.5
            elif high_count < 506:
                tie_scores[0, 0, idx] = high_val - high_count * 0.01
                high_count += 1
        tie_det = select_topk_indices(tie_scores, 512, deterministic=True)[0, 0].tolist()
        tie_raw = select_topk_indices(tie_scores, 512, deterministic=False)[0, 0].tolist()
        # 506 strictly > 1.5 + first 6 tied indices [5, 17, 42, 88, 123, 199].
        expected_tied_winners = tied_indices[:6]
        if tie_det[506:] != expected_tied_winners:
            raise AssertionError(f"deterministic tie-break mismatch: got {tie_det[506:]}")

        # Synthetic 16-position 3D M-RoPE test (distinct T, H, W coordinates).
        mrope_pos = torch.tensor(
            [
                [[0, 1, 2, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 7, 8, 9]],  # T
                [[0, 1, 2, 3, 4, 4, 5, 5, 4, 4, 5, 5, 6, 7, 8, 9]],  # H
                [[0, 1, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 8, 9]],  # W
            ],
            dtype=torch.long,
        )
        mrope_h = hidden[:, :16, :]
        m_cos, m_sin = rotary(mrope_h, mrope_pos)
        m_mask = create_compression_mask(cfg, mrope_h, attention_mask=None)
        m_qk = indexer.index_qk_proj(mrope_h)
        m_q_raw, m_k_raw = torch.split(m_qk, [512, 128], dim=-1)
        m_q = apply_rotary_pos_emb(
            indexer.q_layernorm(m_q_raw.reshape(1, 16, 4, 128)), cos=m_cos, sin=m_sin, unsqueeze_dim=2
        )
        m_states = torch.cat((m_k_raw.reshape(1, 16, 128), m_cos, m_sin), dim=-1)
        m_groups, _ = prepare_compression_groups(m_states, m_mask, group_size=4, tail=None)
        m_keys_g, m_cos_g, m_sin_g = m_groups.split([128, rope_dim, rope_dim], dim=-1)
        m_blk_k = indexer.k_layernorm(m_keys_g.float().mean(dim=2))
        m_blk_k = apply_rotary_pos_emb(
            m_blk_k.unsqueeze(2), cos=m_cos_g[:, :, 0], sin=m_sin_g[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)

        # Sparse attention on the same 3,000 rows evaluated at probe positions.
        q_full, gate_full = torch.chunk(attn.q_proj(hidden).view(1, seq_len, 16, 512), 2, dim=-1)
        gate_full = gate_full.reshape(1, seq_len, 4096)
        q_full = attn.q_norm(q_full).transpose(1, 2)  # [1, 16, 3000, 256]
        k_full = attn.k_norm(attn.k_proj(hidden).view(1, seq_len, 2, 256)).transpose(1, 2)
        v_full = attn.v_proj(hidden).view(1, seq_len, 2, 256).transpose(1, 2)
        q_full, k_full = apply_rotary_pos_emb(q_full, k_full, cos, sin)

        q_probe = q_full[:, :, probe_t, :]  # [1, 16, P, 256]
        topk_probe = topk_tokens_all[:, probe_t, :]  # [1, P, 2051]
        sparse_mask = build_attention_mask_from_topk(cfg, topk_probe, q_probe, kv_length=seq_len)
        attn_out_probe, _ = eager_attention_forward(
            attn, q_probe, k_full, v_full, sparse_mask, dropout=0.0, scaling=attn.scaling
        )
        attn_out_probe = attn_out_probe.reshape(1, len(probe_positions), 4096) * torch.sigmoid(gate_full[:, probe_t, :])
        attn_out_probe = attn.o_proj(attn_out_probe)  # [1, P, 2048]

        # Exact dense causal equivalence check at pos = 500 (< 2048) via full Qwen4MoeTextAttention.forward.
        dense_prefix = 512
        pos_512 = pos_1d[:, :, :dense_prefix]
        cos_512, sin_512 = rotary(hidden[:, :dense_prefix], pos_512)
        mask_512 = create_compression_mask(cfg, hidden[:, :dense_prefix], attention_mask=None)
        full_attn_512, _ = attn(hidden[:, :dense_prefix], (cos_512, sin_512), attention_mask=mask_512)
        full_vs_probe_500 = float((full_attn_512[0, 500] - attn_out_probe[0, 0]).abs().max().item())

        # Pure dense causal attention at pos = 500 (no indexer mask at all),
        # plus exact check that sparse_mask at pos = 500 selects every causal token 0..500.
        want_mask_500 = torch.arange(seq_len) <= 500
        got_mask_500 = sparse_mask[0, 0, 0] == 0.0
        if not torch.equal(got_mask_500, want_mask_500):
            raise AssertionError("pos 500 sparse mask is not exact causal dense mask 0..500")
        q_500 = q_full[:, :, 500:501, :]
        dense_out_500, _ = eager_attention_forward(
            attn,
            q_500,
            k_full[:, :, :501, :],
            v_full[:, :, :501, :],
            attention_mask=None,
            dropout=0.0,
            scaling=attn.scaling,
        )
        dense_out_500 = attn.o_proj(dense_out_500.reshape(1, 1, 4096) * torch.sigmoid(gate_full[:, 500:501, :]))
        dense_vs_sparse_500 = float((dense_out_500[0, 0] - attn_out_probe[0, 0]).abs().max().item())
        if full_vs_probe_500 > 1e-6 or dense_vs_sparse_500 > 1e-5:
            raise AssertionError(
                f"pos 500 dense equivalence failed: full={full_vs_probe_500}, dense={dense_vs_sparse_500}"
            )

    # Save indexer.f32 + indexer.json
    idx_packed = PackedF32()
    idx_packed.add("block_keys", block_keys[0])
    idx_packed.add("probe_q", probe_q[0])
    # Replace -inf with finite sentinel? No: store raw (unmasked) scores for all 750 blocks,
    # since masking is strictly b >= (pos + 1) // 4. That keeps all values finite!
    idx_packed.add("probe_scores_unmasked", probe_scores[0])
    idx_packed.add("mrope_q", m_q[0])
    idx_packed.add("mrope_block_keys", m_blk_k[0])
    idx_packed.add("tie_scores", tie_scores[0, 0])
    idx_bin_sha = idx_packed.write(out_dir / "indexer.f32")

    idx_meta = {
        "module": "Qwen4MoeTextQSAIndexer",
        "block": 3,
        "dtype": "f32",
        "data_file": "indexer.f32",
        "data_sha256": idx_bin_sha,
        "seq_len": seq_len,
        "compress_ratio": 4,
        "token_budget": 2048,
        "block_budget": 512,
        "rope_dim": int(rope_dim),
        "mrope_section": list(rotary.mrope_section),
        "input_spec": {
            "generator": "splitmix64_dyadic_f32",
            "seed": seed,
            "shape": [seq_len, 2048],
            "sha256": input_sha,
        },
        "probe_positions": probe_positions,
        "selected_blocks": selected_blocks,
        "tail_tokens": tail_tokens,
        "pos_2999_includes_own_block_749": 749 in selected_blocks["2999"],
        "tie_break_case": {
            "num_blocks": 600,
            "block_budget": 512,
            "tied_score": 1.5,
            "tied_indices": tied_indices,
            "expected_tied_winners": expected_tied_winners,
            "rule": "lowest_block_index_first",
            "deterministic_matches_cpu_topk": tie_det == tie_raw,
            "selected_deterministic": tie_det,
        },
        "mrope_test": {
            "seq_len": 16,
            "position_ids_thw": mrope_pos[:, 0, :].tolist(),
            "note": "Uses first 16 rows of the same 3000-row input; block keys use M-RoPE at each block's first token.",
        },
        "tensors": idx_packed.index,
    }
    (out_dir / "indexer.json").write_text(json.dumps(idx_meta, indent=2) + "\n")

    # Save sparse-attn.f32 + sparse-attn.json
    sa_packed = PackedF32()
    sa_packed.add("attn_out", attn_out_probe[0])
    sa_packed.add("attn_out_dense_500", dense_out_500[0])
    sa_bin_sha = sa_packed.write(out_dir / "sparse-attn.f32")

    sa_meta = {
        "module": "Qwen4MoeTextAttention",
        "block": 3,
        "dtype": "f32",
        "data_file": "sparse-attn.f32",
        "data_sha256": sa_bin_sha,
        "input_spec": idx_meta["input_spec"],
        "probe_positions": probe_positions,
        "pos_500_full_forward_max_abs_diff": full_vs_probe_500,
        "pos_500_dense_causal_max_abs_diff": dense_vs_sparse_500,
        "tensors": sa_packed.index,
    }
    (out_dir / "sparse-attn.json").write_text(json.dumps(sa_meta, indent=2) + "\n")
    return idx_meta, sa_meta


def generate_moe_route(cfg: Any, weights_dir: Path, out_dir: Path) -> dict[str, Any]:
    seq_len = 8
    seed = 0x5157_454E_0006
    hidden_np = splitmix64_array(seed, seq_len, 2048)
    input_sha = sha256_bytes(f32_bytes(hidden_np))
    hidden = torch.from_numpy(hidden_np)

    router = Qwen4MoeTextTopKRouter(cfg).float().eval()
    sh_gate_w = load_f32(weights_dir / "blk0_ffn_gate_inp_shexp.f32", (1, 2048))
    with torch.no_grad():
        router.weight.copy_(load_f32(weights_dir / "blk0_ffn_gate_inp.f32", (256, 2048)))
        router_logits, router_scores, router_indices = router(hidden)
        shared_logits = F.linear(hidden, sh_gate_w).squeeze(-1)
        shared_gates = torch.sigmoid(shared_logits)

    rows = []
    for i in range(seq_len):
        ids = router_indices[i].tolist()
        rows.append(
            {
                "row": i,
                "top_ids": ids,
                "top_weights": [float(x) for x in router_scores[i].tolist()],
                "top_logits": [float(router_logits[i, e].item()) for e in ids],
                "shared_gate_logit": float(shared_logits[i].item()),
                "shared_gate": float(shared_gates[i].item()),
            }
        )

    payload = {
        "module": "Qwen4MoeTextTopKRouter",
        "block": 0,
        "num_experts": int(cfg.num_experts),
        "top_k": int(cfg.num_experts_per_tok),
        "norm_topk_prob": bool(cfg.norm_topk_prob),
        "input_spec": {
            "generator": "splitmix64_dyadic_f32",
            "seed": seed,
            "shape": [seq_len, 2048],
            "sha256": input_sha,
        },
        "rows": rows,
    }
    (out_dir / "moe-route.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def generate_deltanet_split(cfg: Any, weights_dir: Path, out_dir: Path) -> dict[str, Any]:
    seed = 0x5157_454E_0007
    x_np = splitmix64_array(seed, 1, 2048)
    input_sha = sha256_bytes(f32_bytes(x_np))
    x = torch.from_numpy(x_np)

    qkv_gate_w = load_f32(weights_dir / "blk0_attn_qkv_gate.f32", (12288, 2048))
    beta_alpha_w = load_f32(weights_dir / "blk0_ssm_beta_alpha.f32", (64, 2048))
    with torch.no_grad():
        y_qkvg = F.linear(x, qkv_gate_w)[0]
        y_ba = F.linear(x, beta_alpha_w)[0]

    def summary(vec: torch.Tensor) -> dict[str, Any]:
        return {
            "len": int(vec.numel()),
            "l2_norm": float(vec.norm().item()),
            "first_4": [float(v) for v in vec[:4].tolist()],
            "last_4": [float(v) for v in vec[-4:].tolist()],
        }

    payload = {
        "module": "Qwen4MoeTextGatedDeltaNet",
        "block": 0,
        "output_gate_type": str(cfg.output_gate_type),
        "num_k_heads": int(cfg.linear_num_key_heads),
        "num_v_heads": int(cfg.linear_num_value_heads),
        "head_k_dim": int(cfg.linear_key_head_dim),
        "head_v_dim": int(cfg.linear_value_head_dim),
        "v_head_gguf_order": {
            "layout": "tiled",
            "formula": "gguf_vh = (hf_vh % 2) * 16 + (hf_vh // 2); kh = gguf_vh % 16",
            "reordered_tensors": [
                "attn_qkv_gate[4096:8192] (v)",
                "attn_qkv_gate[8192:12288] (z)",
                "ssm_beta_alpha[0:32] (beta)",
                "ssm_beta_alpha[32:64] (alpha)",
                "ssm_a",
                "ssm_dt.bias",
                "ssm_conv1d[4096:8192]",
                "ssm_out (input columns)",
            ],
            "ssm_norm_plus_one_folded": False,
        },
        "attn_qkv_gate": {
            "tensor": "blk.0.attn_qkv_gate.weight",
            "gguf_shape": [2048, 12288],
            "slices": {
                "q": {"start": 0, "end": 2048, "len": 2048},
                "k": {"start": 2048, "end": 4096, "len": 2048},
                "v": {"start": 4096, "end": 8192, "len": 4096},
                "z": {"start": 8192, "end": 12288, "len": 4096},
            },
        },
        "ssm_beta_alpha": {
            "tensor": "blk.0.ssm_beta_alpha.weight",
            "gguf_shape": [2048, 64],
            "slices": {
                "beta": {"start": 0, "end": 32, "len": 32},
                "alpha": {"start": 32, "end": 64, "len": 32},
            },
        },
        "projection_check": {
            "input_spec": {
                "generator": "splitmix64_dyadic_f32",
                "seed": seed,
                "shape": [1, 2048],
                "sha256": input_sha,
            },
            "q": summary(y_qkvg[0:2048]),
            "k": summary(y_qkvg[2048:4096]),
            "v": summary(y_qkvg[4096:8192]),
            "z": summary(y_qkvg[8192:12288]),
            "beta_raw": summary(y_ba[0:32]),
            "alpha_raw": summary(y_ba[32:64]),
            "beta_sigmoid": summary(torch.sigmoid(y_ba[0:32])),
        },
    }
    (out_dir / "deltanet-split.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def generate_mtp_head(cfg: Any, weights_dir: Path, out_dir: Path) -> dict[str, Any]:
    seq_len = 4
    seed_e = 0x5157_454E_0008
    seed_h = 0x5157_454E_0009
    seed_post = 0x5157_454E_000A

    embed_in = torch.from_numpy(splitmix64_array(seed_e, seq_len, 2048))  # [4, 2048]
    # Scale the 4 streams by [0.5, 1.0, 2.0, 4.0] so a grouped-RMSNorm bug on
    # nextn.hnorm diverges immediately from whole-8192 RMSNorm.
    trunk_base = torch.from_numpy(splitmix64_array(seed_h, seq_len, 8192)).reshape(seq_len, 4, 2048)
    stream_scales = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float32).view(1, 4, 1)
    trunk_hidden = (trunk_base * stream_scales).reshape(seq_len, 8192)
    post_block_hidden = torch.from_numpy(splitmix64_array(seed_post, seq_len, 8192)).unsqueeze(0)

    enorm = Qwen4MoeTextRMSNorm(2048, group_size=None, eps=cfg.rms_norm_eps).float().eval()
    # Whole-8192 RMSNorm (group_size=None), verified against Qwen4 MTP spec.
    hnorm = Qwen4MoeTextRMSNorm(8192, group_size=None, eps=cfg.rms_norm_eps).float().eval()
    hc_head = Qwen4MoeTextGatedResidual(cfg, use_combine=False).float().eval()

    eh_proj_w = load_f32(weights_dir / "blk40_nextn_eh_proj.f32", (2048, 4096))
    fc_emb_w = eh_proj_w[:, :2048]
    fc_hid_w = eh_proj_w[:, 2048:]

    with torch.no_grad():
        load_norm_into_hf(enorm, load_f32(weights_dir / "blk40_nextn_enorm.f32", (2048,)))
        load_norm_into_hf(hnorm, load_f32(weights_dir / "blk40_nextn_hnorm.f32", (8192,)))
        load_norm_into_hf(hc_head.hc_norm, load_f32(weights_dir / "blk40_nextn_hc_head_norm.f32", (8192,)))
        hc_head.input_mix_weight_down.weight.copy_(load_f32(weights_dir / "blk40_nextn_hc_head_down.f32", (256, 8192)))
        hc_head.input_mix_weight_up.weight.copy_(load_f32(weights_dir / "blk40_nextn_hc_head_up.f32", (8192, 256)))

        e_hat = enorm(embed_in)  # [4, 2048]
        h_hat = hnorm(trunk_hidden)  # [4, 8192]
        h_hat_4 = h_hat.reshape(seq_len, 4, 2048)

        # Residual-linear-shared: fc_embedding(e_hat) + fc_hidden(h_hat[c]) == eh_proj([e_hat; h_hat[c]]).
        proj_e = F.linear(e_hat, fc_emb_w)  # [4, 2048]
        proj_h = F.linear(h_hat_4, fc_hid_w)  # [4, 4, 2048]
        block_input = (proj_e.unsqueeze(1) + proj_h).reshape(seq_len, 8192)

        # Verify equivalence to single fused eh_proj([e_hat | h_hat[c]]) matmul.
        fused_in = torch.cat([e_hat.unsqueeze(1).expand(seq_len, 4, 2048), h_hat_4], dim=-1)
        block_input_fused = F.linear(fused_in, eh_proj_w).reshape(seq_len, 8192)
        fused_diff = float((block_input - block_input_fused).abs().max().item())
        if fused_diff > 1e-5:
            raise AssertionError(f"MTP eh_proj split vs fused mismatch: {fused_diff}")

        head_input = hc_head(post_block_hidden)[0]  # [4, 2048]

    packed = PackedF32()
    packed.add("embed_in", embed_in)
    packed.add("trunk_hidden_in", trunk_hidden)
    packed.add("enorm_out", e_hat)
    packed.add("hnorm_out", h_hat)
    packed.add("block_input", block_input)
    packed.add("post_block_hidden_in", post_block_hidden[0])
    packed.add("head_input", head_input)
    bin_sha = packed.write(out_dir / "mtp-head.f32")

    meta = {
        "module": "Qwen4MTPHead",
        "block": 40,
        "dtype": "f32",
        "data_file": "mtp-head.f32",
        "data_sha256": bin_sha,
        "hnorm_grouped": False,
        "hc_head_norm_grouped": True,
        "eh_proj_packing": "[fc_embedding(0:2048) | fc_hidden(2048:4096)]",
        "stream_scales": [0.5, 1.0, 2.0, 4.0],
        "split_vs_fused_max_abs_diff": fused_diff,
        "seeds": {"embed_in": seed_e, "trunk_hidden_in": seed_h, "post_block_hidden_in": seed_post},
        "tensors": packed.index,
    }
    (out_dir / "mtp-head.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to Qwen4 shard 1 GGUF")
    parser.add_argument("--config", type=Path, required=True, help="Path to Qwen/Qwen4-35B-A3B config.json")
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures/qwen4-modules"))
    parser.add_argument("--work-dir", type=Path, default=Path(".zig-cache/qwen4-ref/weights"))
    parser.add_argument(
        "--dump-bin",
        type=str,
        default="zig build dump-tensor -Doptimize=ReleaseSafe --",
        help="Command prefix for nuclis tensor-dump",
    )
    args = parser.parse_args()

    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    cfg = Qwen4MoeConfig.from_dict(json.loads(args.config.read_text())).text_config
    dump_bin = args.dump_bin.split()

    # Decode all shard-1 tensors in a single shard-set open via nuclis's CPU decoders.
    manifest = [
        # Engram (block 1)
        {"tensor": "blk.1.ple_key.weight", "out": str(args.work_dir / "blk1_ple_key.f32")},
        {"tensor": "blk.1.ple_value.weight", "out": str(args.work_dir / "blk1_ple_value.f32")},
        {"tensor": "blk.1.ple_conv1d.weight", "out": str(args.work_dir / "blk1_ple_conv1d.f32")},
        {"tensor": "blk.1.ple_norm_key.weight", "out": str(args.work_dir / "blk1_ple_norm_key.f32")},
        {"tensor": "blk.1.ple_norm_query.weight", "out": str(args.work_dir / "blk1_ple_norm_query.f32")},
        {"tensor": "blk.1.ple_norm_conv.weight", "out": str(args.work_dir / "blk1_ple_norm_conv.f32")},
        # Hyper-connections (block 0 + output)
        {"tensor": "blk.0.hc_attn_norm.weight", "out": str(args.work_dir / "blk0_hc_attn_norm.f32")},
        {"tensor": "blk.0.hc_attn_down_inject.weight", "out": str(args.work_dir / "blk0_hc_attn_down_inject.f32")},
        {"tensor": "blk.0.hc_attn_up.weight", "out": str(args.work_dir / "blk0_hc_attn_up.f32")},
        {"tensor": "blk.0.hc_ffn_norm.weight", "out": str(args.work_dir / "blk0_hc_ffn_norm.f32")},
        {"tensor": "blk.0.hc_ffn_down_inject.weight", "out": str(args.work_dir / "blk0_hc_ffn_down_inject.f32")},
        {"tensor": "blk.0.hc_ffn_up.weight", "out": str(args.work_dir / "blk0_hc_ffn_up.f32")},
        {"tensor": "output_hc_norm.weight", "out": str(args.work_dir / "output_hc_norm.f32")},
        {"tensor": "output_hc_down.weight", "out": str(args.work_dir / "output_hc_down.f32")},
        {"tensor": "output_hc_up.weight", "out": str(args.work_dir / "output_hc_up.f32")},
        # Indexer & Sparse Attention (block 3)
        {"tensor": "blk.3.indexer.q_proj.weight", "out": str(args.work_dir / "blk3_indexer_q_proj.f32")},
        {"tensor": "blk.3.indexer.k_proj.weight", "out": str(args.work_dir / "blk3_indexer_k_proj.f32")},
        {"tensor": "blk.3.indexer.q_norm.weight", "out": str(args.work_dir / "blk3_indexer_q_norm.f32")},
        {"tensor": "blk.3.indexer.k_norm.weight", "out": str(args.work_dir / "blk3_indexer_k_norm.f32")},
        {"tensor": "blk.3.attn_q.weight", "out": str(args.work_dir / "blk3_attn_q.f32")},
        {"tensor": "blk.3.attn_k.weight", "out": str(args.work_dir / "blk3_attn_k.f32")},
        {"tensor": "blk.3.attn_v.weight", "out": str(args.work_dir / "blk3_attn_v.f32")},
        {"tensor": "blk.3.attn_output.weight", "out": str(args.work_dir / "blk3_attn_output.f32")},
        {"tensor": "blk.3.attn_q_norm.weight", "out": str(args.work_dir / "blk3_attn_q_norm.f32")},
        {"tensor": "blk.3.attn_k_norm.weight", "out": str(args.work_dir / "blk3_attn_k_norm.f32")},
        # MoE router (block 0)
        {"tensor": "blk.0.ffn_gate_inp.weight", "out": str(args.work_dir / "blk0_ffn_gate_inp.f32")},
        {"tensor": "blk.0.ffn_gate_inp_shexp.weight", "out": str(args.work_dir / "blk0_ffn_gate_inp_shexp.f32")},
        # DeltaNet fused projections (block 0)
        {"tensor": "blk.0.attn_qkv_gate.weight", "out": str(args.work_dir / "blk0_attn_qkv_gate.f32")},
        {"tensor": "blk.0.ssm_beta_alpha.weight", "out": str(args.work_dir / "blk0_ssm_beta_alpha.f32")},
        # MTP head (block 40)
        {"tensor": "blk.40.nextn.enorm.weight", "out": str(args.work_dir / "blk40_nextn_enorm.f32")},
        {"tensor": "blk.40.nextn.hnorm.weight", "out": str(args.work_dir / "blk40_nextn_hnorm.f32")},
        {"tensor": "blk.40.nextn.eh_proj.weight", "out": str(args.work_dir / "blk40_nextn_eh_proj.f32")},
        {"tensor": "blk.40.nextn.hc_head_norm.weight", "out": str(args.work_dir / "blk40_nextn_hc_head_norm.f32")},
        {"tensor": "blk.40.nextn.hc_head_down.weight", "out": str(args.work_dir / "blk40_nextn_hc_head_down.f32")},
        {"tensor": "blk.40.nextn.hc_head_up.weight", "out": str(args.work_dir / "blk40_nextn_hc_head_up.f32")},
    ]
    print(f"Decoding {len(manifest)} tensors from {args.model.name} via tensor-dump...")
    dump_weights(args.model, dump_bin, manifest, args.work_dir)

    print("1/7 engram-hash...")
    generate_engram_hash(cfg, args.out)

    print("2/7 engram-block...")
    engram_meta = generate_engram_block(cfg, args.model, dump_bin, args.work_dir, args.out)
    print(
        f"    step_decode_max_abs_diff={engram_meta['step_decode_max_abs_diff']:.2e}, "
        f"cross_eos_conv_delta_pos6={engram_meta['cross_eos_conv_delta_pos6']:.4e}"
    )

    print("3/7 hc-block...")
    generate_hc_block(cfg, args.work_dir, args.out)

    print("4/7 indexer + 5/7 sparse-attn...")
    idx_meta, sa_meta = generate_indexer_and_sparse_attn(cfg, args.work_dir, args.out)
    print(
        f"    pos500 dense_diff={sa_meta['pos_500_dense_causal_max_abs_diff']:.2e}, "
        f"pos2999_includes_749={idx_meta['pos_2999_includes_own_block_749']}, "
        f"tie_det_eq_topk={idx_meta['tie_break_case']['deterministic_matches_cpu_topk']}"
    )

    print("6/7 moe-route...")
    generate_moe_route(cfg, args.work_dir, args.out)

    print("7/7 deltanet-split + mtp-head...")
    generate_deltanet_split(cfg, args.work_dir, args.out)
    mtp_meta = generate_mtp_head(cfg, args.work_dir, args.out)
    print(f"    mtp split_vs_fused_diff={mtp_meta['split_vs_fused_max_abs_diff']:.2e}")

    print(
        f"Done (transformers={transformers.__version__}, torch={torch.__version__}, numpy={np.__version__}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
