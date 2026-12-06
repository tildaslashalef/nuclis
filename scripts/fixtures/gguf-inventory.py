#!/usr/bin/env python3
"""Independent GGUF directory inventory (no weights): the fixture format the
adapters' tests hydrate (`inference/src/models/fixtures/*.json`).

Reads the header with the standard library only, so it shares nothing with the
Zig parser it checks. Output: {"metadata": {...}, "tensors": [[name, dims, encoding_id], ...]},
or for a GGUF shard set (passed shard 1 of `-NNNNN-of-MMMMM.gguf`),
{"shards": [...], "metadata": {...}, "tensors": [[name, dims, encoding_id, shard], ...]}.
Scalars and short strings are kept; arrays of at most 64 numbers keep their
values, as do arrays of any element type under the `prism.hadamard.` prefix
(the Zig parser retains the same: a binding validates the rotation from
them); other large arrays and long strings become descriptors (count/length,
byte offset, element type, and for strings the SHA-256), which is what the
tests need and keeps vocabularies out of the tree.

Usage: gguf-inventory.py <file.gguf> [--out fixture.json] [--max-string 256]
                         [--against fixture.json]

`--against` compares the file with an existing family's fixture: the
metadata keys and tensor names only one side has, with the architecture
prefix and block numbers folded, the first question of a new release
(docs/models/README.md § Which kind of new).
"""

import argparse
import hashlib
import json
import os
import re
import struct

SHARD_RE = re.compile(r"^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf\Z")
MAX_SHARDS = 64

TYPES = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}
STRING, ARRAY = 8, 9


class Reader:
    def __init__(self, f):
        self.f, self.pos = f, 0

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("truncated directory")
        self.pos += n
        return b

    def scalar(self, t):
        fmt, size = TYPES[t]
        return struct.unpack("<" + fmt, self.read(size))[0]

    def string(self, max_string):
        n = self.scalar(10)
        offset = self.pos
        raw = self.read(n)
        if n <= max_string:
            return raw.decode("utf-8", "replace")
        return {
            "length": n,
            "offset": offset,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "head": raw[:64].decode("utf-8", "replace"),
        }

    def value(self, t, max_string, retain=False):
        if t == STRING:
            return self.string(max_string)
        if t == ARRAY:
            et, n = self.scalar(4), self.scalar(10)
            offset = self.pos
            if retain and et == STRING:
                return {"count": n, "offset": offset, "type": et, "values": [self.string(1 << 16) for _ in range(n)]}
            if et in TYPES and (n <= 64 or retain):
                return {
                    "count": n,
                    "offset": offset,
                    "type": et,
                    "values": [int(self.scalar(et)) if et == 7 else self.scalar(et) for _ in range(n)],
                }
            if et in TYPES:
                self.read(n * TYPES[et][1])
            elif et == STRING:
                for _ in range(n):
                    self.read(self.scalar(10))
            else:
                raise ValueError("nested arrays unsupported")
            return {"count": n, "offset": offset, "type": et}
        return self.scalar(t)


def parse_shard_name(path):
    m = SHARD_RE.match(path)
    if not m:
        return None
    prefix, index, total = m.group(1), int(m.group(2)), int(m.group(3))
    if total == 0 or index == 0 or index > total:
        return None
    return prefix, index, total


def inventory_file(path, max_string):
    with open(path, "rb") as f:
        r = Reader(f)
        if r.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = r.scalar(4)
        n_tensors, n_kv = r.scalar(10), r.scalar(10)
        metadata = {}
        for _ in range(n_kv):
            key = r.string(1 << 16)
            if not isinstance(key, str):
                raise ValueError("a metadata key longer than 64 KiB")
            metadata[key] = r.value(r.scalar(4), max_string, retain=key.startswith("prism.hadamard."))
        tensors = []
        for _ in range(n_tensors):
            name = r.string(1 << 16)
            nd = r.scalar(4)
            dims = [r.scalar(10) for _ in range(nd)]
            enc = r.scalar(4)
            r.scalar(10)  # offset within the data section, not part of the inventory
            tensors.append([name, dims, enc])
        return {"gguf_version": version, "directory_bytes": r.pos, "metadata": metadata, "tensors": tensors}


def split_int(meta, key):
    if key not in meta:
        return None
    value = meta[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer, got {value!r}")
    return value


def inventory(path, max_string):
    parsed = parse_shard_name(path)
    if parsed is None or parsed[2] == 1:
        inv = inventory_file(path, max_string)
        meta = inv["metadata"]
        split_no = split_int(meta, "split.no")
        split_count = split_int(meta, "split.count")
        split_tensors = split_int(meta, "split.tensors.count")
        if split_no is not None and split_no != 0:
            raise ValueError(f"{path}: split.no is {split_no}; pass shard 1")
        if split_count is not None and split_count != 1:
            raise ValueError(f"{path}: split.count is {split_count}; rename or pass shard 1")
        if split_tensors is not None and split_tensors != len(inv["tensors"]):
            raise ValueError(f"{path}: split.tensors.count {split_tensors} != {len(inv['tensors'])}")
        return inv
    prefix, index, total = parsed
    if index != 1:
        raise ValueError(f"{path}: pass shard 1 to inventory a shard set")
    if total > MAX_SHARDS:
        raise ValueError(f"{path}: shard count {total} exceeds limit {MAX_SHARDS}")
    paths = [f"{prefix}-{k:05d}-of-{total:05d}.gguf" for k in range(1, total + 1)]
    shard_invs = [inventory_file(p, max_string) for p in paths]
    meta0 = shard_invs[0]["metadata"]
    expected_total = split_int(meta0, "split.tensors.count")
    if expected_total is None:
        raise ValueError(f"{paths[0]}: missing split.tensors.count")
    arch0 = meta0.get("general.architecture")
    shards = []
    tensors = []
    seen = set()
    for i, (p, inv) in enumerate(zip(paths, shard_invs, strict=True)):
        meta = inv["metadata"]
        sc = split_int(meta, "split.count")
        sn = split_int(meta, "split.no")
        if sc != total or sn != i:
            raise ValueError(f"{p}: split metadata mismatch (no={sn}, count={sc})")
        tc = split_int(meta, "split.tensors.count")
        if tc is not None and tc != expected_total:
            raise ValueError(f"{p}: split.tensors.count {tc} != {expected_total}")
        if i > 0 and "general.architecture" in meta and meta["general.architecture"] != arch0:
            raise ValueError(f"{p}: general.architecture {meta['general.architecture']!r} != {arch0!r}")
        shards.append(
            {
                "file": os.path.basename(p),
                "gguf_version": inv["gguf_version"],
                "directory_bytes": inv["directory_bytes"],
                "tensors": len(inv["tensors"]),
            }
        )
        for name, dims, enc in inv["tensors"]:
            if name in seen:
                raise ValueError(f"{p}: duplicate tensor {name!r}")
            seen.add(name)
            tensors.append([name, dims, enc, i])
    if len(tensors) != expected_total:
        raise ValueError(f"{paths[0]}: merged tensor count {len(tensors)} != split.tensors.count {expected_total}")
    return {
        "gguf_version": shard_invs[0]["gguf_version"],
        "directory_bytes": sum(s["directory_bytes"] for s in shard_invs),
        "shards": shards,
        "metadata": meta0,
        "tensors": tensors,
    }


def fold_key(key, arch):
    return re.sub(rf"^{re.escape(arch)}\.", "<arch>.", key) if arch else key


def fold_tensor(name):
    return re.sub(r"^blk\.\d+\.", "blk.N.", name)


def shape_of(inv):
    """The architecture, the folded key set, and the folded tensor-name set
    of an inventory or fixture."""
    meta = inv["metadata"]
    arch = meta.get("general.architecture", "")
    arch = arch["value"] if isinstance(arch, dict) else arch
    keys = {fold_key(k, arch) for k in meta}
    names = {fold_tensor(t[0]) for t in inv["tensors"]}
    return arch, keys, names


def comparable(value):
    """A metadata value as compared: a scalar itself, an array its values
    when retained, else its length and element type (tokenizer tables)."""
    if isinstance(value, dict):
        if "values" in value:
            return tuple(value["values"])
        return ("array", value.get("count"), value.get("type"))
    return value


def values_of(inv, arch):
    """Folded key -> comparable value, `general.*` (names, licences, links)
    left out."""
    return {fold_key(k, arch): comparable(v) for k, v in inv["metadata"].items() if not k.startswith("general.")}


def tensor_forms(inv):
    """Folded tensor name -> the set of (shape, element type) its layers use."""
    forms = {}
    for name, shape, kind, *_ in inv["tensors"]:
        forms.setdefault(fold_tensor(name), set()).add((tuple(shape), kind))
    return forms


def show(value, limit=80):
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def against(inv, path):
    """Prints what separates the file from an existing fixture: keys and
    tensors only one side has, then scalar values and tensor shapes or
    element types that differ under a shared folded name (ten of each)."""
    with open(path) as f:
        old = json.load(f)
    new_arch, new_keys, new_names = shape_of(inv)
    old_arch, old_keys, old_names = shape_of(old)
    print(f"architecture: {new_arch} against {old_arch} ({path})")
    for title, items in (
        ("metadata keys only in the file", new_keys - old_keys),
        ("metadata keys only in the fixture", old_keys - new_keys),
        ("tensors only in the file", new_names - old_names),
        ("tensors only in the fixture", old_names - new_names),
    ):
        print(f"{title}: {len(items)}")
        for item in sorted(items):
            print(f"  {item}")
    new_values, old_values = values_of(inv, new_arch), values_of(old, old_arch)
    changed = sorted(k for k in new_values.keys() & old_values.keys() if new_values[k] != old_values[k])
    print(f"metadata values that differ: {len(changed)}")
    for k in changed[:10]:
        print(f"  {k}: {show(new_values[k])} (fixture {show(old_values[k])})")
    new_forms, old_forms = tensor_forms(inv), tensor_forms(old)
    reshaped = sorted(n for n in new_forms.keys() & old_forms.keys() if new_forms[n] != old_forms[n])
    print(f"tensors whose shape or element type differs: {len(reshaped)}")
    for n in reshaped[:10]:
        print(f"  {n}: {show(sorted(new_forms[n]))} (fixture {show(sorted(old_forms[n]))})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--out")
    ap.add_argument("--max-string", type=int, default=256)
    ap.add_argument("--against", help="an existing fixture to compare the file with")
    a = ap.parse_args()
    inv = inventory(a.file, a.max_string)
    if a.against:
        against(inv, a.against)
    text = json.dumps(inv, indent=None, separators=(", ", ": "))
    if a.out:
        # Retained numeric arrays stay on one line each (a sign vector is
        # tens of thousands of entries); everything else is indented.
        compact = {}
        for key, value in inv["metadata"].items():
            if isinstance(value, dict) and "values" in value and value["type"] != STRING:
                compact[key] = value["values"]
                value["values"] = f"@@{key}@@"
        payload = {}
        if "shards" in inv:
            payload["shards"] = inv["shards"]
        payload["metadata"] = inv["metadata"]
        payload["tensors"] = inv["tensors"]
        text = json.dumps(payload, indent=1)
        for key, values in compact.items():
            text = text.replace(json.dumps(f"@@{key}@@"), json.dumps(values, separators=(",", ":")))
        with open(a.out, "w") as f:
            f.write(text + "\n")
    shard_note = f", {len(inv['shards'])} shards" if "shards" in inv else ""
    print(
        f"{a.file}: GGUF v{inv['gguf_version']}{shard_note}, {len(inv['metadata'])} keys, {len(inv['tensors'])} tensors, directory {inv['directory_bytes']} bytes"
    )


if __name__ == "__main__":
    main()
