"""Rebuild the 1214 REAP-256E checkpoint from a local Mia pack and public ranges."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_pack import INDEX, catalog, fingerprints, read_header, retained
from plus import digest, identity
from stage import BUFFER, check_dir, checked_file, manifest, require


# SHA-256 of sorted [name, length, sha256] triples for the pinned kryat release.
SHARDS = "052a2e6c18280e7ae0808d10450d5d945d0c08f231be8d1a433936cf04af4e4d"
METADATA = "0186c1cdac304fc78fc016ffdd97202760532b5893e10f8c944a64b5003be604"
SHARED = ("LICENSE", "chat_template.jinja", "quantization_config.json", "tokenizer.json", "tokenizer_config.json")
EXPERT = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(.+)")


def inventory_hash(entries):
    raw = json.dumps(sorted(entries), separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def projection(layer, name, read, fetch, length):
    original, source = read_header(read, name)
    target, dest = read_header(fetch, name)
    gates = {}
    order = []

    def router(path, start, stop):
        gates[start] = fetch(path, start, stop)
        require(len(gates[start]) == stop - start, "short gate")
        return gates[start]

    # The last shard contains draft tensors. Only backbone expert IDs change.
    if layer < 40:
        order = retained(fingerprints(read, name, len(original), source, layer, 384),
                         fingerprints(router, name, len(target), dest, layer, 256))
    yield target
    cursor = 0
    for key, spec in sorted(dest.items(), key=lambda item: item[1]["data_offsets"][0]):
        a, b = spec["data_offsets"]
        require(cursor == a < b <= length - len(target), "noncontiguous output")
        cursor = b
        if key.startswith(f"layers.{layer}.ffn.gate."):
            raw = gates.pop(len(target) + a)
            require(len(raw) == b - a, "wrong gate span")
            yield raw
            continue
        if match := EXPERT.fullmatch(key):
            slot = int(match[2])
            require(int(match[1]) == layer and slot < len(order), "unexpected expert")
            key = f"layers.{layer}.ffn.experts.{order[slot]}.{match[3]}"
        src = source[key]
        start, stop = src["data_offsets"]
        require(0 <= start < stop and stop - start == b - a and src["dtype"] == spec["dtype"]
                and src["shape"] == spec["shape"], "tensor layout mismatch")
        yield slice(len(original) + start, len(original) + stop)
    require(not gates and cursor + len(target) == length, "incomplete shard")


def parts(items, src):
    for item in items:
        if isinstance(item, bytes):
            yield item
            continue
        for offset in range(item.start, item.stop, BUFFER):
            n = min(BUFFER, item.stop - offset)
            data = os.pread(src.fileno(), n, offset)
            require(len(data) == n, "short input")
            yield data


def source(path):
    return os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")


def plan(mia, shards, fetch):
    # Finish every network read before writing any weight shards. Keep just the
    # small target headers, gate rows and source offsets in memory.
    for layer, (name, size, expected) in enumerate(shards):
        path = mia / name
        prior = identity(path)
        with source(path) as src:
            def read(_, start, stop):
                return os.pread(src.fileno(), stop - start, start)

            spans = list(projection(layer, name, read, fetch, size))
        require(identity(path) == prior, "input changed")
        yield name, prior, spans, size, expected


def rebuild(mia, output):
    check_dir(mia)
    check_dir(output.parent)
    require(mia not in output.parents and not os.path.lexists(output), "use a new output outside Mia")
    files, fetch = catalog("reap")
    shards = sorted((name, info["size"], info["lfs"]["sha256"])
                    for name, info in files.items() if re.fullmatch(r"model-\d{5}-of-00041\.safetensors", name))
    require(inventory_hash(shards) == SHARDS, "REAP release mismatch")
    require(shutil.disk_usage(output.parent).free >= 138 << 30, "allow 138 GiB for the copy")
    lock = manifest(Path(__file__).with_name("weights.lock.json").read_bytes())["model"]
    sizes = {f["name"]: f["bytes"] for f in lock["files"]}
    for name in list(SHARED) + [row[0] for row in shards]:
        require(checked_file(mia / name) == sizes[name], "wrong Mia input")
    output.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp)
        for name in SHARED:
            shutil.copyfile(mia / name, root / name)
        for name in ("config.json", INDEX):
            (root / name).write_bytes(fetch(name))
        support = [(p.name, p.stat().st_size, digest(p)) for p in root.iterdir()]
        require(inventory_hash(support) == METADATA, "metadata mismatch")
        print("Reading REAP headers and gate rows", file=sys.stderr, flush=True)
        plans = list(plan(mia, shards, fetch))
        for layer, (name, before, spans, size, expected) in enumerate(plans):
            path = mia / name
            require(identity(path) == before, "input changed")
            with source(path) as src, (root / name).open("xb") as out:
                out.writelines(parts(spans, src))
                out.flush()
                os.fsync(out.fileno())
            require(identity(path) == before, "input changed")
            require(checked_file(root / name) == size and digest(root / name) == expected, "shard mismatch")
            print(f"Verified {layer + 1}/{len(shards)}", file=sys.stderr, flush=True)
        root.rename(output / "model")
    return {"shards": len(shards), "verified": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mia", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(rebuild(args.mia.absolute(), args.output.absolute())))
