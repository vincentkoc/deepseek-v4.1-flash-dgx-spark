#!/usr/bin/env python3
"""Check the actual mul1 assets and packed rank directory, independent of prepared images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys

# Each 1214 Engram layer has 24 hash columns. The first 12 go to rank 0.
# Sum the next 48 distinct primes >= 16,000,000 in groups of 12, as in
# engram_host.layout and headShard. Even splitting by row count is wrong.
SPANS = {1: (192001740, 384006168), 14: (192007016, 384016682)}
ROWSIZE = 264
TOKEN_BYTES = 96 + 2 * (8 + 4 * 8 + 48 * 4) + 129280 * 4
LOCK = "8fd4665dabca5275011502b24c0bfb0deda636e45e6e49e3c3574ab27a460abd"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def regular(path):
    s = path.lstat()
    require(path.resolve() == path.absolute() and stat.S_ISREG(s.st_mode)
            and s.st_nlink == 1 and s.st_size > 0, f"unsafe or empty {path.name}")
    return s.st_size


def read(path, limit=32 << 20):
    require(regular(path) <= limit, f"oversized {path.name}")
    return path.read_bytes()


def digest(path, header=b"", size=None):
    actual = regular(path)
    require(size is None or size == actual, f"wrong size {path.name}")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        require(f.read(len(header)) == header, f"wrong header {path.name}")
        f.seek(0)
        return hashlib.file_digest(f, "sha256").hexdigest()


def tables(folder, rank):
    require(type(rank) is int and rank in (0, 1), "wrong rank")
    raw = read(folder / "engram-manifest.json")
    doc = json.loads(raw)
    require(doc["format"] == "dsv41-engram-manifest" and doc["version"] == 1
            and doc["row_bytes"] == ROWSIZE and doc["values"] == 256, "wrong manifest")
    records = doc["tables"]
    require(len(records) == 2 and {t["layer"] for t in records} == set(SPANS),
            "need layers 1 and 14 exactly once")
    summary = {}
    for t in records:
        layer = t["layer"]
        split, total = SPANS[layer]
        lo, hi = (0, split) if rank == 0 else (split, total)
        name = f"engram-l{layer}-r{rank}of2.bin"
        size = 4096 + ROWSIZE * (hi-lo)
        require((t["file"], t["lo"], t["hi"], t["total"], t["size"])
                == (name, lo, hi, total, size), f"wrong geometry {name}")
        # Encode the on-disk magic from engram_rows.zig as a little-endian integer.
        header = struct.pack("<6Q", 0x31344E4531565344, layer, lo, hi, total, ROWSIZE).ljust(4096, b"\0")
        actual = digest(folder / name, header, size)
        require(actual == t["sha256"], f"digest mismatch {name}")
        summary[name] = actual
    require(set(summary) == {f.name for f in folder.glob("engram-l*.bin")}, "unexpected rank files")
    return summary


def assets(folder, context, lock_bytes):
    require(hashlib.sha256(lock_bytes).hexdigest() == LOCK, "unexpected weights lock")
    pins = {item["name"]: item["sha256"] for item in json.loads(lock_bytes)["model"]["files"]}
    name = "engram-token-map.bin"
    metadata = json.loads(read(folder / (name + ".json")))
    require(metadata["tokenizer_sha256"] == pins["tokenizer.json"]
            and metadata["config_sha256"] == pins["config.json"], "wrong token map provenance")
    token_map = read(folder / name, TOKEN_BYTES)
    require(len(token_map) == TOKEN_BYTES and token_map[:8] == b"DSENGR01"
            and token_map[32:64].hex() == pins["tokenizer.json"]
            and token_map[64:96].hex() == pins["config.json"], "wrong token map")
    require(struct.unpack_from("<6I", token_map, 8)
            == (129280, 99092, metadata["pad"], 4, 8, 2), "wrong token geometry")
    token_sha = hashlib.sha256(token_map).hexdigest()
    require(metadata["packed_sha256"] == token_sha, "token map digest")
    rows = context + 2048
    rope_sha = digest(folder / "rope.bin", struct.pack("<8sII", b"DSV41RP1", rows, 64),
                      16 + 2 * rows * 64 * 4)
    files = {name: token_sha, "rope.bin": rope_sha}
    kernels = None
    for rel in ("sigs.json", "needs-r0.json", "needs-r1.json", "aot/aot.json"):
        content = read(folder / rel, 256 << 20)
        data = json.loads(content)
        require(bool(data), f"empty {rel}")
        files[rel] = hashlib.sha256(content).hexdigest()
        if rel == "aot/aot.json":
            kernels = data["kernels"]
    require(isinstance(kernels, list) and kernels, "no kernels")
    for k in kernels:
        key = k["hash"]
        require(re.fullmatch(r"[A-Za-z0-9_-]{8,128}", key), "invalid kernel id")
        rel = f"aot/cubins/{key}.cubin"
        if rel not in files:
            files[rel] = digest(folder / rel, b"\x7fELF")
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"context": context, "files": len(files), "sha256": hashlib.sha256(encoded).hexdigest()}


def pair(left, right):
    require((left["rank"], right["rank"]) == (0, 1), "expected ranks 0 and 1")
    require(left["assets"] == right["assets"] and left["assets"]["files"] >= 7
            and re.fullmatch(r"[0-9a-f]{64}", left["assets"]["sha256"]), "different assets")
    for report in (left, right):
        rank = report["rank"]
        expected = {f"engram-l{layer}-r{rank}of2.bin" for layer in SPANS}
        require(set(report["tables"]) == expected and all(
            re.fullmatch(r"[0-9a-f]{64}", h) for h in report["tables"].values()), "wrong tables")
    return {"ranks": [0, 1], "assets": left["assets"], "tables": 4}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["--pair"]:
        parser.add_argument("--pair", nargs=2, required=True, type=Path)
        try:
            print(json.dumps(pair(*(json.loads(read(p)) for p in parser.parse_args().pair))))
        except (ValueError, KeyError, TypeError, OSError):
            print("pair check failed", file=sys.stderr)
            return 1
        return 0
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("tables", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("weights.lock.json"))
    args = parser.parse_args()
    try:
        require(0 < args.context <= 1048576, "wrong context")
        summary = assets(args.assets, args.context, read(args.lock))
        checks = tables(args.tables, args.rank)
        print(json.dumps({"rank": args.rank, "assets": summary, "tables": checks}, sort_keys=True))
    except (ValueError, KeyError, OSError, TypeError, struct.error, OverflowError) as exc:
        print(f"rank check failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
