"""Make a separate Plus-Ten 1214 copy with the six Mia Engram projections."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import BUFFER, check_dir, checked_file, manifest, require, verify

INDEX = "model.safetensors.index.json"
EXTRA = "engram-projections.safetensors"
# SHA256 of sorted 'sha256  filename\n' lines for the 45 shards and six
# support files at Plus-Ten 3953ff76ef9b44de9ec3006c05ede2810848dfc4.
PLUS = "01e8208ed0f5077c335602fc2180633ffba1a7b757d40b6bff096f4c7f88dde1"
PLUS_INDEX_BYTES = 12234744
PLUS_INDEX = "4c4b55ddaf8f8ae05c800efe3e018fe3b2d3088ca3ba273b6282e00fe91484bb"
SUPPORT = {"LICENSE", "chat_template.jinja", "config.json", "tokenizer.json", "tokenizer_config.json"}
FIELDS = {"k_weight": ("BF16", [4, 5120]), "q_weight": ("BF16", [4, 5120]),
          "wkv.weight": ("F16", [25600, 6144])}


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def identity(path):
    st = path.lstat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def projections(mia, specs):
    cancel = threading.Event()
    require(checked_file(mia / INDEX) == specs[INDEX]["bytes"], "wrong Mia index length")
    raw = (mia / INDEX).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == specs[INDEX]["sha256"], "Mia index mismatch")
    owners = json.loads(raw)["weight_map"]
    parts = {}
    for layer in (1, 14):
        prefix = f"layers.{layer}.engram."
        shard = owners[prefix + "k_weight"]
        path = mia / shard
        before = identity(path)
        verify(path, specs[shard], cancel)
        with path.open("rb") as src:
            length = int.from_bytes(src.read(8), "little")
            require(0 < length <= 16 << 20, "bad header length")
            header = json.loads(src.read(length))
        for suffix, (dtype, shape) in FIELDS.items():
            key = prefix + suffix
            tensor = header[key]
            a, b = tensor["data_offsets"]
            require(owners[key] == shard and tensor["dtype"] == dtype and tensor["shape"] == shape
                    and 0 <= a < b <= specs[shard]["bytes"] - 8 - length
                    and b - a == 2 * math.prod(shape), f"unexpected tensor {key}")
            parts[key] = path, 8 + length + a, b - a, before
    return parts


def write_shard(path, parts):
    header, size = {}, 0
    for key, (_, _, count, _) in parts.items():
        dtype, shape = FIELDS[key.split(".engram.")[1]]
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[size, size + count])
        size += count
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    expected = hashlib.sha256()
    with path.open("xb") as dst:
        prefix = len(raw).to_bytes(8, "little") + raw
        dst.write(prefix)
        expected.update(prefix)
        for source, offset, remaining, before in parts.values():
            with source.open("rb") as src:
                src.seek(offset)
                while remaining:
                    block = src.read(min(remaining, BUFFER))
                    require(block, "short projection")
                    dst.write(block)
                    expected.update(block)
                    remaining -= len(block)
            require(identity(source) == before, "Mia input changed")
        dst.flush()
        os.fsync(dst.fileno())
    require(digest(path) == expected.hexdigest(), "projection readback failed")
    return size, expected.hexdigest()


def prepare(mia, plus, output):
    for folder in (mia, plus, output.parent):
        check_dir(folder)
    require(mia != plus and all(source not in output.parents for source in (mia, plus)),
            "use a new output outside both inputs")
    require(not os.path.lexists(output), "output exists")
    require(checked_file(plus / INDEX) == PLUS_INDEX_BYTES, "expected the stock Plus-Ten 1214 index")
    raw = (plus / INDEX).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PLUS_INDEX, "Plus-Ten index mismatch")
    index = json.loads(raw)
    weights = index["weight_map"]
    names = set(weights.values()) | SUPPORT
    files = {name: checked_file(plus / name) for name in names}
    require(all(files.values()), "missing Plus-Ten file")
    lock = manifest(Path(__file__).with_name("weights.lock.json").read_bytes())["model"]
    parts = projections(mia, {f["name"]: f for f in lock["files"]})
    require(weights.keys().isdisjoint(parts) and EXTRA not in names, "projection collision")
    needed = sum(files.values()) + sum(n for _, _, n, _ in parts.values()) + (64 << 20)
    require(shutil.disk_usage(output.parent).free >= needed, "allow 191 GiB for the copy")
    output.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        target = Path(tmp)
        hashes = {INDEX: PLUS_INDEX}

        def copy(name):
            shutil.copyfile(plus / name, target / name)
            return name, digest(target / name)

        # Wait for both copies before checking the inventory or discarding the staging directory.
        with ThreadPoolExecutor(max_workers=2) as pool:
            hashes.update(pool.map(copy, sorted(names)))
        lines = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes))
        require(hashlib.sha256(lines.encode()).hexdigest() == PLUS, "Plus-Ten copy mismatch")
        added, sha = write_shard(target / EXTRA, parts)
        weights.update(dict.fromkeys(parts, EXTRA))
        meta = index["metadata"]
        meta["total_size"] += added
        meta["engram_source"] = "Mia 1214 " + lock["revision"] + " projections only, tables separate"
        new_index = target / INDEX
        new_index.write_text(json.dumps(index, indent=2) + "\n")
        require(json.loads(new_index.read_bytes()) == index, "index readback failed")
        receipt = {"projection_bytes": added, "shard_sha256": sha, "index_sha256": digest(new_index)}
        target.rename(output / "model")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mia", "plus", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(prepare(args.mia.absolute(), args.plus.absolute(), args.output.absolute())))
