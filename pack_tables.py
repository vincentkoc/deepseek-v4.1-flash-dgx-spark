"""Build and verify local NVMe tables with TensorFold's two-rank layout."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from check_rank import LOCK, ROWSIZE, SPANS, tables
from release import install, private, require, sha_file

SAMPLES = 100000


def pack_one(packer, source, output, rank, verify=False):
    """The pack command also runs the engine's randomized readback check."""
    command = [str(packer), "verify" if verify else "pack", str(source), str(output),
               "--rank", str(rank),
               "--world", "2", "--samples", str(SAMPLES), "--seed", "1214"]
    with subprocess.Popen(command, cwd=output, stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          env={"PATH": "/usr/bin:/bin", "LANG": "C", "HOME": "/nonexistent"},
                          start_new_session=True) as child:
        try:
            _, log = child.communicate(timeout=1500)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    match = re.search(rb"PASS: (\d+) rows read back through engram_rows, 0 differ\s*$", log)
    require(child.returncode == 0 and match and int(match[1]) == 2 * (SAMPLES + 2),
            "pack or sampled verification failed")


def inventory(folder, rank):
    outputs = {f"engram-l{layer}-r{rank}of2.bin" for layer in SPANS} | {"engram-manifest.json"}
    require({f.name for f in folder.iterdir()} == outputs, "unexpected table directory")
    for f in folder.iterdir():
        private(f)
    hashes = tables(folder, rank)
    hashes["engram-manifest.json"] = sha_file(folder / "engram-manifest.json")
    return [{"name": k, "bytes": (folder / k).stat().st_size, "sha256": hashes[k]}
            for k in sorted(hashes)]


def pack_tables(root, engine, lock):
    require(os.getuid() != 0 and hashlib.sha256(lock).hexdigest() == LOCK, "wrong user or lock")
    device = private(root, directory=True).st_dev
    source = root / "engram"
    require(private(source, directory=True).st_dev == device, "wrong source device")
    required = json.loads(lock)["engram"]["files"]
    require({f.name for f in source.iterdir()} == {i["name"] for i in required}, "source set")
    packer = engine / "bin/tf-dsv41-engram-pack"
    require(private(packer).st_mode & 0o100, "missing packer")
    results = []
    directory = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for item in required:
            path = source / item["name"]
            require(private(path).st_size == item["bytes"] and sha_file(path) == item["sha256"],
                    "invalid source file")
        for rank in (0, 1):
            target = root / f"tables-r{rank}"
            if os.path.lexists(target):
                require(private(target, directory=True).st_dev == device, "wrong table device")
                files = inventory(target, rank)
                pack_one(packer, source, target, rank, verify=True)
                results.append(files)
                continue
            size = sum((split if not rank else total - split) * ROWSIZE + 4096
                       for split, total in SPANS.values())
            require(shutil.disk_usage(root).free > size + (8 << 30), "insufficient table space")
            with tempfile.TemporaryDirectory(dir=root) as workspace:
                output = Path(workspace) / "packed"
                output.mkdir(mode=0o700)
                pack_one(packer, source, output, rank)
                files = inventory(output, rank)
                # The packer syncs the data files. Commit the companion manifest
                # and directory entries before exposing the whole rank.
                with (output / "engram-manifest.json").open("rb") as manifest:
                    os.fsync(manifest.fileno())
                folder = os.open(output, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    os.fsync(folder)
                finally:
                    os.close(folder)
                require(not os.path.lexists(target), "target appeared")
                output.rename(target)
                os.fsync(directory)
                results.append(files)
        return results
    finally:
        os.close(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("engine_sha256")
    parser.add_argument("engine_bytes", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    install(args.root, "engine", args.engine_sha256, args.engine_bytes, verify_only=True)
    engine = args.root / "runtime" / ("engine-" + args.engine_sha256)
    records = pack_tables(args.root, engine, (HERE / "weights.lock.json").read_bytes())
    print(json.dumps({"tables": records, "checked_per_rank": 2 * (SAMPLES + 2)}))
