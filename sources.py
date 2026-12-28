"""Materialize pinned, public build inputs outside any checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
from bundle import LOCK, require
from engine_config import CONFIG_SHA

NCCL = {"repo": "NVIDIA/nccl", "commit": "351f33fd087e0c4d0cfb99f1c61dc13da7996c28"}
REF = ("0001-spark-stack-060.patch", "0002-deepseek-v41-family.patch",
       "0003-dsv41-literal-added-tokens.patch")
STACK = "eec23deb446f8c5786c36a04a6d4e25df8de4d094725120ba67627cd39b0fd17"
REFERENCE = "032e8d16a402e6a555bf4416d17f9cafc01a769995bc855e2c1d6a8c2b6a6666"
SELECT = {
    "jayref": ("engine/zig/tools/zig/",),
    "jaypatch": tuple("patches/" + name for name in REF),
    "nccl": ("LICENSE.txt", "ThirdPartyNotices.txt", "Makefile", "src/", "makefiles/"),
}
TAG = "refs/tags/v0.2.8"
TAG_OBJECT = "520e25b19c6296bd45e763626618551fb898fef9"


def download(url, dest, binary=False):
    headers = ["-H", "Accept: application/octet-stream"] if binary else []
    with dest.open("xb") as output:
        subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                        "--connect-timeout", "30", "--max-time", "900", "--max-filesize", str(512 << 20),
                        *headers, url], stdin=subprocess.DEVNULL, stdout=output, check=True)


def unpack(source, dest, revision):
    # Never extract metadata, links or permissions. Some reference repositories
    # include checkpoints and environment files unrelated to the compiler.
    allowed = SELECT.get(dest.name)
    prefix = revision["repo"].split("/")[1] + "-" + revision["commit"]
    total = count = 0
    dest.mkdir(mode=0o700)
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            require(parts and parts[0] == prefix and ".." not in parts and ".git" not in parts
                    and "\\" not in member.name and not member.name.startswith("/"), "archive path")
            if member.isdir():
                continue
            rel = "/".join(parts[1:])
            if allowed and not any(rel.startswith(a) if a.endswith("/") else rel == a for a in allowed):
                continue
            total += member.size
            count += 1
            require(rel and member.isfile() and total <= 700 << 20 and count <= 60000, "archive member")
            path = dest.joinpath(*parts[1:])
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as data, path.open("xb") as out:
                shutil.copyfileobj(data, out)
            require(path.stat().st_size == member.size, "short file")
    require(count > 0, "empty snapshot")


def git(root, *args):
    # Applying a patch under an enclosing repository can silently skip every
    # path. Stop discovery at the fresh snapshot boundary.
    env = dict(PATH=os.environ["PATH"], LC_ALL="C", GIT_TERMINAL_PROMPT="0",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_LAZY_FETCH="1",
               GIT_CEILING_DIRECTORIES=str(root.parent))
    proc = subprocess.run(["git", *args], cwd=root, check=True, env=env, text=True,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    return proc.stdout.strip()


def stack(folder, expected, digest):
    patches = sorted(folder.glob("*.patch"))
    require(len(patches) == expected, "unexpected patch count")
    check = hashlib.sha256()
    for path in patches:
        require(path.resolve() == path and path.is_file(), "unexpected patch path")
        check.update(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n".encode())
    require(check.hexdigest() == digest, "patch list or contents changed")
    return patches


def apply(base):
    config = base / "mia/scripts/config.sh"
    require(hashlib.sha256(config.read_bytes()).hexdigest() == CONFIG_SHA, "wrong configuration")
    patches = stack(base / "mia/zig/patches-upstream", 134, STACK)
    refs = stack(base / "jaypatch/patches", 3, REFERENCE)
    for name, changes in (("tf", patches), ("tfref", refs)):
        for path in changes:
            git(base / name, "apply", "--whitespace=nowarn", str(path))


def grammar(base, sources):
    root = base / "xgrammar-release.git"
    root.mkdir()
    git(root, "init", "--quiet", "--bare", "--template=")
    url = "https://github.com/" + sources["xgrammar"]["repo"] + ".git"
    git(root, "-c", "fetch.unpackLimit=1", "fetch", "--depth=1", "--no-tags",
        "--no-auto-maintenance", url, TAG + ":" + TAG)
    git(root, "fsck", "--strict")
    require(git(root, "rev-parse", TAG) == TAG_OBJECT and
            git(root, "rev-parse", TAG + "^{commit}") == sources["xgrammar"]["commit"] and
            git(root, "rev-parse", TAG + ":3rdparty/dlpack") == sources["dlpack"]["commit"],
            "unexpected grammar tag")
    for ext in ("pack", "idx"):
        require(len(list((root / "objects/pack").glob("pack-*." + ext))) == 1, "expected one pack")


def fetch(base):
    lock = json.loads(LOCK.read_bytes())
    sources = {**lock["sources"], "nccl": NCCL}
    require(base.resolve() == base and base != HERE and HERE not in base.parents,
            "choose a fresh path outside the checkout")
    base.mkdir(mode=0o700)
    for name, revision in sources.items():
        if name == "xgrammar":
            grammar(base, sources)
            continue
        print("source", name, revision["commit"], flush=True)
        url = "https://codeload.github.com/{repo}/tar.gz/{commit}".format(**revision)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            path = Path(temp) / "snapshot.tar.gz"
            download(url, path)
            unpack(path, base / name, revision)
    apply(base)
    for name, item in lock["downloads"].items():
        print("download", name, flush=True)
        path = base / name
        download(item["url"], path, binary=name == "jpeg.tar.gz")
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"], "download mismatch")
    print("Patched inputs ready. Run bundle.py for both final tree checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    os.umask(0o077)
    fetch(parser.parse_args().inputs.absolute())
