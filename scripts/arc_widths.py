"""Print a patch for the ArcFlash 1214 build. Never edit the input tree."""

import argparse
from difflib import unified_diff
from hashlib import sha256
import os
from pathlib import Path
import sys


FAMILY = Path("zig/src/families/deepseek_v41")
# TensorFold 1ce28b9 with the ArcFlash a8d7473 patch series applied.
# Each rule pins both versions so partial edits and changed inputs fail closed.
RULES = {
    "config.zig": (
        "dded6fa5f5296593b3bca88447424eb37ffe766b9ac0511433d07e39f30e7885",
        "334d516e35f349dd29f0c693564483454703c61a5d3912ec1277faa15586e8b1",
        [("    experts: u32 = 384,", "    experts: u32 = 256,")],
    ),
    "block.zig": (
        "4679c2893dd1731f0526663a16a86fb33a016cb764955d0806215b88ae48c1a1",
        "6206dc994b3ff23a8c55826002e333fef15cac9768bce45c8c6f127886e0c8dc",
        [("gm_uniform: [20][2]u8", "gm_uniform: [(Config{}).layers][2]u8"),
         ("w1.len != 384 or w2.len != 384 or w3.len != 384",
          "(w1.len != 384 and w1.len != 256) or w2.len != w1.len or w3.len != w1.len")],
    ),
    "gm2pf.zig": (
        "0f9fea3eb287c548c202862ce282f0629aecafffe20f722ca72b7e8ef0390706",
        "f4d10add207e23b4703c773ea8bf30f693bbb713ed6ce509154e735f861f292c",
        [("r.Et != 384 or r.I != 1152",
          "(r.Et != 384 and r.Et != 256) or r.Et != e.cfg.experts or r.I != 1152")],
    ),
}


def make_patch(root, experts, fixed):
    lines = []
    for name, (original, target, edits) in RULES.items():
        relative = FAMILY / name
        path = Path(os.path.abspath(root / relative))
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"expected a regular file without links: {relative}")
        data = path.read_bytes()
        if sha256(data).hexdigest() != original:
            raise ValueError(f"expected the pinned ArcFlash source: {relative}")
        enabled = experts == 256 if name == "config.zig" else fixed
        if not enabled:
            continue
        before = after = data.decode("utf-8")
        for old, new in edits:
            after = after.replace(old, new)
        if sha256(after.encode()).hexdigest() != target:
            raise ValueError(f"unexpected result: {relative}")
        lines.extend(unified_diff(before.splitlines(True), after.splitlines(True),
                                  f"a/{relative}", f"b/{relative}"))
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="TensorFold root with ArcFlash patches applied")
    parser.add_argument("--experts", type=int, choices=(256, 384), required=True)
    parser.add_argument("--fixed-widths", action="store_true",
                        help="extend uniform-width prefill planning to all backbone layers")
    args = parser.parse_args()
    if args.experts == 384 and not args.fixed_widths:
        parser.error("stock ArcFlash already uses 384 experts")
    try:
        result = make_patch(args.source, args.experts, args.fixed_widths)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.buffer.write(result.encode())


if __name__ == "__main__":
    main()
