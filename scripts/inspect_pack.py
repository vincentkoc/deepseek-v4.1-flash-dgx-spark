"""Inspect public checkpoint layouts and optionally compare REAP gate rows."""
import argparse
from functools import partial
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import threading
from urllib.request import ProxyHandler, build_opener

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import PublicRedirect, manifest, read_range, require

PACKS = {
    "mia": ("Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw",
             "deadcf390b3057d7d4b359ba26dc42fb9a071635"),
    "jay": ("jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw",
             "41c972505348cffc34892f03d19af5aa9225d496"),
    "plus": ("Plus-Ten/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw",
              "3953ff76ef9b44de9ec3006c05ede2810848dfc4"),
    "beast": ("randomllama/DeepSeek-V4.1-Flash-1214-BeastLlama",
               "3f033ea0bcae86349da7a6f783637d8817987d77"),
    "sfx": ("sfxnz/DeepSeek-V4.1-Flash-1214-EXL3",
             "72eafca558ce82ae241ee81e9937a64e843ce26c"),
    "reap": ("kryat/DeepSeek-V4.1-Flash-1214-REAP-256E-EXL3-2.9bpw",
              "3c36b03fb951ac360c862c2aeeb808341bc3e94e"),
    "native": ("deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "1589ebaad349c28fa53ee02584ff0b48c1728522"),
    "legacy256": ("LibertAIDAI/DeepSeek-V4.1-Flash-REAP-256E",
                   "76ced425f1b8200e0aae6f9a926d23396275e210"),
    "legacy272": ("LibertAIDAI/DeepSeek-V4.1-Flash-REAP-272E",
                   "f792019bcb369768220f01088f0f7af230786982"),
}
INDEX = "model.safetensors.index.json"
# Retained indices, not indices in the parent. Include the last slot.
SAMPLES = {5: 127, 34: 255}
FIELDS = {"mul1": ("mul1", "suh", "svh", "trellis"), "mcg": ("mcg", "suh", "svh", "trellis"),
          "native": ("weight", "scale")}


def layout(weights, section, layers, count):
    groups = {}
    for key in weights:
        if not key.startswith(section + ".") or ".ffn.experts." not in key:
            continue
        match = re.fullmatch(r"\w+\.(\d+)\.ffn\.experts\.(\d+)\.(w[123]\.\w+)", key)
        require(match, "unexpected expert key")
        layer, expert = int(match[1]), int(match[2])
        require(layer < layers and expert < count, "expert outside config")
        groups.setdefault((layer, expert), set()).add(match[3])
    require(len(groups) == layers * count, "incomplete expert coverage")
    fields = groups[0, 0]
    require(all(v == fields for v in groups.values()), "inconsistent expert tensors")
    for label, suffixes in FIELDS.items():
        if fields == {f"w{i}.{s}" for s in suffixes for i in (1, 2, 3)}:
            return label
    raise ValueError("unknown packing")


def inspect(config, weights, files, known):
    cfg = config.get("text_config", config)
    n = cfg["n_routed_experts"]
    require(n in (256, 272, 384) and cfg["num_experts_per_tok"] == 6
            and cfg["num_hidden_layers"] == 40 and cfg["num_nextn_predict_layers"] == 3
            and cfg["dspark_n_routed_experts"] == 128 and cfg["dspark_num_experts_per_tok"] == 3,
            "unexpected model shape")
    shards = set(weights.values())
    present = [files[name] for name in shards if name in files]
    require(all(f["size"] > 0 and re.fullmatch("[0-9a-f]{64}", f["lfs"]["sha256"]) for f in present),
            "missing shard size or hash")
    projections = {}
    for layer in (1, 14):
        prefix = f"layers.{layer}.engram.wkv."
        projections[layer] = sorted(k.removeprefix(prefix) for k in weights if k.startswith(prefix))
    return {
        "experts": n, "backbone": layout(weights, "layers", 40, n),
        "mtp": layout(weights, "mtp", 3, 128),
        "engram_wkv": projections,
        "vision_keys": sum(key.startswith("vision.") for key in weights),
        "missing": sorted(shards - files.keys()),
        "listed_bytes": sum(f["size"] for f in present),
        "matching_bytes": sum(f["size"] for f in present if (f["size"], f["lfs"]["sha256"]) in known),
    }


def check_routers(header, n, layers):
    for layer in layers:
        base = f"layers.{layer}.ffn.gate."
        for key, shape in (("weight", [n, 5120]), ("bias", [n]), ("bias_vl", [n])):
            require(header[base + key]["shape"] == shape, f"router shape mismatch in layer {layer}")


def tensor_ranges(fetch, path, base, spans):
    """Combine adjacent payloads without requesting gaps or crossing the range budget."""
    groups = []
    start = end = 0
    for a, b, key in sorted((a, b, key) for key, (a, b) in spans.items()):
        require(type(a) is int and type(b) is int and end <= a < b <= a + (16 << 20), "bad tensor span")
        if not groups or a != end or b - start > 16 << 20:
            groups.append([])
            start = a
        groups[-1].append((a, b, key))
        end = b

    data = {}
    for group in groups:
        start, stop = group[0][0], group[-1][1]
        block = memoryview(fetch(path, base + start, base + stop))
        require(len(block) == stop - start, "short tensor")
        for a, b, key in group:
            data[key] = block[a - start:b - start]
    return data


def router(fetch, path, base, header, layer, count):
    # Hash each weight row together with both biases, regardless of their order on disk.
    fields = (("weight", "F16", 10240), ("bias", "F16", 2), ("bias_vl", "F32", 4))
    spans = {}
    for key, dtype, width in fields:
        spec = header[f"layers.{layer}.ffn.gate.{key}"]
        a, b = spec["data_offsets"]
        require(spec["dtype"] == dtype and b - a == width * count, "gate layout")
        spans[key] = a, b
    data = tensor_ranges(fetch, path, base, spans)
    columns = [[data[k][i:i + width] for i in range(0, len(data[k]), width)] for k, _, width in fields]
    return [hashlib.sha256(b"".join(row)).digest() for row in zip(*columns, strict=True)], data


def retained(parent, child):
    require(len(parent) == len(set(parent)) == 384 and len(child) == 256, "ambiguous router")
    index = {v: i for i, v in enumerate(parent)}
    indices = [index.get(row, -1) for row in child]
    require(-1 not in indices and sorted(set(indices)) == indices, "router or bias mismatch")
    return indices


def expert(fetch, path, base, header, layer, slot):
    specs = {}
    for projection in ("w1", "w2", "w3"):
        for part in FIELDS["mul1"]:
            key = f"{projection}.{part}"
            spec = header[f"layers.{layer}.ffn.experts.{slot}.{key}"]
            a, b = spec["data_offsets"]
            require(0 <= a < b <= a + (8 << 20), "expert tensor range")
            specs[key] = spec
    data = tensor_ranges(fetch, path, base, {k: v["data_offsets"] for k, v in specs.items()})
    return {key: (spec["dtype"], spec["shape"], hashlib.sha256(data[key]).digest())
            for key, spec in specs.items()}


def count_payload(header, totals, widths, by_expert):
    """Count stored bytes including quantization scales, without fetching tensor data."""
    cursor = 0
    for name, tensor in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
        start, end = tensor["data_offsets"]
        require(type(start) is int and type(end) is int and start == cursor <= end, "invalid payload span")
        if name.startswith("layers.") and ".ffn.experts." in name:
            group = "routed"
            _, layer, _, _, slot, projection, _ = name.split(".")
            key = int(layer), int(slot)
            by_expert[key] = by_expert.get(key, 0) + end - start
            if name.endswith(".trellis"):
                shape = tensor["shape"]
                require(tensor["dtype"] == "I16" and len(shape) == 3
                        and all(type(d) is int and d > 0 for d in shape)
                        and math.prod(shape) * 2 == end - start, "invalid trellis shape")
                gate_up, down = widths.setdefault(int(layer), ([], []))
                (down if projection == "w2" else gate_up).append(shape[2])
        elif name.startswith("mtp."):
            group = "draft"
        elif name.startswith("layers.") and name.endswith((".engram.embed.weight", ".engram.embed.scale")):
            # Native shards put small projections alongside the two large lookup tables.
            group = "engram"
        else:
            group = "other"
        totals[group] += end - start
        cursor = end


def top_six_bytes(by_expert, experts):
    """Bounds for six distinct routed slots per layer, independent of routing frequency."""
    require(experts >= 6 and len(by_expert) == 40 * experts, "missing routed payloads")
    lower = upper = 0
    for layer in range(40):
        sizes = sorted(by_expert.get((layer, i), 0) for i in range(experts))
        require(sizes[0] > 0, "empty expert")
        lower += sum(sizes[:6])
        upper += sum(sizes[-6:])
    return {"min": lower, "max": upper}


def uniform_layers(widths, experts):
    """A fixed-width gate kernel needs both w1 and w3 to agree across every routed expert."""
    require(widths.keys() == set(range(40)), "missing trellis layer")
    counts = {"gate_up_40": 0, "gate_up_48": 0, "down_48": 0}
    for gate_up, down in widths.values():
        require(len(gate_up) == 2 * experts and len(down) == experts, "missing expert widths")
        words = set(gate_up)
        counts["gate_up_40"] += words == {40}
        counts["gate_up_48"] += words == {48}
        counts["down_48"] += set(down) == {48}
    return counts


def read_header(read, name):
    prefix = read(name, 0, 8)
    size = int.from_bytes(prefix, "little")
    require(len(prefix) == 8 and 0 < size <= 3 << 20, "header budget")
    raw = read(name, 8, 8 + size)
    require(len(raw) == size, "short header")
    keys = json.loads(raw)
    keys.pop("__metadata__", None)
    return prefix + raw, keys


def catalog(name):
    repo, revision = PACKS[name]
    client = build_opener(ProxyHandler({}), PublicRedirect())
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    with client.open(url, timeout=45) as r:
        data = r.read(1_048_577)
        require(r.status == 200 and len(data) <= 1_048_576, "invalid catalog")
    catalog = json.loads(data)
    require(catalog["sha"] == revision, "wrong revision")
    files = {f["rfilename"]: f for f in catalog["siblings"]}
    require(len(files) == len(catalog["siblings"]), "duplicate filename")

    def fetch(path, start=0, stop=None):
        size = files[path]["size"]
        end = size if stop is None else stop
        require(0 <= start < end <= size and end - start <= 16 << 20, "range budget")
        out = io.BytesIO()
        read_range(client, f"https://huggingface.co/{repo}/resolve/{revision}/{path}", out,
                   size, start, end, threading.Event())
        return out.getvalue()

    return files, fetch


def probe(name, known, routers=False, rows=None, *, headers=False):
    files, fetch = catalog(name)
    weights = json.loads(fetch(INDEX))["weight_map"]
    result = inspect(json.loads(fetch("config.json")), weights, files, known)
    # One representative expert shard by default. The first eight bytes give the JSON header length.
    field = FIELDS[result["backbone"]][0]
    sample = weights[f"layers.5.ffn.experts.0.w1.{field}"]
    shards = {sample: []}
    if headers:
        shards = {path: [] for path in sorted(set(weights.values()))}
        require(0 < len(shards) <= 128 and not result["missing"], "need a complete index with at most 128 shards")
        result["payload_bytes"] = {"routed": 0, "draft": 0, "engram": 0, "other": 0}
    if routers or headers:
        for layer in range(40):
            path = weights[f"layers.{layer}.ffn.gate.weight"]
            shards.setdefault(path, []).append(layer)
    widths, by_expert = {}, {}
    for path, layers in shards.items():
        require(re.fullmatch(r"[\w-]+\.safetensors", path), "unexpected shard name")
        raw, header = read_header(fetch, path)
        require(header.keys() == {k for k, shard in weights.items() if shard == path}
                and max(v["data_offsets"][1] for v in header.values()) == files[path]["size"] - len(raw),
                "sample disagrees with index or length")
        check_routers(header, result["experts"], layers)
        if headers:
            count_payload(header, result["payload_bytes"], widths, by_expert)
        if rows is not None:
            for layer in layers:
                gate = router(fetch, path, len(raw), header, layer, result["experts"])[0]
                # Keep only the two sample headers until we know the original expert IDs.
                read = partial(expert, fetch, path, len(raw), header, layer) if layer in SAMPLES else None
                rows[layer] = gate, read
    if headers:
        result["top_six_bytes"] = top_six_bytes(by_expert, result["experts"])
        if result["backbone"] != "native":
            result["uniform_layers"] = uniform_layers(widths, result["experts"])
    result.update(name=name, revision=PACKS[name][1], headers=len(shards), routers=40 if routers or headers else 0)
    return result


def compare_reap(known):
    parent, child = {}, {}
    probe("mia", known, True, parent)
    result = probe("reap", known, True, child)
    mapping = [retained(parent[i][0], child[i][0]) for i in range(40)]
    # Preserve layer and retained-slot order, including original IDs above 255.
    ids = b"".join(slot.to_bytes(2, "little") for layer in mapping for slot in layer)
    result["mapping_sha256"] = hashlib.sha256(ids).hexdigest()
    result["matched_router_rows"] = sum(map(len, mapping))
    result["matched_experts"] = []
    for layer, slot in SAMPLES.items():
        original = mapping[layer][slot]
        require(parent[layer][1](original) == child[layer][1](slot), f"expert mismatch in layer {layer}")
        result["matched_experts"].append({"layer": layer, "original": original, "retained": slot})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", choices=PACKS, nargs="+")
    parser.add_argument("--routers", action="store_true", help="check router and both bias shapes on every layer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headers", action="store_true", help="count payload bytes and check uniform expert widths from all headers")
    mode.add_argument("--lineage", action="store_true", help="check REAP routers, biases and two experts against Mia (~357 MiB)")
    args = parser.parse_args()
    if args.lineage and args.pack != ["reap"]:
        parser.error("--lineage requires just the reap pack")
    lock = manifest(Path(__file__).with_name("weights.lock.json").read_bytes())
    known = {(f["bytes"], f["sha256"]) for group in ("model", "engram") for f in lock[group]["files"]}
    for name in dict.fromkeys(args.pack):
        try:
            report = compare_reap(known) if args.lineage else probe(name, known, args.routers, headers=args.headers)
            print(json.dumps(report), flush=True)
        except Exception as error:
            raise SystemExit(f"{name} check failed ({type(error).__name__})") from None
