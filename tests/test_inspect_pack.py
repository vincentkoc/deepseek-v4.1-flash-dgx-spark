import copy
import hashlib
import io
import json
import struct
import unittest
from unittest.mock import patch

import inspect_pack as packs


def keys(section, fmt, experts=2):
    return {f"{section}.0.ffn.experts.{i}.w{matrix}.{suffix}": "shard"
            for i in range(experts) for matrix in (1, 2, 3) for suffix in packs.FIELDS[fmt]}


class TestPacks(unittest.TestCase):
    def test_packed_and_native(self):
        for label in ("native", "mul1", "mcg"):
            self.assertEqual(packs.layout(keys("mtp", label), "mtp", 1, 2), label)

    def test_missing_extra_or_mixed_tensors(self):
        good = keys("layers", "mul1")
        partial = dict(good)
        partial.pop(next(iter(partial)))
        for weights in (partial, keys("layers", "mul1", 3), keys("layers", "mul1", 1),
                        {**good, **keys("layers", "mcg", 1)}, {**good, "layers.1.ffn.experts.1.w1.suh": "x"}):
            with self.assertRaises(ValueError):
                packs.layout(weights, "layers", 1, 2)

    def test_missing_tables_and_verified_size(self):
        f = {"size": 9, "lfs": {"sha256": "a" * 64}}
        weights = {"x": "A", "y": "A", "vision.1": "B", "z": "C"}
        cfg = {"n_routed_experts": 256, "num_experts_per_tok": 6, "num_hidden_layers": 40,
               "num_nextn_predict_layers": 3, "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3}
        with patch.object(packs, "layout", return_value="mul1"):
            result = packs.inspect({"text_config": cfg}, weights, {"A": f, "B": dict(f, size=10)}, {(9, "a" * 64)})
            self.assertEqual((result["listed_bytes"], result["matching_bytes"]), (19, 9))
            self.assertEqual(result["missing"], ["C"])
            self.assertEqual(result["vision_keys"], 1)
            self.assertEqual(result["engram_wkv"], {1: [], 14: []})
            projected = {"layers.1.engram.wkv.weight": "A", "layers.14.engram.wkv.trellis": "A",
                         "layers.14.engram.wkv.mul1": "A", "layers.14.attn.wkv.weight": "A"}
            self.assertEqual(packs.inspect(cfg, projected, {"A": f}, set())["engram_wkv"],
                             {1: ["weight"], 14: ["mul1", "trellis"]})
            with self.assertRaises(ValueError):
                packs.inspect(dict(cfg, n_routed_experts=257), weights, {}, set())

    def test_pruned_vision_bias_must_match(self):
        gate = "layers.0.ffn.gate."
        header = {gate + "weight": {"shape": [256, 5120]}, gate + "bias": {"shape": [256]},
                  gate + "bias_vl": {"shape": [384]}}
        with self.assertRaisesRegex(ValueError, "router shape"):
            packs.check_routers(header, 256, [0])
        header[gate + "bias_vl"]["shape"] = [256]
        packs.check_routers(header, 256, [0])

    def test_only_reads_catalog_index_config_and_header(self):
        name = "model-L05.safetensors"
        key = "layers.5.ffn.experts.0.w1.mul1"
        header = json.dumps({key: {"data_offsets": [0, 80]}}).encode()
        prefix = len(header).to_bytes(8, "little") + header
        contents = {name: prefix, "config.json": b"{}", packs.INDEX: json.dumps({"weight_map": {key: name}}).encode()}
        catalog = {"sha": packs.PACKS["mia"][1],
                   "siblings": [{"rfilename": k, "size": len(v) + (80 if k == name else 0)}
                                for k, v in contents.items()]}

        def probe(meta, client):
            client.open.return_value = io.BytesIO(json.dumps(meta).encode())
            client.open.return_value.status = 200
            return packs.probe("mia", set())

        def read(client, url, buf, size, start, end, cancel):
            data = contents[url.split("/")[-1]]
            self.assertLessEqual(end, len(data))
            buf.write(data[start:end])

        with patch.object(packs, "read_range", side_effect=read), patch.object(packs, "build_opener") as build, \
                patch.object(packs, "inspect", return_value={"experts": 384, "backbone": "mul1"}):
            self.assertEqual(probe(catalog, build.return_value)["headers"], 1)
            mismatch = copy.deepcopy(catalog)
            mismatch["siblings"][0]["size"] += 1
            with self.assertRaisesRegex(ValueError, "sample disagrees"):
                probe(mismatch, build.return_value)
            with self.assertRaisesRegex(ValueError, "wrong revision"):
                probe(dict(catalog, sha="b" * 40), build.return_value)
            contents[name] = (4 << 20).to_bytes(8, "little")
            with self.assertRaisesRegex(ValueError, "header budget"):
                probe(catalog, build.return_value)

    def test_all_headers_count_routed_draft_and_other_bytes(self):
        weights, parts, catalog = {}, {}, []
        for i in range(2):
            filename = f"model-L0{i}.safetensors"
            # Split layers across files and put the last span first in the header.
            header = {}
            pos = 0
            for layer in range(i, 40, 2):
                for field, shape in (("weight", [7, 5120]), ("bias", [7]), ("bias_vl", [7])):
                    header[f"layers.{layer}.ffn.gate.{field}"] = dict(data_offsets=[pos, pos + 1], shape=shape)
                    pos += 1
                for slot in range(7):
                    for field, size in (("weight", slot + 1), ("scale", 1)):
                        name = f"layers.{layer}.ffn.experts.{slot}.w1.{field}"
                        header[name] = dict(data_offsets=[pos, pos + size])
                        pos += size
            header = {f"mtp.{i}.ffn.experts.0.w1.weight": dict(data_offsets=[pos, pos + 3]), **header}
            weights.update(dict.fromkeys(header, filename))
            blob = json.dumps(header).encode()
            parts[filename] = len(blob).to_bytes(8, "little") + blob
            catalog.append(dict(rfilename=filename, size=8 + len(blob) + pos + 3))
        parts[packs.INDEX] = json.dumps(dict(weight_map=weights)).encode()
        parts["config.json"] = b"{}"
        catalog.extend(dict(rfilename=p, size=len(parts[p])) for p in (packs.INDEX, "config.json"))

        def read(client, url, buf, size, start, end, cancel):
            data = parts[url.split("/")[-1]]
            self.assertLessEqual(end, len(data))
            buf.write(data[start:end])

        result = dict(experts=7, backbone="native", missing=[])
        with patch.object(packs, "read_range", side_effect=read), patch.object(packs, "build_opener") as build, \
                patch.object(packs, "inspect", return_value=result):
            def run():
                meta = dict(sha=packs.PACKS["mia"][1], siblings=catalog)
                response = io.BytesIO(json.dumps(meta).encode())
                response.status = 200
                build.return_value.open.return_value = response
                return packs.probe("mia", set(), headers=True)

            report = run()
            self.assertEqual((report["routers"], report["headers"]), (40, 2))
            self.assertEqual(report["payload_bytes"], dict(routed=1_400, draft=6, engram=0, other=120))
            self.assertEqual(report["top_six_bytes"], {"min": 1_080, "max": 1_320})
            self.assertNotIn("uniform_layers", report)
            result["missing"] = ["shard"]
            with self.assertRaisesRegex(ValueError, "complete index"):
                run()

    def test_engram_counts_only_lookup_weights_and_scales(self):
        totals = dict(engram=0, draft=0, other=0)
        header = {
            "layers.1.engram.embed.weight": dict(data_offsets=[0, 32]),
            "layers.1.engram.embed.scale": dict(data_offsets=[32, 33]),
            "layers.1.engram.q_weight": dict(data_offsets=[33, 35]),
            "layers.14.engram.embed.weight": dict(data_offsets=[35, 99]),
            "layers.14.engram.embed.scale": dict(data_offsets=[99, 101]),
            "layers.14.engram.wkv.weight": dict(data_offsets=[101, 111]),
            "layers.14.engram.wkv.scale": dict(data_offsets=[111, 113]),
            "mtp.0.embed.weight": dict(data_offsets=[113, 116]),
        }
        packs.count_payload(header, totals, {}, {})
        self.assertEqual(totals, dict(engram=99, draft=3, other=14))

    def test_top_six_checks_each_layer(self):
        sizes = {(layer, slot): 11 for layer in range(40) for slot in range(8)}
        self.assertEqual(packs.top_six_bytes(sizes, 8), {"min": 2_640, "max": 2_640})
        sizes[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "empty expert"):
            packs.top_six_bytes(sizes, 8)
        del sizes[0, 0]
        with self.assertRaisesRegex(ValueError, "missing routed"):
            packs.top_six_bytes(sizes, 8)

    def test_widths_follow_all_shards_and_exclude_mtp(self):
        widths = {}
        for expert in (0, 1):
            header = {"mtp.0.ffn.experts.0.w1.trellis": dict(data_offsets=[0, 6])}
            cursor = 6
            for layer in range(40):
                for w in (1, 2, 3):
                    words = 40 if w != 2 and layer < 8 else 48
                    if expert == 1 and (layer, w) in ((1, 3), (12, 2)):
                        words = 32
                    name = f"layers.{layer}.ffn.experts.{expert}.w{w}.trellis"
                    header[name] = dict(shape=[1, 1, words], dtype="I16",
                                        data_offsets=[cursor, cursor + words * 2])
                    cursor += words * 2
            packs.count_payload(header, {"draft": 0, "routed": 0}, widths, {})
        self.assertEqual(packs.uniform_layers(widths, 2),
                         {"gate_up_40": 7, "gate_up_48": 32, "down_48": 39})
        with self.assertRaisesRegex(ValueError, "missing expert"):
            packs.uniform_layers(widths, 3)
        del widths[39]
        with self.assertRaisesRegex(ValueError, "missing trellis"):
            packs.uniform_layers(widths, 2)

    def test_trellis_byte_count_and_shape_must_match(self):
        key = "layers.0.ffn.experts.0.w2.trellis"
        for shape in ([1, 1, 48], [1, 40], [True, 1, 40], [-1, -1, 40]):
            header = {key: dict(dtype="I16", shape=shape, data_offsets=[0, 80])}
            with self.assertRaisesRegex(ValueError, "invalid trellis"):
                packs.count_payload(header, {"routed": 0}, {}, {})

    def test_header_accounting_rejects_gaps_and_overlaps(self):
        for start in (0, 2, True):
            header = {"a": dict(data_offsets=[0, 1]), "b": dict(data_offsets=[start, 3])}
            with self.assertRaisesRegex(ValueError, "payload span"):
                packs.count_payload(header, {"other": 0}, {}, {})

    def test_adjacent_ranges_preserve_offsets_without_reading_gaps(self):
        data = b"header" + b"ab" + b"gap" + b"cdef"
        reads = []

        def fetch(path, start, stop):
            reads.append((path, start, stop))
            return data[start:stop]

        parts = packs.tensor_ranges(fetch, "shard", 6, {"b": (7, 9), "a": (0, 2), "c": (5, 7)})
        self.assertEqual(reads, [("shard", 6, 8), ("shard", 11, 15)])
        self.assertEqual(parts, {"a": b"ab", "c": b"cd", "b": b"ef"})

    def test_range_budget_splits_only_between_tensors(self):
        limit = 16 << 20
        reads = []

        def fetch(path, start, stop):
            reads.append((start, stop))
            return bytes(stop - start)

        packs.tensor_ranges(fetch, "shard", 8, {0: (0, 1), 1: (1, limit), 2: (limit, limit + 1)})
        self.assertEqual(reads, [(8, 8 + limit), (8 + limit, 9 + limit)])

    def test_bad_ranges_fail_before_fetch(self):
        for spans in ([(0, 2), (1, 3)], [(1, 2), (1, 2)], [(0, 0)], [(-1, 1)], [(0, (16 << 20) + 1)]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                packs.tensor_ranges(lambda *_: self.fail("unexpected read"), "shard", 8, dict(enumerate(spans)))

    def test_gate_rows_keep_logical_order_and_require_both_biases(self):
        prefix = "layers.0.ffn.gate."
        weight = b"w" * 10240
        header = {prefix + "weight": {"dtype": "F16", "data_offsets": [9, 9 + len(weight)]},
                  prefix + "bias": {"dtype": "F16", "data_offsets": [7, 9]},
                  prefix + "bias_vl": {"dtype": "F32", "data_offsets": [0, 4]}}
        buf = b"header" + b"view" + b"gap" + b"hi" + weight

        def fetch(_, a, b):
            return buf[a:b]

        rows, fields = packs.router(fetch, "shard", 6, header, 0, 1)
        self.assertEqual(rows, [hashlib.sha256(weight + b"hiview").digest()])
        self.assertEqual(fields, {"weight": weight, "bias": b"hi", "bias_vl": b"view"})
        buf = buf[:-1]
        with self.assertRaisesRegex(ValueError, "short tensor"):
            packs.router(fetch, "shard", 6, header, 0, 1)

    def test_exact_parent_rows_and_both_biases(self):
        def rows(n, bad=None):
            spec = {}
            buf = b"header"
            for k, dtype, w in (("weight", "F16", 10240), ("bias", "F16", 2), ("bias_vl", "F32", 4)):
                spec[f"layers.5.ffn.gate.{k}"] = {"dtype": dtype, "data_offsets": [len(buf)-6, len(buf)-6+n*w]}
                buf += b"".join((i + int(k == bad)).to_bytes(w, "little") for i in range(n))
            return packs.router(lambda _, a, b: buf[a:b], "a", 6, spec, 5, n)[0]

        parent = rows(384)
        self.assertEqual(packs.retained(parent, rows(256)), list(range(256)))
        for child in (rows(256, "bias"), rows(256, "bias_vl"), parent[:255], parent[:256][::-1],
                      parent[:255] + [parent[0]]):
            with self.assertRaises(ValueError):
                packs.retained(parent, child)

    def test_expert_fingerprint_covers_all_three_projections(self):
        header = {k: {"shape": [1], "dtype": "I16", "data_offsets": [2*i, 2*i+2]}
                  for i, k in enumerate(keys("layers", "mul1", 1))}
        buf = b"header" + bytes(range(24))

        def read(data):
            return packs.expert(lambda path, a, b: data[a:b], "a", 6, header, 0, 0)

        baseline = read(buf)
        self.assertEqual(len(baseline), 12)
        for i in range(12):
            changed = bytearray(buf)
            changed[6 + 2*i] ^= 1
            self.assertNotEqual(read(changed), baseline)
        with self.assertRaisesRegex(ValueError, "short tensor"):
            read(buf[:-1])
        header["layers.0.ffn.experts.0.w1.svh"]["shape"] = [2]
        self.assertNotEqual(read(buf), baseline)

    def test_lineage_follows_retained_ids_and_rejects_wrong_expert(self):
        def fixture(name, known, routers, rows):
            for layer in range(40):
                if name == "mia":
                    rows[layer] = list(range(384)), lambda i: i
                else:
                    start = 127 if layer == shifted else 128
                    rows[layer] = list(range(start, start + 256)), lambda i: i + offset
            return {}

        with patch.object(packs, "probe", side_effect=fixture):
            offset, shifted = 128, 0
            report = packs.compare_reap(set())
            self.assertEqual(report["matched_router_rows"], 10240)
            self.assertEqual(report["matched_experts"], [
                {"layer": 5, "original": 255, "retained": 127},
                {"layer": 34, "original": 383, "retained": 255},
            ])
            first = struct.pack("<256H", *range(127, 383))
            rest = struct.pack("<256H", *range(128, 384))
            self.assertEqual(report["mapping_sha256"], hashlib.sha256(first + rest * 39).hexdigest())
            shifted = 39
            moved = packs.compare_reap(set())
            self.assertEqual(moved["mapping_sha256"], hashlib.sha256(rest * 39 + first).hexdigest())
            self.assertNotEqual(moved["mapping_sha256"], report["mapping_sha256"])
            offset = 0
            with self.assertRaisesRegex(ValueError, "expert mismatch"):
                packs.compare_reap(set())
