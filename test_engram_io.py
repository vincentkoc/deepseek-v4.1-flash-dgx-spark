import unittest

from engram_io import parse_probe, SHAPES


def fixture():
    lines = [f"shard layer {i}: rows 0 .. 100 (100 rows, 47.22 GiB), O_DIRECT" for i in (1, 14)]
    lines.extend(["device depth  1:   15000 reads/s, latency p50 50 us",
                  "aio-poll: not available here (the reader runs threads): skipped"])
    for mode in ("threads", "aio", "io_uring"):
        for size, spin in SHAPES:
            trials = 200 if size <= 32 else 60
            asked = trials * size * 2
            label = " (spinning cores)" if spin else ""
            lines.append(f"{mode}{label} {size:3} rows a layer x 2 layers: p50    0.10 ms p90   0.20 ms max   0.40 ms "
                         f"({trials} trials; {asked - 1} of {asked} rows read cold: NOT all cold)")
    return "\n".join([*lines, "spinning cores: 6"])


class EngramProbeTest(unittest.TestCase):
    def test_checks_batch_and_reports_misses(self):
        result = parse_probe(fixture())
        self.assertEqual(result["spinners"], 6)
        self.assertEqual(result["skipped"], ["aio-poll"])
        self.assertEqual(result["batches"]["io_uring"][3], [0.1, 0.2, 0.4, 30719])
        self.assertNotIn("depth", str(result))

    def test_broken_evidence_cannot_pass(self):
        text = fixture()
        for bad in (text.split("spinning cores: 6")[0], text.replace("0.20 ms", "0.05 ms", 1),
                    text.replace("399 of", "401 of", 1), text.replace(": NOT all cold", "", 1),
                    text.replace("io_uring", "aio"), text.replace("60 trials", "1 trials", 1)):
            with self.assertRaises(ValueError):
                parse_probe(bad)
