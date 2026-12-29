from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from expert_io import main, summarize


PREFILL = ("[ds41_tp2_prefill_nvme] sweeps(all_hot=9 sparse=2 bulk=1) chunks=4 "
           "cold_exp=10 cold_mib=86.3 nvme_wait_ms=15.00 eff_gbps=6.03")


def layout(rank=0):
    return [
        f"[ds41_tp2] rank={rank} experts file and resident slots: compact, 9048064 B (raw 9437184 B)",
        f"[ds41_tp2] rank={rank} Mode-A(cudaMalloc) NVMe offload ready: avg_cap=240 "
        "(total_slots=9600 routed, min=219 max=305, slabs=40, o_direct=1) staging=16+2",
    ]


def readings(rank=0):
    proxy = f"[ds41_tp2_nvme_proxy] rank={rank} pin_cpu=-1"
    return [
        f"{proxy} reqs=4000 cold_mib=600.0 nvme_wait_ms=250.00 eff_gbps=2.52 ahead_mib=40.0 ahead_hit_mib=4.7",
        f"{proxy} reqs=8000 cold_mib=856.0 nvme_wait_ms=378.00 eff_gbps=2.37 ahead_mib=45.0 ahead_hit_mib=18.0",
    ]


class TestExpertIO(unittest.TestCase):
    def test_logged_interval_excludes_prefill_and_does_not_count_hits_as_reads(self):
        first, last = readings()
        stats = summarize([*layout(), first, PREFILL, last, last], 0)
        self.assertEqual(stats["prefill"], {
            "all_hot": 9, "sparse": 2, "bulk": 1, "chunks": 4,
            "cold_exp": 10, "cold_bytes": 90480640, "nvme_wait_ms": 15.0,
        })
        self.assertEqual(stats["proxy_samples"], 3)
        self.assertEqual(stats["resident"], {
            "profile": "routed", "min_per_layer": 219, "max_per_layer": 305,
            "slots": 9600, "bytes": 9048064 * 9600, "o_direct": True,
        })
        self.assertEqual(stats["decode"], {
            "from_reqs": 4000, "to_reqs": 8000, "cold_mib": 256.0, "nvme_wait_ms": 128.0,
            "ahead_mib": 5.0, "ahead_hit_mib": 13.3, "demand_gb_s": 2.097,
        })

    def test_prefill_needs_its_own_report_but_no_decode_samples(self):
        self.assertIsNone(summarize(layout() + readings(), 0)["prefill"])
        stats = summarize([*layout(1), "shutdown " + PREFILL + "\n"], 1)
        self.assertEqual(stats["prefill"]["cold_bytes"], 90480640)
        self.assertIsNone(stats["decode"])

    def test_refuses_ambiguous_or_failed_prefill(self):
        cases = [
            [PREFILL, *layout()], [*layout(), PREFILL, PREFILL],
            [*layout(), readings(1)[0] + " " + PREFILL],
            [*layout(), PREFILL.replace("86.3", "86.2")],
            [*layout(), PREFILL.replace("chunks=4", "chunks=11")],
            [*layout(), PREFILL.replace("chunks=4", "chunks=0")],
            [*layout(), PREFILL.replace("15.00", "NaN")],
            [*layout(), "[ds41_tp2_prefill_nvme] FATAL: private input"],
            [*layout(), PREFILL.rsplit(" ", 1)[0]],
        ]
        for lines in cases:
            with self.subTest(lines=lines), self.assertRaises(ValueError) as error:
                summarize(lines, 0)
            self.assertNotIn("private input", str(error.exception))

    def test_weights_and_slot_pool_have_independent_sorting_results(self):
        prefix = "start [ds41_memory] rank=1 "
        sorted_row = prefix + "weights: 128 MiB, 80 MiB of it sorted by the kind of the memory page, layers below 8"
        logs = [
            sorted_row, sorted_row.replace("128 MiB, 80", "40 MiB, 40"),
            prefix + "weights: memory pages are not sorted by kind: private reason",
            prefix + "expert slots: 500 MiB of pages are of one kind",
            prefix + "expert slots: 0 MiB of pages not sorted by kind: private reason",
            prefix + "expert slots: 640 MiB of pages sorted by kind\n",
            prefix + "expert slots: 3 of 40 slabs came right after enough pages",
            prefix + "weights: the speed of the memory could not be measured",
        ]
        result = summarize(logs + layout(1) + readings(1), 1)
        self.assertEqual(result["page_sorting"], {
            "weight_mib": 168, "sorted_weight_mib": 120, "weight_fallbacks": 1,
            "slot_pools": {"one_kind": 1, "unsorted": 1, "sorted": 1},
        })
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(result["decode"], summarize(layout(1) + readings(1), 1)["decode"])

    def test_missing_and_inconsistent_page_reports(self):
        self.assertEqual(summarize(layout(), 0)["page_sorting"], {})
        prefix = "[ds41_memory] rank=0 "
        for line in [
            "[ds41_memory] rank=1 expert slots: 40 MiB of pages sorted by kind",
            prefix + "weights: 40 MiB, 42 MiB of it sorted by the kind of the memory page,",
            prefix + "weights: 56 MiB, -1 MiB of it sorted by the kind of the memory page,",
            prefix + "expert slots: 128 MiB of pages private error",
            prefix + "weights: memory pages are not sorted by kind: x [ds41_memory] rank=1 weights: y",
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError) as error:
                summarize(layout() + [line], 0)
            self.assertNotIn("private", str(error.exception))

    def test_missing_interval_and_zero_wait(self):
        first, last = readings()
        for records in ([], [first], [first, first]):
            self.assertIsNone(summarize(layout() + records, 0)["decode"])
        stats = summarize([*layout(), first, last.replace("378.00", "250.00")], 0)
        self.assertIsNone(stats["decode"]["demand_gb_s"])

    def test_restarts_reversals_and_mixed_ranks(self):
        first, last = readings()
        cases = [
            layout(1), layout() + readings(1), layout() * 2, readings() + layout(),
            [*layout(), first, last, first, last],
            [*layout(), first, last.replace("45.0", "39.0")],
            [*layout(), first, last.replace("856.0", "NaN")],
            [*layout(), first, last.replace("cold_mib=", "missing=")],
            [*layout(), first, last + " reqs=8000"],
            [layout()[0], layout()[1].replace("9600", "9500")],
            [layout()[0], layout()[1].replace("max=305", "max=210")],
        ]
        for lines in cases:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                summarize(lines, 0)

    def test_cli_returns_counts_only_after_both_logs_pass(self):
        with TemporaryDirectory() as temp:
            logs = [Path(temp) / str(rank) for rank in (0, 1)]
            for rank, path in enumerate(logs):
                path.write_text("\n".join(layout(rank) + ["private input"] + readings(rank)))
            with patch.object(sys, "argv", ["expert_io.py", *map(str, logs)]):
                with redirect_stdout(StringIO()) as out:
                    main()
                self.assertEqual([row["rank"] for row in json.loads(out.getvalue())], [0, 1])
                self.assertNotIn("private input", out.getvalue())
                logs[1].write_text(logs[1].read_text() + " private input")
                with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
                    with self.assertRaises(SystemExit) as raised:
                        main()
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(out.getvalue(), "")
                self.assertNotIn("private input", err.getvalue())
