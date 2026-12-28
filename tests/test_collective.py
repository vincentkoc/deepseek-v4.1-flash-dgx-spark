import ctypes as c
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import collective
import pair_control


class CollectiveTest(unittest.TestCase):
    def test_rank_handoff(self):
        self.assertEqual(c.sizeof(collective.UniqueId), 128)
        sender, receiver = (object.__new__(collective.Pair) for _ in range(2))
        sender.comm, receiver.comm = c.c_void_p(), c.c_void_p()
        sender.rank, receiver.rank = 0, 1
        cookie = os.urandom(128)
        sender.get_id = lambda dst: c.memmove(dst, cookie, len(cookie))
        seen = []

        def connect(_, size, value, rank):
            self.assertTrue(bytes(value) == cookie)
            seen.append((size, rank))

        sender.connect = receiver.connect = connect
        pipe = io.BytesIO()
        sender.join(None, pipe)
        pipe.seek(0)
        self.assertEqual(pipe.read(1), b"I")
        receiver.join(pipe, None)
        self.assertEqual(seen, [(2, 0), (2, 1)])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            receiver.join(io.BytesIO(b"short"), None)

    def test_in_place_broadcast_copy_direction(self):
        for rank in (0, 1):
            pair = object.__new__(collective.Pair)
            pair.rank, pair.buffer, pair.comm, pair.host_ptr = rank, 5, 6, 7
            calls = []
            pair.copy = lambda *args: calls.append(args)
            pair.broadcast = lambda *args: calls.append(args)
            pair.sync = lambda: calls.append("sync")
            pair.send(19)
            collective_call = [(5, 5, 19, 1, 0, 6, None), "sync"]
            expected = [(5, 7, 19, 1)] + collective_call if not rank else collective_call + [(7, 5, 19, 2)]
            self.assertEqual(calls, expected)
            for invalid in (0, -1, collective.BLOCK + 1):
                with self.assertRaisesRegex(ValueError, "block size"):
                    pair.send(invalid)

    def test_real_data_check(self):
        pair = object.__new__(collective.Pair)
        pair.rank, pair.buffer, pair.comm, pair.host_ptr = 1, 5, 6, 7
        pair.host = bytearray(1024)
        pair.copy = lambda *args: None
        pair.reduce = lambda *args: None
        pair.sync = lambda: None
        with patch.object(collective, "BLOCK", 1024), self.assertRaisesRegex(ValueError, "all-reduce"):
            pair.benchmark(None)

    def test_backend_receipt(self):
        with tempfile.TemporaryFile() as log:
            log.write(b"NET/IB : Using [0]hca0:1/RoCE\nUsing network IB\n")
            log.flush()
            self.assertEqual(collective.transport_proof(log, "hca0"),
                             {"network": True, "adapter": True, "fallback": False})
            self.assertFalse(collective.transport_proof(log, "hca1")["adapter"])
            log.write(b"Using network Socket\n")
            log.flush()
            self.assertTrue(collective.transport_proof(log, "hca0")["fallback"])

    def test_target_and_receipt_boundaries(self):
        raw = {"transport": "IB", "rank": 1, "bytes": 1 << 30, "counter_words": 123,
               "nanoseconds": 42, "listeners": 1}

        def check(**changes):
            buf = io.BytesIO(b"R" + json.dumps({**raw, **changes}).encode() + b"\n")
            return pair_control.receive(buf, 1)

        self.assertEqual(check(), raw)
        batch = {"files": 1, "copied": 10, "copy_ns": 8, "batch": "a" * 64}
        self.assertEqual(check(**batch), {**raw, **batch})
        for bad in ({"other": "extra"}, {"rank": True}, {"bytes": float(1 << 30)},
                    dict(batch, copied=0), dict(batch, batch="bad"), dict(batch, files=49),
                    {"transport": "Socket"}, {"rank": 0}, {"bytes": 1}, {"counter_words": 0},
                    {"nanoseconds": True}, {"listeners": -1}):
            with self.assertRaises(RuntimeError):
                check(**bad)

    def test_protocol_error_drops_unrecognized_fields(self):
        buf = io.BytesIO(b'E{"rank":0,"stage":"cuda","other":"unrelated"}\n')
        with self.assertRaises(RuntimeError) as error:
            pair_control.receive(buf, 0)
        self.assertNotIn("unrelated", str(error.exception))
