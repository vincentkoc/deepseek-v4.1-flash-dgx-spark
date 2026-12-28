import contextlib
import hashlib
import io
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request

import stage


class Response(io.BytesIO):
    def __init__(self, payload, status, header):
        super().__init__(payload)
        self.status = status
        self.headers = header

    def open(self, request, timeout):
        self.request = request
        return self


class TestStage(unittest.TestCase):
    data = b"pinned weight"
    spec = {"name": "sample.bin", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    def setUp(self):
        self.stop = threading.Event()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "model"
        self.folder.mkdir(mode=0o700)
        self.path = self.folder / self.spec["name"]
        self.partial = self.path.with_suffix(".bin.partial")
        self.old = os.umask(0o077)
        self.addCleanup(os.umask, self.old)
        ctx = contextlib.redirect_stdout(io.StringIO())
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def fetch(self, verify=False):
        return stage.stage(self.root, "model", {"repo": "public/test", "revision": "abc"},
                           self.spec, verify, self.stop)

    def test_pins(self):
        raw = Path(stage.__file__).with_name("weights.lock.json").read_bytes()
        doc = stage.manifest(raw)
        with self.assertRaises(ValueError):
            stage.manifest(raw + b" ")
        self.assertEqual(set(doc), {"version", "model", "engram"})
        self.assertEqual(doc["version"], 1)
        for group, size, count in (("model", 212950338176, 48), ("engram", 203080552265, 5)):
            self.assertRegex(doc[group]["revision"], r"^[0-9a-f]{40}$")
            files = doc[group]["files"]
            self.assertEqual(len(files), count)
            self.assertEqual(len({f["name"] for f in files}), count)
            self.assertEqual(sum(f["bytes"] for f in files), size)
            for f in files:
                self.assertRegex(f["name"], r"^(LICENSE|[a-z0-9_.-]+\.(json|safetensors|jinja))$")
                self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual([f["name"] for f in doc["engram"]["files"]
                          if f["name"].endswith(".safetensors")],
                         [f"model-{i:05d}-of-00048.safetensors" for i in (47, 48)])

    def test_resume_and_recheck(self):
        self.partial.write_bytes(self.data[:4])
        response = Response(self.data[4:], 206, {"Content-Range": "bytes 4-12/13"})
        with patch.object(stage, "build_opener", return_value=response):
            self.assertEqual(self.fetch(), 13)
        self.assertEqual(response.request.get_header("Range"), "bytes=4-12")
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertFalse(self.partial.exists())
        with patch.object(stage, "build_opener", side_effect=AssertionError):
            self.assertEqual(self.fetch(True), 13)
            self.path.write_bytes(b"x" * 13)
            for verify in (True, False):
                with self.assertRaisesRegex(ValueError, "digest"):
                    self.fetch(verify)
        self.assertEqual(self.path.read_bytes(), b"x" * 13)

    def test_tls_uses_original_name_and_only_ipv4(self):
        host = "cdn.hf.co"
        conn = stage.PublicHTTPS(host, timeout=90)
        self.assertEqual(conn.host, host)
        self.assertTrue(conn._context.check_hostname)
        self.assertEqual(conn._context.verify_mode, stage.ssl.CERT_REQUIRED)
        peer = ("192.0.2.9", 443)
        with patch.object(stage.socket, "getaddrinfo", return_value=[(2, 1, 6, "", peer)]) as resolve, \
                patch.object(stage.socket, "create_connection", return_value="connected") as connect:
            self.assertEqual(conn._create_connection((host, 443), 90, None), "connected")
            resolve.assert_called_once_with(host, 443, stage.socket.AF_INET, stage.socket.SOCK_STREAM)
            connect.assert_called_once_with(peer, 12, None)
        with patch.object(stage.socket, "getaddrinfo", return_value=[]):
            with self.assertRaises(ConnectionError):
                conn._create_connection((host, 443), 90, None)

    def test_invalid_range(self):
        for status, header in [(200, {}), (206, {"Content-Range": "bytes 0-12/13"}),
                               (206, {"Content-Range": "bytes 4-12/13", "Content-Length": "5"})]:
            with self.subTest(status=status, header=header):
                self.partial.write_bytes(self.data[:4])
                with patch.object(stage, "build_opener", return_value=Response(self.data, status, header)):
                    with self.assertRaises(ValueError):
                        self.fetch()
                self.assertEqual(self.partial.read_bytes(), self.data[:4])
                self.assertFalse(self.path.exists())

    def test_damaged_download_never_promoted(self):
        with patch.object(stage, "build_opener", return_value=Response(b"x" * 13, 200, {})):
            with self.assertRaisesRegex(ValueError, "digest"):
                self.fetch()
        self.assertFalse(self.path.exists())
        self.assertTrue(self.partial.exists())

    def test_cancellation_and_links(self):
        self.stop.set()
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(self.partial.exists())
        self.stop.clear()
        other = self.root / "other"
        other.write_bytes(self.data)
        for name in (self.path, self.partial):
            name.symlink_to(other)
            with self.assertRaisesRegex(ValueError, "unsafe"):
                self.fetch()
            name.unlink()
            os.link(other, name)
            with self.assertRaisesRegex(ValueError, "unsafe"):
                self.fetch()
            name.unlink()
        self.assertEqual(other.read_bytes(), self.data)

    def test_redirects(self):
        redirect = stage.PublicRedirect()
        req = Request("https://huggingface.co/a", headers={"Range": "bytes=0-10"})
        target = "https://cdn.hf.co/train"
        self.assertEqual(redirect.redirect_request(req, None, 302, "", {}, target)
                         .get_header("Range"), "bytes=0-10")
        for dest in ("http://cdn.hf.co", "https://hf.co.other", "https://@hf.co",
                     "https://otherhf.co", "https://hf.co:8443", "file:///model"):
            with self.assertRaises(ValueError):
                redirect.redirect_request(req, None, 302, "", {}, dest)

    def test_unknown_input_and_offline_are_read_only(self):
        with self.assertRaises(ValueError):
            stage.run(self.root / "absent", b"{}", stage.GROUPS, False, 1)
        self.assertFalse((self.root / "absent").exists())
        raw = Path(stage.__file__).with_name("weights.lock.json").read_bytes()
        with patch.object(stage, "build_opener", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                stage.run(self.root, raw, ["model"], True, 1)
        self.assertEqual(list(self.folder.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
