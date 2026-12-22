"""Offline tests of the web page's access rules and of saving settings (stdlib only)."""

from __future__ import annotations

import http.client
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from frametint import web
from frametint.config import TuneState

KEY = "abcdefgh23"


class TestAccess(unittest.TestCase):
    def setUp(self):
        self.tune = TuneState()
        fake = types.SimpleNamespace(
            cfg=types.SimpleNamespace(root="/nonexistent"),
            tune=self.tune,
            available=lambda: {},
            stats_dict=lambda: {"ok": 1},
        )
        self.server = web.make_http_server(fake, 0, KEY, "127.0.0.1")
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self, path, method="GET", body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        c.request(method, path, body=body, headers={k.replace("_", "-"): v for k, v in headers.items()})
        r = c.getresponse()
        r.read()
        c.close()
        return r

    def from_another_device(self):
        """Pretend that connections do not come from the headset itself."""
        real = web.ipaddress.ip_address

        def ip_address(a):
            return types.SimpleNamespace(is_loopback=False, is_private=True, is_link_local=False) if a == "127.0.0.1" else real(a)

        return mock.patch.object(web, "ipaddress", types.SimpleNamespace(ip_address=ip_address))

    def test_the_headset_itself_needs_no_key(self):
        self.assertEqual(self.ask("/set?vivid=2.5").status, 200)
        self.assertEqual(self.tune.vivid, 2.5)
        self.assertEqual(self.ask("/set?vivid=2&steady=x").status, 400)
        self.assertEqual(self.tune.vivid, 2.5)

    def test_other_websites_are_refused(self):
        for headers in (
            {"Origin": "http://evil.example"},
            {"Sec_Fetch_Site": "cross-site", "Sec_Fetch_Mode": "no-cors"},
            {"Sec_Fetch_Site": "cross-site", "Sec_Fetch_Mode": "navigate"},
            {"Host": "evil.example:8000"},
        ):
            self.assertEqual(self.ask("/set?vivid=3", **headers).status, 403, headers)
        self.assertEqual(self.ask("/set", "POST", "vivid=3", Origin="http://evil.example").status, 403)
        self.assertNotEqual(self.tune.vivid, 3.0)

    def test_other_devices_need_the_key(self):
        with self.from_another_device():
            for path in ("/", "/stats", "/stream", "/set?vivid=3", "/tune", "/stats?key=wrong"):
                self.assertEqual(self.ask(path, Host="frame:8000").status, 401, path)
            r = self.ask(f"/?key={KEY}", Host="frame:8000")
            self.assertEqual(r.status, 200)
            cookie = r.getheader("Set-Cookie")
            self.assertIn("SameSite=Strict", cookie)
            self.assertEqual(self.ask("/stats", Host="frame:8000", Cookie=cookie.split(";")[0]).status, 200)

    def test_key_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "web-key")
            key = web.load_web_key("", path)
            self.assertEqual(web.load_web_key("", path), key)
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            self.assertEqual(web.load_web_key("off", path), "")
            self.assertEqual(web.load_web_key("my own key", path), "my own key")


class TestSaving(unittest.TestCase):
    def test_the_launcher_can_read_back_any_model_name(self):
        with tempfile.TemporaryDirectory() as d:
            conf = os.path.join(d, "frametint.conf")
            with open(conf, "w") as f:
                f.write("# mine\nFT_VIVID=1\nFT_PORT=9000\n")
            tune = TuneState(vivid=2.0, model="it's my $(model).onnx")
            web.save_tune_to_conf(tune.snapshot(), conf)
            out = subprocess.run(
                ["bash", "-c", '. "$0"; printf "%s|%s|%s" "$FT_MODEL" "$FT_VIVID" "$FT_PORT"', conf], capture_output=True, text=True
            )
            self.assertEqual((out.stdout, out.stderr), ("it's my $(model).onnx|2.00|9000", ""))
            with open(conf) as f:
                self.assertTrue(f.read().startswith("# mine\n"))
            self.assertEqual(os.listdir(d), ["frametint.conf"])


if __name__ == "__main__":
    unittest.main()
