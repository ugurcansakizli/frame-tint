"""Offline tests of the image, timing, process and pipeline code. Need NumPy and OpenCV, but no headset, model or SteamVR."""

from __future__ import annotations

import dataclasses
import math
import os
import socket
import struct
import sys
import tempfile
import textwrap
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest(f"needs NumPy and OpenCV ({exc})")

from frametint import pipeline as pl
from frametint.color_ops import Regions, ToneCurves, _grouped_median, paint_things, stretch_contrast
from frametint.config import Config
from frametint.geometry import FrameClock, PoseBuffer, SmallView, focal_length, make_right_maps
from frametint.ipc import OVERLAY_REC_SIZE, ProcessManager, pack_ftr1, parse_overlay_record, raw_eye_bytes
from frametint.memory import ColorFollower, ColorMemory, NoveltyGate
from frametint.models.base import ColorResult
from frametint.models.remote_colorizer import RemoteColorizer
from frametint.overlay_link import OverlayLink
from frametint.stereo import LeftFrames

W, H, DEG = 320, 240, 115.0
CAMERA = {
    "intrinsics": [{"cameraModel": "kb", "fx": 420.0, "fy": 420.0, "cx": 528.0, "cy": 512.0, "k1": 0.01}],
    "extrinsics": {"plus_x": [1, 0, 0], "plus_z": [0, 0, 1]},
}
AXES = {"plus_x": [-1, 0, 0], "plus_z": [0, 0, 1]}
CALIBRATION = {"cameras": [CAMERA, CAMERA], "cad": {"cameras": [AXES, AXES]}}


def yaw(deg: float):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def picture(w: int, h: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    g = np.full((h, w), 110, np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.rectangle(g, (x, y), (x + int(rng.integers(20, w // 4)), y + int(rng.integers(20, h // 4))), int(rng.integers(20, 230)), -1)
    return cv2.GaussianBlur(g, (0, 0), 1.5)


def flat(a: float, b: float):
    return np.dstack([np.full((H, W), a, np.float32), np.full((H, W), b, np.float32)])


def wait_until(cond, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class TestTiming(unittest.TestCase):
    def test_frame_clock_removes_arrival_jitter(self):
        clock, rng = FrameClock(), np.random.default_rng(0)
        out = []
        for i in range(200):
            ts = 1000.0 + i / 30.0  # another clock than ours
            out.append(clock.arrival(ts, 5.0 + i / 30.0 + 0.010 + rng.exponential(0.002)) - i / 30.0)
        self.assertLess(np.ptp(out[70:]), 0.001)
        self.assertAlmostEqual(np.median(out), 5.0115, delta=0.001)  # still the usual arrival time

    def test_frame_clock_drops_queued_frames_but_follows_a_new_clock(self):
        clock = FrameClock()
        for i in range(20):
            clock.arrival(i / 30, i / 30 + 0.01)
        self.assertIsNone(clock.arrival(1.0, 1.4))
        self.assertAlmostEqual(clock.arrival(1.4, 1.41), 1.41, places=3)
        self.assertAlmostEqual(clock.arrival(900.0, 2.0), 2.0, places=3)  # camera clock jumped ahead
        for _ in range(10):  # and back: accepted once it is clearly not just one late frame
            last = clock.arrival(0.0, 3.0)
        self.assertAlmostEqual(last, 3.0, places=3)

    def test_pose_lookup_waits_for_the_next_sample(self):
        poses = PoseBuffer()
        poses.push(1.00, yaw(0), np.zeros(3))
        threading.Timer(0.02, poses.push, (1.01, yaw(10), np.ones(3))).start()
        t, R, pos = poses.sample_at(1.005, wait=1.0)
        self.assertAlmostEqual(t, 1.005)
        np.testing.assert_allclose(R, yaw(5), atol=1e-6)
        np.testing.assert_allclose(pos, 0.5)


class TestProtocol(unittest.TestCase):
    def test_stamped_pose(self):
        R = (yaw(30) @ np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])).astype(np.float32)
        rec = b"FTP2" + struct.pack("<d9f", 12345.678901, *R[0], *R[1], 1, 2, 3)
        got = parse_overlay_record(rec.ljust(OVERLAY_REC_SIZE, b"\0"))
        self.assertEqual(got.pose_time, 12345.678901)
        np.testing.assert_allclose(np.reshape(got.pose, (3, 4)), np.column_stack([R, [1, 2, 3]]), atol=1e-6)

    def test_raw_picture_header(self):
        msg = pack_ftr1(1920, 720, True, bytes(48), 2, (W, H), (1056, 1024), (121, 91), 6, True, True)
        self.assertEqual((msg[:4], len(msg)), (b"FTR1", 64 + 32))
        self.assertEqual(struct.unpack("<8I", msg[64:]), (2, W, H, 6 | 3 << 16, 1056, 1024, 121, 91))
        self.assertEqual(raw_eye_bytes((W, H), (1056, 1024), (121, 91)) % 4, 0)


class TestGeometryAndTone(unittest.TestCase):
    def test_small_view_and_grid_match_the_full_picture(self):
        raw = picture(1056, 1024)
        full = cv2.remap(raw, *make_right_maps(CALIBRATION, 0, 960, 720, DEG), cv2.INTER_LINEAR)
        small = SmallView(make_right_maps(CALIBRATION, 0, W, H, DEG, halved=True))(raw)
        want = cv2.resize(full, (W, H), interpolation=cv2.INTER_AREA)
        self.assertLess(np.abs(small.astype(int) - want).mean(), 1.0)

        grid = make_right_maps(CALIBRATION, 0, 960, 720, DEG, grid=(121, 91))
        self.assertEqual(grid.shape, (91, 121, 2))
        fine = make_right_maps(CALIBRATION, 0, 960, 720, DEG, grid=(961, 721))
        np.testing.assert_allclose(grid, fine[::8, ::8], atol=1e-2)

    def test_tone_curves_look_like_the_cpu_path(self):
        g = picture(960, 720)
        small = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        curves = ToneCurves().update(small, 1.0, {"lo": None, "hi": None})
        self.assertEqual((curves.shape, curves.dtype), ((64, 256), np.uint8))
        want = stretch_contrast(g, 1.0, {"lo": None, "hi": None})
        # compare at tile centers, where one curve applies alone
        got = np.array([curves[ty * 8 + tx][g[ty * 90 + 45, tx * 120 + 60]] for ty in range(8) for tx in range(8)], int)
        ref = np.array([want[ty * 90 + 45, tx * 120 + 60] for ty in range(8) for tx in range(8)], int)
        self.assertLess(np.abs(got - ref).mean(), 8.0)
        off = ToneCurves().update(small, 0.0, {"lo": None, "hi": None})
        self.assertTrue((off == np.arange(256)).all())

    def test_grouped_median(self):
        rng = np.random.default_rng(0)
        group, val = rng.integers(0, 9, 200), rng.normal(size=(200, 2))
        got = _grouped_median(group, val, 11)
        for k in range(9):
            np.testing.assert_allclose(got[k], np.median(val[group == k], axis=0), rtol=1e-5)
        self.assertFalse(got[9:].any())

    def test_patches_keep_their_mean_color(self):
        out, labels = Regions(W, H).flatten(flat(20, -10), picture(W, H))
        np.testing.assert_allclose(out[labels > 0], [[20, -10]] * int((labels > 0).sum()), atol=0.1)


    def test_outline_mix(self):
        ab = np.dstack([np.tile(np.linspace(0, 40, W, dtype=np.float32), (H, 1)), np.full((H, W), 5, np.float32)])
        patches = np.arange(H * W).reshape(H, W) // W // 12 * 40 + np.tile(np.arange(W) // 8, (H, 1)) + 1
        thing = np.ones((H, W), np.int64)
        flat_, half, none = (paint_things(ab, patches, 801, thing, mix=m)[H // 2, :, 0] for m in (1.0, 0.5, 0.0))
        self.assertLess(np.ptp(flat_), 0.01)
        self.assertAlmostEqual(np.ptp(half), np.ptp(none) / 2, delta=0.1)
        np.testing.assert_allclose(none, ab[H // 2, :, 0], atol=1.0)


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.memory = ColorMemory(W, H, focal_length(W, DEG))
        self.gray = np.full((H, W), 120, np.uint8)

    def center(self, R):
        ab, _, c = self.memory.read(R)
        return ab[60, 80], c[60, 80]

    def test_remembers_by_direction(self):
        self.memory.write(flat(20, 5), self.gray, yaw(0))
        self.memory.write(flat(-15, 0), self.gray, yaw(180))
        for deg, want in ((0, (20, 5)), (180, (-15, 0)), (-180, (-15, 0))):
            ab, c = self.center(yaw(deg))
            np.testing.assert_allclose(ab, want, atol=0.2)
            self.assertGreater(c, 0.5)
        self.assertEqual(self.center(yaw(90))[1], 0.0)

    def test_settings_change_replaces_instead_of_averaging(self):
        for _ in range(20):
            self.memory.write(flat(20, 5), self.gray, yaw(0))
        self.memory.forget()
        np.testing.assert_allclose(self.center(yaw(0))[0], (20, 5), atol=0.2)  # still shown until something better comes
        self.memory.write(flat(-10, 0), self.gray, yaw(0))
        np.testing.assert_allclose(self.center(yaw(0))[0], (-10, 0), atol=0.2)

    def test_typical_color_judges_the_room_not_the_view(self):
        self.assertIsNone(self.memory.typical_color())
        for deg in (0, 60, 120, 180, 240):
            self.memory.write(flat(6, 8), self.gray, yaw(deg))
        self.memory.write(flat(60, 40), self.gray, yaw(300))
        np.testing.assert_allclose(self.memory.typical_color(), (6, 8), atol=0.5)

    def test_follower_knows_what_it_has_not_seen(self):
        f = ColorFollower(W, H, focal_length(W, DEG))
        f.update(flat(10, 10), picture(W, H), yaw(0))
        self.assertTrue(f.render(picture(W, H), yaw(0))[2].all())
        share = f.render(picture(W, H), yaw(20))[2].mean()
        self.assertTrue(0.6 < share < 0.95, share)


class TestEdgeSam(unittest.TestCase):
    """The question-asking logic, with a stand-in model that knows a scene of rectangles."""

    THINGS = [(4, 4, 40, 30), (60, 10, 90, 60), (20, 44, 30, 52), (41, 40, 45, 44)]  # x0, y0, x1, y1 at 96 x 72

    def test_finds_each_thing_once(self):
        from frametint.models.edgesam import EdgeSamSegmenter

        asked = []

        class Decoder:
            def run(_, __, feed):
                asked.append(len(feed["points"]))
                logits = np.full((len(feed["points"]), 4, 72, 96), -5.0, np.float32)
                for n, (px, py) in enumerate(feed["points"] * (96, 72)):
                    for x0, y0, x1, y1 in self.THINGS:
                        if x0 <= px < x1 and y0 <= py < y1:
                            logits[n, 2, y0:y1, x0:x1] = 5.0
                return logits, np.tile(np.float32([0.1, 0.1, 0.9, 0.1]), (len(logits), 1))

        class Encoder:
            def run(_, __, feed):
                self.assertEqual(feed["gray"].shape, (1, 1, 288, 384))
                return [np.zeros((1, 256, 18, 24), np.float32)]

        seg = EdgeSamSegmenter.__new__(EdgeSamSegmenter)
        seg._enc, seg._dec, seg._w, seg._h = Encoder(), Decoder(), 384, 288
        x, y = np.meshgrid((np.arange(4) + 0.5) / 4, (np.arange(3) + 0.5) / 3)
        seg._grid = np.stack([x, y], -1).reshape(-1, 2).astype(np.float32)
        labels, n = seg.label_map(picture(W, H), W, H)
        self.assertEqual(n, 3)  # the big ones once each although several points hit them, and a small one between the points
        self.assertEqual(len(set(np.unique(labels)) - {0}), 3)
        self.assertNotEqual(labels[60, 60], labels[100, 250])
        self.assertLessEqual(sum(asked), 12 + EdgeSamSegmenter.EXTRA)


class TestNoveltyGate(unittest.TestCase):
    def test_rests_and_wakes(self):
        gate = NoveltyGate(True, every=2.0, settle=3)
        t = 0.0
        for _ in range(3):
            self.assertTrue(gate.ready(t))
            gate.note(0.0)
            gate.answered(t)
            t += 0.2
        self.assertFalse(gate.ready(t))
        self.assertTrue(gate.resting)
        self.assertTrue(gate.ready(t + 2.0))  # an occasional look anyway
        gate.note(0.05)  # a hand moves in
        self.assertTrue(gate.ready(t))
        self.assertTrue(NoveltyGate(False, 2.0).ready(t))


class TestLeftFrames(unittest.TestCase):
    def test_pairing(self):
        frames = LeftFrames()
        self.assertIsNone(frames.partner(1.0))
        for i in range(4):
            frames.push(1.0 + i / 30, i)
        self.assertEqual(frames.partner(1.0 + 2 / 30 + 0.001), 2)

    def test_a_stopped_left_camera_is_neither_waited_for_nor_shown(self):
        frames = LeftFrames()
        frames.push(1.0, "old")
        t0 = time.perf_counter()
        self.assertIsNone(frames.partner(2.0))
        self.assertLess(time.perf_counter() - t0, 0.005)
        self.assertIsNone(frames.partner(1.06))


class TestRemoteColorizer(unittest.TestCase):
    def test_a_pc_that_hangs_costs_nothing(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(5)
            remote = RemoteColorizer(f"127.0.0.1:{s.getsockname()[1]}")
            t0 = time.perf_counter()
            for _ in range(20):
                self.assertIsNone(remote.colorize(picture(W, H)))
            self.assertLess(time.perf_counter() - t0, 0.2)

    def test_uses_whichever_address_answers(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer

        seen = []

        class PC(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen.append((cv2.imdecode(np.frombuffer(body, np.uint8), 0).std() > 5, self.headers["X-Contrast"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(struct.pack("<4sHf", b"FTC1", 4, 1.0) + bytes(32))

        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))  # nobody listens there
            server = HTTPServer(("127.0.0.1", 0), PC)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                remote = RemoteColorizer(f"127.0.0.1:{unused.getsockname()[1]}, 127.0.0.1:{server.server_port}")
                got = []
                self.assertTrue(wait_until(lambda: got.append(remote.colorize(picture(W, H), apply_contrast=False)) or got[-1]))
                self.assertEqual((remote.port, got[-1].source, got[-1].ab.shape), (server.server_port, "remote", (2, 4, 4)))
                self.assertEqual(seen, [(False, "0"), (True, "0")])  # blank until it is known to answer
            finally:
                server.shutdown()
                server.server_close()


FAKE_PANEL = """
import os, sys, struct, time
def say(tag, rest=b""): os.write(1, (tag + rest).ljust(52, b"\\0"))
runs = open(sys.argv[1], "a"); runs.write("x"); runs.close()
n = os.path.getsize(sys.argv[1])
say(b"FTC1", struct.pack("<I", 3))
if n == 1: time.sleep(0.2); os._exit(1)          # first start: crash
got = 0
while True:
    if len(os.read(0, 68)) < 68: os._exit(0)
    say(b"FTA1"); got += 1
    if got == 3: os._exit(3)                     # SteamVR closes
"""


class TestOverlayLink(unittest.TestCase):
    def test_restarts_after_a_crash_and_stops_when_asked(self):
        with tempfile.TemporaryDirectory() as d:
            script, runs, stopped = os.path.join(d, "panel.py"), os.path.join(d, "runs"), []
            with open(script, "w") as f:
                f.write(textwrap.dedent(FAKE_PANEL))
            procs = ProcessManager()
            link = OverlayLink([sys.executable, script, runs], dict(os.environ), d, procs, lambda rec: None, stopped.append)
            link.start()
            try:
                self.assertTrue(wait_until(lambda: os.path.exists(runs) and os.path.getsize(runs) == 2 and link.gpu_raw))
                for want in range(1, 4):
                    slot = link.free_slot()
                    self.assertGreaterEqual(slot, 0)
                    link.post(bytes(68), slot)
                    self.assertTrue(wait_until(lambda: link._acks >= want or stopped))
                self.assertTrue(wait_until(lambda: stopped))
                self.assertIn("SteamVR", stopped[0])
                self.assertFalse(link.connected)
            finally:
                procs.terminate_all()

    def test_never_hands_out_a_slot_that_is_being_read(self):
        link = OverlayLink([], {}, ".", ProcessManager(), lambda rec: None, lambda why: None)
        link._pending, link._in_use, link._acks = 0, {1: 5}, 4
        self.assertEqual(link.free_slot(), 2)
        link._in_use[2] = 6
        self.assertEqual(link.free_slot(), -1)
        link._acks = 5
        self.assertEqual(link.free_slot(), 1)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for name, value in (("load_calibration", lambda *_: CALIBRATION), ("CONF_DIR", self.dir.name)):
            old = getattr(pl, name)
            setattr(pl, name, value)
            self.addCleanup(setattr, pl, name, old)
        cfg = Config.from_env(env={"FT_HOME": self.dir.name, "FT_OVERLAY": "0", "FT_STEADY": "1", "FT_VIVID": "1"}, argv=[])
        self.p = pl.FrameTintPipeline(cfg)
        self.raw = picture(1056, 1024)
        for i in range(10):
            self.p.poses.push(1.0 + i / 100, yaw(0), np.zeros(3))

    def answer(self, a: float, b: float) -> None:
        class Model:
            def colorize(self, gray, *, apply_contrast=True):
                return ColorResult(np.stack([np.full((256, 256), a, np.float32), np.full((256, 256), b, np.float32)]), None, 1.0)

        self.p._last_full = None
        self.p._answer(self.frame(1), Model(), self.p.tune.snapshot())

    def frame(self, seq: int):
        return pl.Frame(seq, self.raw, 0.0, 1.05, time.monotonic())

    def shown(self):
        ab = self.p._colors(self.p.small_view(self.raw), yaw(0), self.p.tune.snapshot())
        return np.median(ab.reshape(-1, 2), axis=0)

    def test_white_balance_changes_show_at_once(self):
        self.p.tune.balance = 0.0
        for _ in range(5):
            self.answer(12, 16)
        np.testing.assert_allclose(self.shown(), (12, 16), atol=0.5)
        self.p.tune.balance = 1.0
        np.testing.assert_allclose(self.shown(), (0, 0), atol=0.5)

    def test_gray_before_the_first_answer(self):
        np.testing.assert_allclose(self.shown(), (0, 0))

    def test_a_color_error_leaves_a_gray_picture_and_a_message(self):
        self.answer(12, 16)
        good = self.p.steady_filter.apply
        self.p.tune.steady = 0.5
        self.p.steady_filter.apply = lambda *a, **k: 1 / 0
        self.p._compose(self.frame(2))
        self.assertFalse(self.p._stereo_src[0].any())
        self.assertIn("ZeroDivisionError", self.p.stats_dict()["problem"])
        self.p.steady_filter.apply = good
        self.p._compose(self.frame(3))
        self.assertEqual(self.p.stats_dict()["problem"], "")

    def test_a_colorless_answer_is_asked_again_the_other_way(self):
        asked = []

        class Model:
            def colorize(self, gray, *, apply_contrast=True):
                asked.append(apply_contrast)
                return ColorResult(np.full((2, 256, 256), 0.1 if len(asked) == 1 else 9.0, np.float32), None, 1.0)

        self.p.tune.balance = 0.0
        self.p._last_full = None
        self.p._answer(self.frame(1), Model(), self.p.tune.snapshot())
        self.assertEqual(asked, [False, True])
        np.testing.assert_allclose(self.shown(), (9, 9), atol=0.5)
        self.p._answer(self.frame(2), Model(), self.p.tune.snapshot())
        self.assertEqual(len(asked), 3)

    def test_raw_layout_in_shared_memory(self):
        cfg = dataclasses.replace(self.p.cfg, pin_to_room=False)
        self.p.cfg = cfg
        self.p.shm = np.zeros((3, 720, 960, 4), np.uint8)
        sent = []
        self.p.link.post = lambda msg, slot: sent.append((msg, slot))
        curves = np.arange(64 * 256, dtype=np.uint32).astype(np.uint8).reshape(64, 256)
        ab = flat(1, -2)
        self.p._post(1, True, True, None, self.raw, None, curves, None, ab, None, None, (1056, 1024), (121, 91))
        mem = self.p.shm[1].reshape(-1)
        at = 121 * 91 * 8
        np.testing.assert_array_equal(mem[:at].view(np.float32).reshape(91, 121, 2), self.p._grids[0])
        np.testing.assert_array_equal(mem[at : at + 64 * 256].reshape(64, 256), curves)
        at += 64 * 256
        np.testing.assert_array_equal(mem[at : at + self.raw.size].reshape(self.raw.shape), self.raw)
        at += self.raw.size
        self.assertEqual(tuple(mem[at : at + 2]), (129, 126))
        self.assertEqual(sent[0][0][:4], b"FTR1")


if __name__ == "__main__":
    unittest.main()
