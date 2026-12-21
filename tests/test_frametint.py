"""Offline unit tests for Frame Tint v2 (runs with stdlib only; no headset required)."""

from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from frametint.config import Config, TuneState
from frametint.geometry import PoseBuffer, focal_length, slerp_rotation
from frametint.ipc import (
    CAP_GPU_COMPOSE,
    FTG1_STRUCT,
    pack_ftl1,
    pack_fts1,
    pack_ftv2,
    parse_overlay_record,
    unpack_ftg1_header,
)
from frametint.models.onnx_colorizer import detect_model_kind


def _rot_y(deg: float) -> list[list[float]]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


class TestConfig(unittest.TestCase):
    def test_defaults_and_overrides(self):
        cfg = Config.from_env(env={"FT_HOME": "/tmp/ft"}, argv=[])
        self.assertTrue(cfg.stereo)
        self.assertEqual(cfg.out_width, 960)
        self.assertEqual(cfg.out_height, 720)
        self.assertAlmostEqual(cfg.pose_lag, 0.01)
        self.assertTrue(cfg.gpu_compose)
        self.assertTrue(cfg.model_vulkan)
        self.assertFalse(cfg.things_vulkan)
        self.assertEqual(cfg.model_type, "auto")

        cfg2 = Config.from_env(
            env={"FT_HOME": "/tmp/ft", "FT_STEREO": "0", "FT_RES": "645", "FT_MODEL_TYPE": "siggraph17"},
            argv=["custom.onnx", "--stdin"],
        )
        self.assertFalse(cfg2.stereo)
        self.assertEqual(cfg2.out_width, 640)  # rounded down to multiple of 8
        self.assertEqual(cfg2.out_height, 480)
        self.assertEqual(cfg2.model, "custom.onnx")
        self.assertEqual(cfg2.model_type, "siggraph17")
        self.assertTrue(cfg2.stdin_mode)

    def test_tune_state_clamping_and_model_safety(self):
        with tempfile.TemporaryDirectory() as d:
            valid = os.path.join(d, "good.onnx")
            open(valid, "wb").close()
            ts = TuneState()
            snap = ts.apply_query(
                {
                    "vivid": ["99"],
                    "balance": ["-1"],
                    "steady": ["0.001"],
                    "sharp": ["1"],
                    "model": ["../evil.onnx"],
                },
                models_dir=d,
            )
            self.assertEqual(snap["vivid"], 4.0)
            self.assertEqual(snap["balance"], 0.0)
            self.assertEqual(snap["steady"], 0.05)
            self.assertTrue(snap["sharp"])
            self.assertNotEqual(snap["model"], "../evil.onnx")

            snap2 = ts.apply_query({"model": ["good.onnx"]}, models_dir=d)
            self.assertEqual(snap2["model"], "good.onnx")


class TestGeometry(unittest.TestCase):
    def test_focal_length(self):
        # 90 deg FOV -> focal length = width / 2
        self.assertAlmostEqual(focal_length(640, 90.0), 320.0, places=5)

    def test_slerp_midpoint_and_orthogonality(self):
        R0 = _rot_y(0.0)
        R1 = _rot_y(90.0)
        Rmid = slerp_rotation(R0, R1, 0.5)
        expected = _rot_y(45.0)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(Rmid[i][j], expected[i][j], places=5)

        # Check R^T * R == I
        for i in range(3):
            for j in range(3):
                dot = sum(Rmid[k][i] * Rmid[k][j] for k in range(3))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=5)

    def test_pose_buffer_interpolation(self):
        pb = PoseBuffer(maxlen=16, max_age=0.25)
        pb.push(1.00, _rot_y(0.0), [0.0, 0.0, 0.0])
        pb.push(1.02, _rot_y(40.0), [1.0, 2.0, 3.0])

        res = pb.sample_at(1.01)
        self.assertIsNotNone(res)
        t_eff, R, pos = res
        self.assertAlmostEqual(t_eff, 1.01, places=5)
        expected_R = _rot_y(20.0)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(R[i][j], expected_R[i][j], places=4)
        self.assertAlmostEqual(pos[0], 0.5, places=5)
        self.assertAlmostEqual(pos[1], 1.0, places=5)
        self.assertAlmostEqual(pos[2], 1.5, places=5)

        # Stale lookup returns None
        self.assertIsNone(pb.sample_at(2.0))


class TestIPCAndModels(unittest.TestCase):
    def test_ftg1_header(self):
        raw = FTG1_STRUCT.pack(b"FTG1", 1056, 1024, 42, 123.456)
        self.assertEqual(unpack_ftg1_header(raw), (1056, 1024, 42, 123.456))
        self.assertIsNone(unpack_ftg1_header(b"BAD!" + b"\x00" * 20))

    def test_overlay_outgoing_packets(self):
        pose12 = struct.pack("<12f", *range(12))
        p_v2 = pack_ftv2(4, 2, True, pose12, b"\x00" * 32)
        self.assertEqual(p_v2[:4], b"FTV2")
        self.assertEqual(len(p_v2), 16 + 48 + 32)

        p_s1 = pack_fts1(960, 720, True, pose12, 2)
        self.assertEqual(p_s1[:4], b"FTS1")
        self.assertEqual(len(p_s1), 16 + 48 + 4)

        p_l1 = pack_ftl1(1920, 720, True, pose12, 1, 320, 240, 14, True)
        self.assertEqual(p_l1[:4], b"FTL1")
        self.assertEqual(len(p_l1), 16 + 48 + 24)
        slot, ab_w, ab_h, shift_flags, _v, _p = struct.unpack("<IIIIff", p_l1[64:])
        self.assertEqual((slot, ab_w, ab_h), (1, 320, 240))
        self.assertEqual(shift_flags & 0xFFFF, 14)
        self.assertEqual((shift_flags >> 16) & 1, 1)

    def test_overlay_incoming_records(self):
        cap_rec = b"FTC1" + struct.pack("<I", CAP_GPU_COMPOSE) + b"\x00" * 44
        r = parse_overlay_record(cap_rec)
        self.assertEqual(r.kind, "caps")
        self.assertEqual(r.caps, CAP_GPU_COMPOSE)

        diag_rec = b"FTD1" + struct.pack("<5f", 48.2, 36.1, 1.25, 2.0, 29.8) + b"\x00" * 28
        d = parse_overlay_record(diag_rec)
        self.assertEqual(d.kind, "diag")
        self.assertEqual(d.diag["bad_poses"], 2)
        self.assertAlmostEqual(d.diag["fps"], 29.8, places=1)

        gaze_rec = b"FTE1" + struct.pack("<3f", 1.0, 0.15, -0.05) + b"\x00" * 36
        g = parse_overlay_record(gaze_rec)
        self.assertEqual(g.kind, "gaze")
        self.assertTrue(g.gaze[0])

    def test_model_kind_detection(self):
        self.assertEqual(detect_model_kind([1, 3, 256, 256], [1, 2, 256, 256]), "ddcolor")
        self.assertEqual(detect_model_kind([1, 1, 256, 256], [1, 2, 256, 256]), "siggraph17")
        self.assertEqual(detect_model_kind([1, 3, 256, 256], [1, 3, 256, 256]), "rgb")
        self.assertEqual(detect_model_kind([1, 3, 256, 256], [1, 2, 256, 256], "siggraph17"), "siggraph17")


if __name__ == "__main__":
    unittest.main()
