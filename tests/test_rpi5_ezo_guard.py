"""Black-box acceptance and regression tests for scripts/rpi5_ezo_guard.py (M1)."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "rpi5_ezo_guard.py"
HEX_DIR = REPO_ROOT / "sim" / "hex"


def load_module():
    spec = importlib.util.spec_from_file_location("rpi5_ezo_guard", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rpi5_ezo_guard"] = mod
    spec.loader.exec_module(mod)
    return mod


def hex_file_to_bytes(path: Path) -> bytes:
    vals = [int(line.strip(), 16) & 0xFF for line in path.read_text().splitlines() if line.strip()]
    return bytes(vals)


class TestRpi5EzoGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_module()

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    # ------------------------------------------------------------------
    # 1. Golden .hex / image equivalence & 1:1 center-crop tests (P0-1)
    # ------------------------------------------------------------------
    def test_png_quantization_matches_golden_hex_and_train_export(self) -> None:
        for hex_name in ("img_0.hex", "img_4.hex"):
            with self.subTest(hex_name=hex_name):
                golden_bytes = hex_file_to_bytes(HEX_DIR / hex_name)
                self.assertEqual(len(golden_bytes), 3072)

                # Reverse signed INT8 [-128..127] two's complement -> RGB [0..255]:
                # rgb = signed_i8 + 128 == (u8 ^ 0x80)
                i8_arr = np.frombuffer(golden_bytes, dtype=np.uint8).view(np.int8).reshape(32, 32, 3)
                rgb_arr = (i8_arr.astype(np.int16) + 128).astype(np.uint8)

                # Cross-check against train_export.py quantization: (rgb - 128).astype(int8)
                train_export_bytes = (rgb_arr.astype(np.int32) - 128).astype(np.int8).view(np.uint8).tobytes()
                self.assertEqual(train_export_bytes, golden_bytes)

                with tempfile.TemporaryDirectory() as tmpdir:
                    png_path = Path(tmpdir) / f"{hex_name}.png"
                    Image.fromarray(rgb_arr, mode="RGB").save(png_path)
                    got_bytes = self.mod.image_file_to_int8_hwc(png_path)

                self.assertEqual(len(got_bytes), 3072)
                self.assertEqual(got_bytes, golden_bytes)

    def test_nonsquare_center_crop_behavior(self) -> None:
        # 64x32 wide image: outer left/right 16-px margins are bright red (255, 0, 0),
        # center 32x32 square is uniform (160, 128, 96) -> signed (32, 0, -32) -> (0x20, 0x00, 0xE0)
        wide = np.zeros((32, 64, 3), dtype=np.uint8)
        wide[:, :16] = (255, 0, 0)
        wide[:, 48:] = (255, 0, 0)
        wide[:, 16:48] = (160, 128, 96)

        # 32x64 tall image: top/bottom 16-px margins are bright green (0, 255, 0),
        # center 32x32 square is uniform (96, 160, 128) -> signed (-32, 32, 0) -> (0xE0, 0x20, 0x00)
        tall = np.zeros((64, 32, 3), dtype=np.uint8)
        tall[:16, :] = (0, 255, 0)
        tall[48:, :] = (0, 255, 0)
        tall[16:48, :] = (96, 160, 128)

        with tempfile.TemporaryDirectory() as tmpdir:
            wide_path = Path(tmpdir) / "wide_64x32.png"
            tall_path = Path(tmpdir) / "tall_32x64.png"
            Image.fromarray(wide, mode="RGB").save(wide_path)
            Image.fromarray(tall, mode="RGB").save(tall_path)

            got_wide = self.mod.image_file_to_int8_hwc(wide_path)
            got_tall = self.mod.image_file_to_int8_hwc(tall_path)

        self.assertEqual(got_wide, bytes([0x20, 0x00, 0xE0]) * 1024)
        self.assertEqual(got_tall, bytes([0xE0, 0x20, 0x00]) * 1024)

    # ------------------------------------------------------------------
    # 2. CLI black-box tests (P0-2)
    # ------------------------------------------------------------------
    def test_cli_help_lists_required_flags(self) -> None:
        proc = self._run_cli("--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--spi", "--compact", "--full-fm", "--camera", "--ready-gpio", "--sim", "--batch"):
            with self.subTest(flag=flag):
                self.assertIn(flag, proc.stdout)

    def test_cli_bare_invocation_does_not_crash_with_spidev_error(self) -> None:
        proc = self._run_cli()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("ModuleNotFoundError", proc.stderr)
        self.assertNotIn("spidev", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_cli_sim_batch_hex_passes(self) -> None:
        proc = self._run_cli("--sim", "--batch", "sim/hex")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Batch complete: 10 images", proc.stdout)

    def test_cli_camera_full_fm_rejected_cleanly(self) -> None:
        proc = self._run_cli("--camera", "--full-fm")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_cli_mutually_exclusive_flags_rejected_cleanly(self) -> None:
        for bad_args in (("--spi", "--sim"), ("--compact", "--full-fm"), ("--spi", "--uart", "COM4")):
            with self.subTest(args=bad_args):
                proc = self._run_cli(*bad_args)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)

    # ------------------------------------------------------------------
    # 3. Error recovery & low_conf gating tests (P0-2)
    # ------------------------------------------------------------------
    def test_run_batch_retries_and_recovers_on_transient_error(self) -> None:
        mod = self.mod

        class FlakyTransport:
            def __init__(self) -> None:
                self.calls = 0
                self.config_calls = 0

            def configure(self, zero_skip: bool, tta: bool, compact: bool, ee_thr: int | None = None) -> None:
                self.config_calls += 1

            def infer(self, img_3072b: bytes, compact: bool):
                self.calls += 1
                if self.calls == 1:
                    raise TimeoutError("simulated DATA_READY timeout")
                raw = mod.build_mock_packet(
                    pred=0,
                    exit_flag=True,
                    tta_used=False,
                    low_conf=False,
                    compact=compact,
                    cycles=65_825,
                    skipped=4_000,
                    logits=(71, 35, -50, -68),
                    bbox=(1, 2, 6, 6),
                )
                return mod.parse_packet(raw)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "img_0.hex"
            img_path.write_text((HEX_DIR / "img_0.hex").read_text())

            tr = FlakyTransport()
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mod.run_batch(tr, Path(tmpdir), compact=True, csv_out=None)

        self.assertEqual(rc, 0, buf.getvalue())
        self.assertEqual(tr.calls, 2)
        self.assertGreaterEqual(tr.config_calls, 1)

    def test_run_batch_graceful_nonzero_on_persistent_errors(self) -> None:
        mod = self.mod

        for exc in (TimeoutError("persistent timeout"), ValueError("Checksum mismatch")):
            with self.subTest(exc=type(exc).__name__):
                class FailingTransport:
                    def __init__(self, err: Exception) -> None:
                        self._err = err

                    def configure(self, zero_skip: bool, tta: bool, compact: bool, ee_thr: int | None = None) -> None:
                        pass

                    def infer(self, img_3072b: bytes, compact: bool):
                        raise self._err

                with tempfile.TemporaryDirectory() as tmpdir:
                    img_path = Path(tmpdir) / "img_0.hex"
                    img_path.write_text((HEX_DIR / "img_0.hex").read_text())

                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        rc = mod.run_batch(FailingTransport(exc), Path(tmpdir), compact=True, csv_out=None)

                self.assertNotEqual(rc, 0)
                self.assertNotIn("Traceback", buf.getvalue())

    def test_low_conf_suppresses_deer_alert_and_red_banner(self) -> None:
        mod = self.mod

        # Verify packet decoding preserves low_conf for Deer (pred=2)
        pkt_low = mod.parse_packet(
            mod.build_mock_packet(
                pred=2, exit_flag=False, tta_used=True, low_conf=True, compact=True,
                cycles=188_615, skipped=12_000, logits=(-5, -6, 41, -35), bbox=(1, 1, 6, 4),
            )
        )
        pkt_hi = mod.parse_packet(
            mod.build_mock_packet(
                pred=2, exit_flag=True, tta_used=False, low_conf=False, compact=True,
                cycles=65_825, skipped=6_000, logits=(-31, -19, 52, -8), bbox=(1, 0, 5, 6),
            )
        )
        self.assertEqual(pkt_low.pred_class, 2)
        self.assertTrue(pkt_low.low_conf)
        self.assertEqual(pkt_hi.pred_class, 2)
        self.assertFalse(pkt_hi.low_conf)

        # Black-box check through run_camera HUD rendering using mocked cv2
        recorded_banners: list[tuple[int, int, int]] = []
        recorded_texts: list[str] = []

        class FakeCapture:
            def __init__(self, _cam_id: int) -> None:
                self._n = 0

            def read(self):
                if self._n >= 2:
                    return False, None
                self._n += 1
                return True, np.zeros((64, 64, 3), dtype=np.uint8)

            def isOpened(self) -> bool:
                return True

            def release(self) -> None:
                pass

        fake_cv2 = types.SimpleNamespace(
            COLOR_BGR2RGB=4,
            INTER_LINEAR=1,
            COLORMAP_JET=2,
            FONT_HERSHEY_SIMPLEX=0,
            VideoCapture=FakeCapture,
            resize=lambda img, dsize, interpolation=None: np.zeros((dsize[1], dsize[0], 3), dtype=np.uint8)
            if img.ndim == 3
            else np.zeros((dsize[1], dsize[0]), dtype=np.uint8),
            cvtColor=lambda img, code: img,
            applyColorMap=lambda img, cmap: np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8),
            addWeighted=lambda a, alpha, b, beta, gamma: a.copy(),
            rectangle=lambda img, pt1, pt2, color, thickness=1: (
                recorded_banners.append(tuple(color)) if thickness == -1 else None
            ),
            putText=lambda img, text, org, font, scale, color, thickness=1: recorded_texts.append(text),
            imshow=lambda title, img: None,
            waitKey=lambda delay: 255,
            destroyAllWindows=lambda: None,
        )

        class TwoFrameDeerTransport:
            def __init__(self) -> None:
                self._packets = [pkt_low, pkt_hi]
                self._idx = 0

            def configure(self, zero_skip: bool, tta: bool, compact: bool, ee_thr: int | None = None) -> None:
                pass

            def infer(self, img_3072b: bytes, compact: bool):
                res = self._packets[self._idx]
                self._idx += 1
                return res

        with mock.patch.dict(sys.modules, {"cv2": fake_cv2}):
            rc = mod.run_camera(TwoFrameDeerTransport(), cam_id=0)

        self.assertEqual(rc, 0)
        self.assertEqual(len(recorded_texts), 2)
        self.assertEqual(len(recorded_banners), 2)

        # Frame 0: pred=2, low_conf=True -> NO Deer alert, NO red banner (0, 0, 200)
        self.assertNotIn("YEZO DEER ALERT", recorded_texts[0])
        self.assertIn("LOW CONF", recorded_texts[0])
        self.assertNotEqual(recorded_banners[0], (0, 0, 200))

        # Frame 1: pred=2, low_conf=False -> YES Deer alert, YES red banner (0, 0, 200)
        self.assertIn("YEZO DEER ALERT", recorded_texts[1])
        self.assertNotIn("LOW CONF", recorded_texts[1])
        self.assertEqual(recorded_banners[1], (0, 0, 200))

    # ------------------------------------------------------------------
    # 4. Phase 2 140 MHz & 4,121B Full-FM (8x8x64) tests
    # ------------------------------------------------------------------
    def test_phase2_clock_and_full_fm_4121b_packet_parsing(self) -> None:
        mod = self.mod
        self.assertEqual(mod.CLOCK_HZ, 140_000_000)
        self.assertEqual(mod.PKT_COMPACT_LEN, 89)
        self.assertEqual(mod.PKT_FULL_LEN, 4121)

        raw_full = mod.build_mock_packet(
            pred=1,
            exit_flag=False,
            tta_used=False,
            low_conf=False,
            compact=False,
            cycles=170_424,
            skipped=64_487,
            logits=(12, 180, -30, 5),
            bbox=(1, 1, 6, 6),
        )
        self.assertEqual(len(raw_full), 4121)
        res_full = mod.parse_packet(raw_full)
        self.assertFalse(res_full.compact_mode)
        self.assertEqual(len(res_full.payload), 4096)
        self.assertEqual(res_full.pred_class, 1)
        self.assertEqual(res_full.cycle_count, 170_424)
        self.assertEqual(res_full.skipped_cycles, 64_487)
        self.assertAlmostEqual(res_full.latency_ms, (170_424 / 140_000_000) * 1000.0, places=6)

        raw_compact = mod.build_mock_packet(
            pred=3,
            exit_flag=True,
            tta_used=False,
            low_conf=False,
            compact=True,
            cycles=100_343,
            skipped=27_694,
            logits=(-10, 4, 2, 110),
            bbox=(2, 1, 5, 6),
        )
        self.assertEqual(len(raw_compact), 89)
        res_compact = mod.parse_packet(raw_compact)
        self.assertTrue(res_compact.compact_mode)
        self.assertEqual(len(res_compact.payload), 64)

        with self.assertRaises(ValueError):
            mod.parse_packet(bytes([0xAA, 0x55]) + bytes(2071))

    def test_cli_sim_selftest_and_full_fm_batch_pass(self) -> None:
        proc_sim = self._run_cli("--sim")
        self.assertEqual(proc_sim.returncode, 0, proc_sim.stderr)
        self.assertIn("SIM SELF-TEST PASS", proc_sim.stdout)
        self.assertIn("89B", proc_sim.stdout)
        self.assertIn("4121B", proc_sim.stdout)

        proc_full = self._run_cli("--sim", "--batch", "sim/hex", "--full-fm")
        self.assertEqual(proc_full.returncode, 0, proc_full.stderr)
        self.assertIn("Batch complete: 10 images", proc_full.stdout)

    # ------------------------------------------------------------------
    # 5. Dashboard Phase 2 regression tests (HTML defaults & app.js logic)
    # ------------------------------------------------------------------
    def test_dashboard_html_phase2_defaults_and_no_stale_footer(self) -> None:
        html_path = REPO_ROOT / "dashboard" / "index.html"
        html = html_path.read_text(encoding="utf-8")

        for expected in (
            "140000000",
            "9,253 LUTs",
            "0.391 W SAIF",
            "42.5 / 45 BRAM36",
            "115.28 KB",
            "4 KB fm_skip",
            "4,121B / 89B",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, html)

        for stale in (
            "8,020 LUTs",
            "0.372 W",
            "24 / 45 BRAM36",
            "35.06 KB",
            "2 KB fm_skip",
            "RX 2,073B",
        ):
            with self.subTest(stale=stale):
                self.assertNotIn(stale, html)

    def test_dashboard_app_js_sync_labels_and_low_conf_gating(self) -> None:
        app_js = (REPO_ROOT / "dashboard" / "app.js").read_text(encoding="utf-8")
        mock_path = REPO_ROOT / "dashboard" / "mock_data.json"

        # Ensure unconditional `lowConf = ttaUsed;` regression never returns
        self.assertIsNone(re.search(r"\blowConf\s*=\s*ttaUsed\s*;", app_js))

        # Execute real syncHardwareLabels() & lowConf logic from dashboard/app.js in Node.js
        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const [appPath, mockPath] = process.argv.slice(1);
const src = fs.readFileSync(appPath, "utf8");
const mockData = JSON.parse(fs.readFileSync(mockPath, "utf8"));

function extractBlock(marker) {
  const start = src.indexOf(marker);
  if (start < 0) throw new Error("Missing marker: " + marker);
  let depth = 0;
  let inBrace = false;
  for (let i = start; i < src.length; i++) {
    const ch = src[i];
    if (ch === "{") { depth++; inBrace = true; }
    else if (ch === "}") {
      depth--;
      if (inBrace && depth === 0) return src.slice(start, i + 1);
    }
  }
  throw new Error("Unclosed block for: " + marker);
}

const hwCfgMatch = src.match(/const HW_CONFIG = \{[\s\S]*?\n  \};/);
if (!hwCfgMatch) throw new Error("HW_CONFIG not found");
const fnGetFm = extractBlock("function getFmBytes()");
const fnGetPktLen = extractBlock("function getPacketLen(");
const fnTop2 = extractBlock("function computeTop2Margin(");
const fnSync = extractBlock("function syncHardwareLabels()");

// Extract the lowConf assignment inside the dual-path mock branch
const lowConfMatch = src.match(/lowConf = ttaUsed\s*\?[\s\S]*?:\s*0;/);
if (!lowConfMatch) throw new Error("lowConf assignment not found");

const dom = {
  clockRateSelect: { options: [{ value: "140000000" }], value: "140000000", insertBefore() {} },
  latencyLabel: { textContent: "" },
  thrCmdBadge: { textContent: "" },
  hwTargetsVal: { textContent: "" },
  hwDspVal: { textContent: "" },
  hwBramVal: { textContent: "" },
  hwUartVal: { textContent: "" },
};
const state = { activeThreshold: 68, compactMode: false };
const context = {
  dom,
  state,
  document: { createElement: () => ({ value: "", textContent: "" }) },
  buildThresholdCommand: () => new Uint8Array([0x5a, 0xb5, 0x44, 0x00]),
  formatHexBytes: () => "5A B5 44 00",
  results: {},
  mockSamples: mockData.samples,
};
vm.createContext(context);
vm.runInContext(
  [
    hwCfgMatch[0].replace("const HW_CONFIG =", "var HW_CONFIG ="),
    fnGetFm,
    fnGetPktLen,
    fnTop2,
    fnSync,
    "syncHardwareLabels();",
    "for (const idx of [7, 8, 9]) {",
    "  const sample = mockSamples[idx];",
    "  const isDefaultPath = true;",
    "  const ttaUsed = sample.tta_used ? 1 : 0;",
    "  const logits = sample.logits;",
    "  let lowConf = 0;",
    "  " + lowConfMatch[0],
    "  results[idx] = { ttaUsed, lowConf, margin: computeTop2Margin(logits).margin };",
    "}",
  ].join("\n"),
  context
);

console.log(JSON.stringify({
  hwTargets: dom.hwTargetsVal.textContent,
  hwDsp: dom.hwDspVal.textContent,
  hwBram: dom.hwBramVal.textContent,
  hwUart: dom.hwUartVal.textContent,
  samples: context.results,
}));
"""
        proc = subprocess.run(
            ["node", "-e", node_script, str(REPO_ROOT / "dashboard" / "app.js"), str(mock_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertIn("xc7s25csga225-1", out["hwTargets"])
        self.assertIn("140 MHz", out["hwTargets"])
        self.assertIn("9,253 LUTs", out["hwDsp"])
        self.assertIn("0.391 W SAIF", out["hwDsp"])
        self.assertIn("42.5 / 45 BRAM36", out["hwBram"])
        self.assertIn("4,121B / 89B", out["hwUart"])

        self.assertEqual(out["samples"]["7"]["ttaUsed"], 1)
        self.assertEqual(out["samples"]["7"]["lowConf"], 1)
        self.assertEqual(out["samples"]["8"]["ttaUsed"], 1)
        self.assertEqual(out["samples"]["8"]["lowConf"], 0)
        self.assertGreaterEqual(out["samples"]["8"]["margin"], 264)
        self.assertEqual(out["samples"]["9"]["ttaUsed"], 1)
        self.assertEqual(out["samples"]["9"]["lowConf"], 1)

    def test_hud_16x9_center_square_roi_and_widgets(self) -> None:
        """Verify 16:9 (640x360) camera HUD aligns BBox inside the center 360x360 ROI and draws widgets."""
        mod = self.mod
        pkt = mod.parse_packet(
            mod.build_mock_packet(
                pred=2, exit_flag=True, tta_used=False, low_conf=False, compact=True,
                cycles=100_343, skipped=30_000, logits=(-50, -30, 120, -40), bbox=(1, 0, 5, 6),
            )
        )
        rects: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int, int], int]] = []
        texts: list[str] = []

        class FakeCap16x9:
            def __init__(self, _cam_id: int) -> None:
                self._n = 0

            def read(self):
                if self._n >= 1:
                    return False, None
                self._n += 1
                return True, np.zeros((360, 640, 3), dtype=np.uint8)

            def isOpened(self) -> bool:
                return True

            def release(self) -> None:
                pass

        fake_cv2 = types.SimpleNamespace(
            COLOR_BGR2RGB=4,
            INTER_LINEAR=1,
            COLORMAP_JET=2,
            FONT_HERSHEY_SIMPLEX=0,
            VideoCapture=FakeCap16x9,
            resize=lambda img, dsize, interpolation=None: np.zeros((dsize[1], dsize[0], 3), dtype=np.uint8)
            if img.ndim == 3
            else np.zeros((dsize[1], dsize[0]), dtype=np.uint8),
            cvtColor=lambda img, code: img,
            applyColorMap=lambda img, cmap: np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8),
            addWeighted=lambda a, alpha, b, beta, gamma: a.copy(),
            rectangle=lambda img, pt1, pt2, color, thickness=1: rects.append((pt1, pt2, tuple(color), thickness)),
            putText=lambda img, text, org, font, scale, color, thickness=1: texts.append(text),
            imshow=lambda title, img: None,
            waitKey=lambda delay: 255,
            destroyAllWindows=lambda: None,
        )

        class SingleFrameTransport:
            def configure(self, zero_skip: bool, tta: bool, compact: bool, ee_thr: int | None = None) -> None:
                pass

            def infer(self, img_3072b: bytes, compact: bool):
                return pkt

        with mock.patch.dict(sys.modules, {"cv2": fake_cv2}):
            rc = mod.run_camera(SingleFrameTransport(), cam_id=0)

        self.assertEqual(rc, 0)
        # Center square ROI on 640x360 is x0_c = (640-360)//2 = 140, side = 360.
        # BBox (1,0,5,6) must map to x in [140 + 45, 140 + 270] = [185, 410], y in [0, 315], color=(0,0,255), thickness=3.
        bbox_rects = [r for r in rects if r[3] == 3]
        self.assertEqual(len(bbox_rects), 1)
        self.assertEqual(bbox_rects[0][0], (140 + int(1 * 360 / 8), int(0 * 360 / 8)))
        self.assertEqual(bbox_rects[0][1], (140 + int(6 * 360 / 8), int(7 * 360 / 8)))
        self.assertEqual(bbox_rects[0][2], (0, 0, 255))
        # Verify 32x32 INT8 inset label, FPS tag, and 4-class logit labels are rendered
        joined = " | ".join(texts)
        self.assertIn("32x32 INT8", joined)
        self.assertIn("FPS", joined)
        self.assertIn("DEER", joined)
        self.assertIn("YEZO DEER ALERT", joined)


if __name__ == "__main__":
    unittest.main()
