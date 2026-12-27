#!/usr/bin/env python3
"""
Ezo-Guard v4 Host Utility for Gigafirm ZERO7 (Spartan-7 XC7S25 + Raspberry Pi 5).

Supports:
  1. Contest-day Organizer Batch Scoring (--batch <dir> --csv out.csv)
  2. Live 30 FPS Camera HDMI HUD (--camera, 89 B Compact CAM + 4 B BBox Mode)
  3. Zero-hardware dry-run protocol self-test (--sim)

Wire protocol (v4, 140 MHz PL clock):
  Host -> FPGA:
    0x5A 0xA5 + 3,072 B     : 32x32x3 HWC signed INT8 [-128..+127] image + auto-start
    0x5A 0xB5 <lo> <hi>     : INT16 LE Early-Exit margin threshold
    0x5A 0xC5 <idx> <8B LE> : Reload prog_mem[idx[4:0]] (64-bit Layer-ISA)
    0x5A 0xD5 <flags>       : b0=zero_skip_en, b1=tta_en, b2=compact_cam_en

  FPGA -> Host (split CS_N transfer in SPI0 Mode 0):
    [0..1]   0xAA, 0x55
    [2]      pred_class (0=cat, 1=dog, 2=deer, 3=horse)
    [3]      flags (b0=exit_flag, b1=tta_used, b2=low_conf, b3=compact_mode)
    [4..7]   cycle_count (u32 LE)
    [8..11]  skipped_cycles (u32 LE)
    [12..19] logit0..logit3 (4x i16 LE)
    [20..23] bbox [x0, y0, x1, y1] (4x u8 in 0..7 grid coords)
    Compact (89 B):    [24..87] 64 B on-chip 8x8 CAM, [88] sum8([2..87])
    Full    (4,121 B): [24..4119] 4,096 B 8x8x64 FM, [4120] sum8([2..4119])
"""

from __future__ import annotations

import argparse
import csv
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

CLASSES = ("cat", "dog", "deer", "horse")
CLOCK_HZ = 140_000_000
PKT_COMPACT_LEN = 89
PKT_FULL_LEN = 4121


@dataclass
class InferenceResult:
    pred_class: int
    exit_flag: bool
    tta_used: bool
    low_conf: bool
    compact_mode: bool
    cycle_count: int
    skipped_cycles: int
    logits: tuple[int, int, int, int]
    bbox: tuple[int, int, int, int]
    payload: bytes

    @property
    def label(self) -> str:
        return CLASSES[self.pred_class] if 0 <= self.pred_class < 4 else f"cls{self.pred_class}"

    @property
    def latency_ms(self) -> float:
        return (self.cycle_count / CLOCK_HZ) * 1000.0

    @property
    def tier_name(self) -> str:
        if self.exit_flag:
            return "FAST-EE"
        if self.tta_used:
            return "DEEP+TTA"
        return "DEEP-IRB"


def encode_flags(zero_skip: bool = True, tta: bool = True, compact: bool = True) -> int:
    return (1 if zero_skip else 0) | (2 if tta else 0) | (4 if compact else 0)


def parse_packet(raw: bytes) -> InferenceResult:
    if len(raw) not in (PKT_COMPACT_LEN, PKT_FULL_LEN):
        raise ValueError(f"Unexpected packet length {len(raw)} (expected {PKT_COMPACT_LEN} or {PKT_FULL_LEN})")
    if raw[0] != 0xAA or raw[1] != 0x55:
        raise ValueError(f"Bad sync bytes: {raw[0]:02X} {raw[1]:02X}")

    expected_chk = sum(raw[2:-1]) & 0xFF
    if raw[-1] != expected_chk:
        raise ValueError(f"Checksum mismatch: got 0x{raw[-1]:02X}, expected 0x{expected_chk:02X}")

    pred = raw[2]
    flags = raw[3]
    exit_flag = bool(flags & 0x01)
    tta_used = bool(flags & 0x02)
    low_conf = bool(flags & 0x04)
    compact_mode = bool(flags & 0x08)

    if compact_mode and len(raw) != PKT_COMPACT_LEN:
        raise ValueError("compact_mode flag set on non-89B packet")
    if (not compact_mode) and len(raw) != PKT_FULL_LEN:
        raise ValueError(f"compact_mode flag clear on non-{PKT_FULL_LEN}B packet")

    cycle_count, skipped_cycles = struct.unpack_from("<II", raw, 4)
    logits = struct.unpack_from("<hhhh", raw, 12)
    bbox = struct.unpack_from("<BBBB", raw, 20)
    payload = raw[24:-1]

    return InferenceResult(
        pred_class=pred,
        exit_flag=exit_flag,
        tta_used=tta_used,
        low_conf=low_conf,
        compact_mode=compact_mode,
        cycle_count=cycle_count,
        skipped_cycles=skipped_cycles,
        logits=logits,
        bbox=bbox,
        payload=payload,
    )


def build_mock_packet(
    pred: int,
    exit_flag: bool,
    tta_used: bool,
    low_conf: bool,
    compact: bool,
    cycles: int,
    skipped: int,
    logits: tuple[int, int, int, int],
    bbox: tuple[int, int, int, int],
) -> bytes:
    flags = (
        (1 if exit_flag else 0)
        | (2 if tta_used else 0)
        | (4 if low_conf else 0)
        | (8 if compact else 0)
    )
    header = struct.pack(
        "<BBBBIIhhhhBBBB",
        0xAA,
        0x55,
        pred & 0x03,
        flags,
        cycles,
        skipped,
        logits[0],
        logits[1],
        logits[2],
        logits[3],
        bbox[0],
        bbox[1],
        bbox[2],
        bbox[3],
    )
    payload = bytes([64] * (64 if compact else 4096))
    body = header + payload
    chk = sum(body[2:]) & 0xFF
    return body + bytes([chk])


def image_file_to_int8_hwc(path: Path) -> bytes:
    """Load .hex (3072 lines) or standard image (.png/.jpg/.bmp) into 3,072B signed INT8 [-128..127]."""
    if path.suffix.lower() == ".hex":
        vals = [int(line.strip(), 16) & 0xFF for line in path.read_text().splitlines() if line.strip()]
        if len(vals) != 3072:
            raise ValueError(f"{path}: expected 3072 hex bytes, got {len(vals)}")
        return bytes(vals)

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow (PIL) is required for PNG/JPG image loading") from exc

    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    if side != w or side != h:
        img = img.crop((left, top, left + side, top + side))
    img = img.resize((32, 32), Image.Resampling.BILINEAR)
    raw = img.tobytes()
    return bytes((b - 128) & 0xFF for b in raw)  # Signed INT8 [-128..+127] matching train_export.py


# Backward-compatible alias
image_file_to_int7_hwc = image_file_to_int8_hwc


class Zero7Transport:
    def configure(self, zero_skip: bool, tta: bool, compact: bool, ee_thr: int | None = None) -> None:
        raise NotImplementedError

    def infer(self, img_3072b: bytes, compact: bool) -> InferenceResult:
        raise NotImplementedError

    def close(self) -> None:
        pass


class Spi0Transport(Zero7Transport):
    """Raspberry Pi 5 SPI0 Mode 0 transport with split CS_N transfers for ZERO7."""

    def __init__(
        self,
        bus: int = 0,
        dev: int = 0,
        speed_hz: int = 10_000_000,
        wait_ms: float = 2.5,
        ready_gpio: int | None = 24,
    ):
        import spidev  # type: ignore

        self.spi = spidev.SpiDev()
        self.spi.open(bus, dev)
        self.spi.mode = 0
        self.spi.max_speed_hz = speed_hz
        self.wait_s = wait_ms / 1000.0
        self.ready_gpio = ready_gpio
        self._ready_dev = None

        if ready_gpio is not None and ready_gpio >= 0:
            try:
                from gpiozero import DigitalInputDevice  # type: ignore
                from gpiozero.exc import GPIOZeroError  # type: ignore
            except ImportError as exc:
                print(
                    f"NOTE: DATA_READY GPIO {ready_gpio} unavailable ({exc}); "
                    f"falling back to {wait_ms:.2f} ms fixed wait."
                )
            else:
                try:
                    self._ready_dev = DigitalInputDevice(ready_gpio, pull_up=False)
                except (GPIOZeroError, OSError, RuntimeError, ValueError) as exc:
                    print(
                        f"NOTE: DATA_READY GPIO {ready_gpio} unavailable ({exc}); "
                        f"falling back to {wait_ms:.2f} ms fixed wait."
                    )
        else:
            print(
                f"NOTE: DATA_READY GPIO polling disabled (ready_gpio={ready_gpio}); "
                f"using {wait_ms:.2f} ms fixed wait."
            )

    def _xfer_cs(self, data: bytes) -> bytes:
        return bytes(self.spi.xfer2(list(data)))

    def _wait_data_ready(self) -> None:
        if self._ready_dev is None:
            time.sleep(self.wait_s)
            return
        timeout_s = max(0.05, self.wait_s * 10.0)
        deadline = time.monotonic() + timeout_s
        while not self._ready_dev.value:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"DATA_READY (GPIO {self.ready_gpio}) stayed low for > {timeout_s * 1000.0:.1f} ms"
                )
            time.sleep(0.0001)

    def configure(self, zero_skip: bool, tta: bool, compact: bool, ee_thr: int | None = None) -> None:
        flags = encode_flags(zero_skip, tta, compact)
        self._xfer_cs(bytes([0x5A, 0xD5, flags]))
        if ee_thr is not None:
            self._xfer_cs(b"\x5A\xB5" + struct.pack("<h", ee_thr))

    def infer(self, img_3072b: bytes, compact: bool) -> InferenceResult:
        if len(img_3072b) != 3072:
            raise ValueError(f"Expected 3072 bytes, got {len(img_3072b)}")
        # Transfer 1: send sync + 3,072B image in one CS_N=0 frame, then deassert CS_N
        self._xfer_cs(b"\x5A\xA5" + img_3072b)
        self._wait_data_ready()
        # Transfer 2: separate CS_N=0 frame so spi_slave preloads 0xAA cleanly
        rx_len = PKT_COMPACT_LEN if compact else PKT_FULL_LEN
        raw = self._xfer_cs(bytes(rx_len))
        return parse_packet(raw)

    def close(self) -> None:
        if self._ready_dev is not None:
            self._ready_dev.close()
        self.spi.close()


class UartTransport(Zero7Transport):
    """115,200 bps 8N1 UART transport (Zybo Z7-10 Pmod JE or ZERO7 GPIO14/15 fallback)."""

    def __init__(self, port: str, baud: int = 115200, timeout: float = 2.0):
        import serial  # type: ignore

        self.ser = serial.Serial(port, baudrate=baud, timeout=timeout)

    def configure(self, zero_skip: bool, tta: bool, compact: bool, ee_thr: int | None = None) -> None:
        flags = encode_flags(zero_skip, tta, compact)
        self.ser.write(bytes([0x5A, 0xD5, flags]))
        if ee_thr is not None:
            self.ser.write(b"\x5A\xB5" + struct.pack("<h", ee_thr))
        self.ser.flush()

    def infer(self, img_3072b: bytes, compact: bool) -> InferenceResult:
        self.ser.reset_input_buffer()
        self.ser.write(b"\x5A\xA5" + img_3072b)
        self.ser.flush()
        rx_len = PKT_COMPACT_LEN if compact else PKT_FULL_LEN
        raw = self.ser.read(rx_len)
        return parse_packet(raw)

    def close(self) -> None:
        self.ser.close()


class SimTransport(Zero7Transport):
    """Zero-hardware dry-run transport validating full v4 wire framing and checksums."""

    def __init__(self) -> None:
        self.zero_skip = True
        self.tta = True
        self.compact = True
        self.idx = 0

    def configure(self, zero_skip: bool, tta: bool, compact: bool, ee_thr: int | None = None) -> None:
        self.zero_skip = zero_skip
        self.tta = tta
        self.compact = compact

    def infer(self, img_3072b: bytes, compact: bool) -> InferenceResult:
        pred = self.idx % 4
        exit_flag = (self.idx % 2 == 0)
        tta_used = (not exit_flag) and self.tta and (self.idx % 4 == 3)
        cycles = 100_343 if exit_flag else (330_449 if tta_used else 170_424)
        skipped = int(cycles * 0.276) if self.zero_skip else 0
        raw = build_mock_packet(
            pred=pred,
            exit_flag=exit_flag,
            tta_used=tta_used,
            low_conf=False,
            compact=compact,
            cycles=cycles,
            skipped=skipped,
            logits=(10, -20, 90 if pred == 2 else 5, -5),
            bbox=(1, 2, 6, 6),
        )
        self.idx += 1
        return parse_packet(raw)


def discover_images(folder: Path) -> list[tuple[Path, int | None]]:
    img_exts = {".png", ".jpg", ".jpeg", ".bmp"}
    items: list[tuple[Path, int | None]] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in img_exts or (suf == ".hex" and p.name.startswith("img_")):
            parent_name = p.parent.name.lower()
            gt = CLASSES.index(parent_name) if parent_name in CLASSES else None
            items.append((p, gt))
    return items


def run_batch(
    transport: Zero7Transport,
    folder: Path,
    compact: bool,
    csv_out: Path | None,
    *,
    zero_skip: bool = True,
    tta: bool = True,
    ee_thr: int | None = None,
) -> int:
    items = discover_images(folder)
    if not items:
        print(f"No images found under {folder}")
        return 1

    rows = []
    correct = 0
    labeled = 0
    ee_cnt = 0
    tta_cnt = 0
    cyc_sum = 0
    skip_sum = 0

    for path, gt in items:
        img_bytes = image_file_to_int8_hwc(path)
        try:
            res = transport.infer(img_bytes, compact=compact)
        except (ValueError, OSError, TimeoutError) as first_err:
            print(
                f"WARN: {path.name}: link error ({first_err}); re-configuring and retrying once...",
                file=sys.stderr,
            )
            try:
                transport.configure(zero_skip=zero_skip, tta=tta, compact=compact, ee_thr=ee_thr)
                res = transport.infer(img_bytes, compact=compact)
            except (ValueError, OSError, TimeoutError) as retry_err:
                print(
                    f"ERROR: {path.name}: inference failed after retry ({retry_err})",
                    file=sys.stderr,
                )
                return 1
        is_ok = (res.pred_class == gt) if gt is not None else None
        if gt is not None:
            labeled += 1
            if is_ok:
                correct += 1
        if res.exit_flag:
            ee_cnt += 1
        if res.tta_used:
            tta_cnt += 1
        cyc_sum += res.cycle_count
        skip_sum += res.skipped_cycles
        rows.append((path.name, CLASSES[gt] if gt is not None else "", res.label, res.tier_name,
                     res.cycle_count, res.skipped_cycles, f"{res.latency_ms:.3f}",
                     f"{res.bbox[0]},{res.bbox[1]},{res.bbox[2]},{res.bbox[3]}", int(res.low_conf)))

    n = len(items)
    avg_cyc = cyc_sum / n
    avg_ms = (avg_cyc / CLOCK_HZ) * 1000.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    print(f"Batch complete: {n} images | Avg {avg_cyc:.0f} cyc ({avg_ms:.3f} ms / {fps:.0f} FPS)")
    print(f"  Fast Exit: {ee_cnt}/{n} ({100.0*ee_cnt/n:.1f}%) | Tier-3 TTA: {tta_cnt}/{n} ({100.0*tta_cnt/n:.1f}%) | Avg Skipped: {skip_sum/n:.0f}")
    if labeled > 0:
        print(f"  Accuracy : {correct}/{labeled} ({100.0*correct/labeled:.2f}%)")

    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "ground_truth", "pred", "tier", "cycles", "skipped_cycles", "latency_ms", "bbox", "low_conf"])
            w.writerows(rows)
        print(f"  CSV saved: {csv_out}")
    return 0


def run_camera(
    transport: Zero7Transport,
    cam_id: int,
    *,
    zero_skip: bool = True,
    tta: bool = True,
    ee_thr: int | None = None,
) -> int:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera index {cam_id}")
        return 1

    print("Live Ezo-Guard HUD started (press 'q' to quit, 'z' to toggle Zero-Skip, 't' to toggle TTA)")
    ema_fps = 0.0
    prev_t = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            side = min(h, w)
            y0_c = (h - side) // 2
            x0_c = (w - side) // 2
            crop = frame[y0_c:y0_c + side, x0_c:x0_c + side]
            rgb32 = cv2.cvtColor(cv2.resize(crop, (32, 32), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            img_bytes = ((rgb32.astype(np.int16) - 128) & 0xFF).astype(np.uint8).tobytes()

            try:
                res = transport.infer(img_bytes, compact=True)
            except (ValueError, OSError, TimeoutError) as err:
                vis = frame.copy()
                cv2.rectangle(vis, (0, 0), (w, 42), (0, 140, 255), -1)
                cv2.putText(
                    vis,
                    f"Ezo-Guard | [LINK RETRY] {err}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                try:
                    transport.configure(zero_skip, tta, True, ee_thr=ee_thr)
                except (ValueError, OSError, TimeoutError):
                    pass
                cv2.imshow("Ezo-Guard ZERO7 Spartan-7 Live HUD", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue

            now_t = time.perf_counter()
            dt = max(1e-6, now_t - prev_t)
            prev_t = now_t
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps <= 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            cam8 = np.frombuffer(res.payload, dtype=np.uint8).reshape(8, 8)
            cam_max = int(cam8.max())
            vis = frame.copy()
            if cam_max > 0:
                heat_sq = cv2.applyColorMap(
                    cv2.resize((cam8.astype(np.float32) * 255.0 / cam_max).astype(np.uint8), (side, side)),
                    cv2.COLORMAP_JET,
                )
                vis[y0_c:y0_c + side, x0_c:x0_c + side] = cv2.addWeighted(
                    vis[y0_c:y0_c + side, x0_c:x0_c + side], 0.68, heat_sq, 0.32, 0
                )

            if w != h:
                cv2.rectangle(vis, (x0_c, y0_c), (x0_c + side - 1, y0_c + side - 1), (200, 200, 200), 1)

            x0, y0, x1, y1 = res.bbox
            deer_alert = (res.pred_class == 2) and (not res.low_conf)
            if (x1 >= x0) and (y1 >= y0) and cam_max > 0:
                if res.low_conf:
                    color = (0, 140, 255)
                elif deer_alert:
                    color = (0, 0, 255)
                else:
                    color = (0, 220, 255)
                bx0 = x0_c + int(x0 * side / 8)
                by0 = y0_c + int(y0 * side / 8)
                bx1 = x0_c + int((x1 + 1) * side / 8)
                by1 = y0_c + int((y1 + 1) * side / 8)
                cv2.rectangle(vis, (bx0, by0), (bx1, by1), color, 3)

            if res.low_conf:
                banner_color = (45, 45, 45)
                status_tag = "  [LOW CONF]"
            elif deer_alert:
                banner_color = (0, 0, 200)
                status_tag = "  [YEZO DEER ALERT!]"
            else:
                banner_color = (30, 30, 30)
                status_tag = ""

            cv2.rectangle(vis, (0, 0), (w, 42), banner_color, -1)
            fps_tag = f" | {ema_fps:.1f} FPS" if (w >= 320 and h >= 240) else ""
            hud = f"Ezo-Guard | {res.label.upper()} ({res.tier_name}) | {res.latency_ms:.2f} ms{fps_tag} | skip={res.skipped_cycles}{status_tag}"
            cv2.putText(vis, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            if w >= 320 and h >= 240:
                # Bottom-left 96x96 pixel-accurate 32x32 FPGA input inset
                inset = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_LINEAR)
                iy0 = h - 108
                ix0 = 12
                vis[iy0:iy0 + 96, ix0:ix0 + 96] = inset
                cv2.rectangle(vis, (ix0 - 1, iy0 - 1), (ix0 + 96, iy0 + 96), (220, 220, 220), 1)
                cv2.putText(vis, "32x32 INT8", (ix0 + 4, iy0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1)

                # Bottom-right live 4-class INT16 logit bar panel
                px0, py0, pw, ph = w - 220, h - 112, 208, 100
                cv2.rectangle(vis, (px0, py0), (px0 + pw, py0 + ph), (24, 24, 24), -1)
                cv2.rectangle(vis, (px0, py0), (px0 + pw, py0 + ph), (120, 120, 120), 1)
                lmax = max(1, max(abs(int(v)) for v in res.logits))
                for ci, (cname, lval) in enumerate(zip(CLASSES, res.logits)):
                    ry = py0 + 18 + ci * 22
                    cv2.putText(vis, f"{cname[:4].upper()}", (px0 + 8, ry + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)
                    bar_w = int(95 * max(0, int(lval)) / lmax)
                    bcol = (0, 0, 255) if (ci == 2 and deer_alert) else ((0, 210, 190) if ci == res.pred_class else (110, 110, 110))
                    cv2.rectangle(vis, (px0 + 58, ry - 6), (px0 + 58 + bar_w, ry + 6), bcol, -1)
                    cv2.putText(vis, f"{int(lval):+d}", (px0 + 160, ry + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1)

            cv2.imshow("Ezo-Guard ZERO7 Spartan-7 Live HUD", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("z"):
                zero_skip = not zero_skip
                transport.configure(zero_skip, tta, True, ee_thr=ee_thr)
            elif key == ord("t"):
                tta = not tta
                transport.configure(zero_skip, tta, True, ee_thr=ee_thr)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Ezo-Guard v4 Host Utility (ZERO7 SPI0 / UART / Dry-Run)")
    ap.add_argument("--spi", action="store_true", help="Use Raspberry Pi 5 SPI0 Mode 0 transport (default)")
    ap.add_argument("--sim", action="store_true", help="Run zero-hardware protocol dry-run test")
    ap.add_argument("--uart", type=str, default=None, help="UART port (e.g. COM4 or /dev/ttyAMA0)")
    ap.add_argument("--spi-hz", type=int, default=10_000_000, help="SPI0 clock frequency in Hz (default 10 MHz, max 20 MHz)")
    ap.add_argument("--wait-ms", type=float, default=2.5, help="Inference wait between SPI0 TX and RX CS_N frames (ms)")
    ap.add_argument("--ready-gpio", type=int, default=24, help="BCM GPIO pin for FPGA DATA_READY (default 24 / D8; < 0 disables)")
    ap.add_argument("--batch", type=Path, default=None, help="Directory of images (.png/.jpg/.hex) for batch scoring")
    ap.add_argument("--csv", type=Path, default=None, help="Optional CSV output path for --batch mode")
    ap.add_argument("--camera", action="store_true", help="Launch live 30 FPS HDMI camera HUD")
    ap.add_argument("--cam-id", type=int, default=0, help="OpenCV camera index (default 0)")
    ap.add_argument("--compact", action="store_true", help="Request 89 B Compact CAM + BBox mode (default)")
    ap.add_argument("--full-fm", action="store_true", help="Request 4,121 B Full FM mode instead of 89 B Compact CAM")
    ap.add_argument("--no-zero-skip", action="store_true", help="Disable hardware Broadcast Zero-Skipping")
    ap.add_argument("--no-tta", action="store_true", help="Disable Tier-3 Mirror-TTA")
    ap.add_argument("--ee-thr", type=int, default=None, help="Optional INT16 Early-Exit margin threshold override")
    args = ap.parse_args()

    selected_transports = sum([bool(args.spi), bool(args.uart), bool(args.sim)])
    if selected_transports > 1:
        ap.error("--spi, --uart, and --sim are mutually exclusive")
    if args.compact and args.full_fm:
        ap.error("--compact and --full-fm are mutually exclusive")
    if args.camera and args.full_fm:
        ap.error("--camera requires 89 B Compact Mode and cannot be combined with --full-fm")

    if args.batch is None and not args.camera and not args.sim:
        ap.print_help()
        return 0

    zero_skip = not args.no_zero_skip
    tta = not args.no_tta
    compact = not args.full_fm
    if args.sim:
        transport: Zero7Transport = SimTransport()
    elif args.uart:
        transport = UartTransport(args.uart)
    else:
        transport = Spi0Transport(
            speed_hz=args.spi_hz,
            wait_ms=args.wait_ms,
            ready_gpio=args.ready_gpio,
        )

    try:
        transport.configure(zero_skip=zero_skip, tta=tta, compact=compact, ee_thr=args.ee_thr)

        if args.batch is not None:
            return run_batch(
                transport,
                args.batch,
                compact=compact,
                csv_out=args.csv,
                zero_skip=zero_skip,
                tta=tta,
                ee_thr=args.ee_thr,
            )
        if args.camera:
            return run_camera(transport, args.cam_id, zero_skip=zero_skip, tta=tta, ee_thr=args.ee_thr)
        if args.sim:
            # Self-test both Compact (89 B) and Full (4,121 B) packet framing
            dummy = bytes([32] * 3072)
            r_compact = transport.infer(dummy, compact=True)
            r_full = transport.infer(dummy, compact=False)
            assert r_compact.compact_mode and len(r_compact.payload) == 64
            assert (not r_full.compact_mode) and len(r_full.payload) == 4096
            print(f"SIM SELF-TEST PASS: Compact 89B ({r_compact.label}, {r_compact.tier_name}, {r_compact.latency_ms:.3f} ms) "
                  f"& Full 4121B ({r_full.label}, {r_full.tier_name}, {r_full.latency_ms:.3f} ms)")
            return 0

        ap.print_help()
        return 0
    finally:
        transport.close()


if __name__ == "__main__":
    sys.exit(main())
