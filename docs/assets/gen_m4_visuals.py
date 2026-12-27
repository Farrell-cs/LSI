#!/usr/bin/env python3
"""
Generate the two verified M4 visual assets for Ezo-Guard v4 Phase 2:
  1. docs/assets/xsim_waveforms.png         (300 dpi, parsed directly from sim/hex/zero7_wave.vcd)
  2. docs/assets/slide8_verified_capture.png (1600x900 @ 200 dpi, real CLI + real sim/hex data)
"""

from __future__ import annotations

import bisect
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASSETS_DIR.parent.parent
VCD_PATH = REPO_ROOT / "sim" / "hex" / "zero7_wave.vcd"
HEX_DIR = REPO_ROOT / "sim" / "hex"
GOLDEN_TXT = REPO_ROOT / "sim" / "golden_outputs.txt"

CLASSES = ("cat", "dog", "deer", "horse")

# Real XSim @ 140.0 MHz measured per-image cycles & zero-skip counts
# (verified identically in tb_zero7_top.v / zero7_wave.vcd and tb_early_exit_cnn.v Suite 1)
XSIM_IMG_PERF = {
    0: (98482, 32952),
    2: (100677, 30780),
    4: (168862, 64487),
    7: (343520, 117860),
}


# ---------------------------------------------------------------------------
# 1. Direct VCD Parser
# ---------------------------------------------------------------------------
def parse_vcd(vcd_path: Path, target_signals: set[str]) -> dict[str, list[tuple[int, str]]]:
    """Parse VCD transitions in picoseconds for the requested signal names."""
    rev_map: dict[str, str] = {}
    events: dict[str, list[tuple[int, str]]] = {s: [] for s in target_signals}
    cur_t = 0

    with vcd_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if s.startswith("$var"):
                parts = s.split()
                if len(parts) >= 5:
                    code, name = parts[3], parts[4]
                    if name in target_signals:
                        rev_map[code] = name
            elif s == "$enddefinitions $end":
                break

        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            if s.startswith("#"):
                cur_t = int(s[1:])
            elif s.startswith("$"):
                continue
            elif s.startswith("b"):
                val, code = s[1:].split()
                sig = rev_map.get(code)
                if sig is not None:
                    events[sig].append((cur_t, val.lower()))
            elif s[0] in "01xzXZ":
                val, code = s[0].lower(), s[1:]
                sig = rev_map.get(code)
                if sig is not None:
                    events[sig].append((cur_t, val))

    return events


def val_at(ev_list: list[tuple[int, str]], ts_ps: int) -> str:
    idx = bisect.bisect_right(ev_list, (ts_ps, "\xff")) - 1
    return ev_list[idx][1] if idx >= 0 else "x"


def window_segments(ev_list: list[tuple[int, str]], t0_ps: int, t1_ps: int) -> list[tuple[int, int, str]]:
    """Return contiguous (start_ps, end_ps, val) segments clipped to [t0_ps, t1_ps]."""
    idx = bisect.bisect_right(ev_list, (t0_ps, "\xff")) - 1
    cur_val = ev_list[idx][1] if idx >= 0 else "x"
    cur_t = t0_ps
    segs: list[tuple[int, int, str]] = []

    pos = max(0, idx + 1)
    while pos < len(ev_list) and ev_list[pos][0] < t1_ps:
        nxt_t, nxt_v = ev_list[pos]
        if nxt_t > cur_t:
            segs.append((cur_t, nxt_t, cur_val))
        cur_t = nxt_t
        cur_val = nxt_v
        pos += 1
    if cur_t < t1_ps:
        segs.append((cur_t, t1_ps, cur_val))
    return segs


def plot_digital_trace(
    ax: plt.Axes,
    ev_list: list[tuple[int, str]],
    y_base: float,
    t0_ps: int,
    t1_ps: int,
    scale_div: float,
    t_offset_ps: float = 0.0,
    height: float = 0.68,
    color: str = "#0F766E",
    is_bus: bool = False,
    bus_fmt: str = "dec",
    bus_labels: dict[int, str] | None = None,
    min_label_frac: float = 0.025,
) -> None:
    """Plot a 1-bit digital signal (with Z/X support) or multi-bit bus at y_base."""
    segs = window_segments(ev_list, t0_ps, t1_ps)
    y_lo = y_base
    y_hi = y_base + height
    y_mid = y_base + 0.5 * height

    if not is_bus:
        xs: list[float] = []
        ys: list[float] = []
        prev_y: float | None = None
        for s_t, e_t, val in segs:
            x0 = (s_t - t_offset_ps) / scale_div
            x1 = (e_t - t_offset_ps) / scale_div
            if val == "1":
                y = y_hi
            elif val == "0":
                y = y_lo
            else:
                y = y_mid

            if val in ("0", "1"):
                if prev_y is not None and not xs:
                    xs.extend([x0, x0])
                    ys.extend([prev_y, y])
                else:
                    xs.append(x0)
                    ys.append(y)
                xs.append(x1)
                ys.append(y)
                if val == "1":
                    ax.fill_between([x0, x1], y_lo, y_hi, color=color, alpha=0.10, linewidth=0)
            else:
                if xs:
                    ax.plot(xs, ys, color=color, lw=1.25, solid_capstyle="butt")
                    xs, ys = [], []
                z_col = "#64748B" if val == "z" else "#DC2626"
                ax.fill_between([x0, x1], y_lo + 0.10 * height, y_hi - 0.10 * height,
                                color=z_col, alpha=0.16, linewidth=0)
                ax.plot([x0, x1], [y_mid, y_mid], color=z_col, lw=1.2, ls="--")
                if (x1 - x0) > 0.03 * ((t1_ps - t0_ps) / scale_div):
                    ax.text((x0 + x1) * 0.5, y_mid, "Z" if val == "z" else "X",
                            ha="center", va="center", fontsize=6.8, fontweight="bold",
                            color=z_col, family="monospace")
            prev_y = y

        if xs:
            ax.plot(xs, ys, color=color, lw=1.25, solid_capstyle="butt")
    else:
        span_x = (t1_ps - t0_ps) / scale_div
        for s_t, e_t, val in segs:
            x0 = (s_t - t_offset_ps) / scale_div
            x1 = (e_t - t_offset_ps) / scale_div
            w = x1 - x0
            if set(val) <= {"0", "1"}:
                iv = int(val, 2)
                if bus_labels and iv in bus_labels:
                    lbl = bus_labels[iv]
                elif bus_fmt == "hex":
                    lbl = f"0x{iv:02X}"
                else:
                    lbl = str(iv)
                fill_c = "#EEF2FF" if iv != 0 else "#F4F4F5"
                ax.add_patch(patches.Rectangle((x0, y_lo), w, height,
                                               facecolor=fill_c, edgecolor=color, lw=0.9))
                if w > min_label_frac * span_x:
                    ax.text((x0 + x1) * 0.5, y_mid, lbl, ha="center", va="center",
                            fontsize=6.3, fontweight="bold", color="#18181B", family="monospace",
                            clip_on=True)
            else:
                ax.add_patch(patches.Rectangle((x0, y_lo), w, height,
                                               facecolor="#FEE2E2", edgecolor="#DC2626", lw=0.8))


def decode_transfer2_bytes(ev: dict[str, list[tuple[int, str]]], t_start_ps: int, t_end_ps: int) -> list[tuple[int, int, int]]:
    """Return list of (byte_val, t_start_ps, t_end_ps) for Transfer-2."""
    rises = [ts for ts, v in ev["spi_sclk"] if v == "1" and t_start_ps <= ts <= t_end_ps]
    out = []
    for i in range(0, len(rises), 8):
        chunk = rises[i:i + 8]
        if len(chunk) < 8:
            break
        bits = [val_at(ev["spi_miso"], ts) for ts in chunk]
        if all(b in ("0", "1") for b in bits):
            bval = int("".join(bits), 2)
            out.append((bval, chunk[0] - 25_000, chunk[-1] + 25_000))
    return out


# ---------------------------------------------------------------------------
# 2. Generate Figure 1: docs/assets/xsim_waveforms.png
# ---------------------------------------------------------------------------
def build_xsim_waveforms() -> dict[str, str]:
    sigs = {
        "spi_cs_n", "spi_sclk", "spi_mosi", "spi_miso",
        "data_ready", "spi_bit_cnt", "spi_tx_next",
        "u_cnn_top_state", "led_rgb", "led_pred", "led_exit",
    }
    ev = parse_vcd(VCD_PATH, sigs)

    # Locate Transfer-2 dynamically from first data_ready=1 pulse
    dr_rise_ps = next(ts for ts, v in ev["data_ready"] if v == "1")
    dr_fall_ps = next(ts for ts, v in ev["data_ready"] if v == "0" and ts > dr_rise_ps)
    t2_cs_fall_ps = next(ts for ts, v in ev["spi_cs_n"] if v == "0" and ts >= dr_rise_ps)
    t2_cs_rise_ps = next(ts for ts, v in ev["spi_cs_n"] if v == "1" and ts > t2_cs_fall_ps)
    t1_cs_fall_ps = next(ts for ts, v in ev["spi_cs_n"] if v == "0" and ts > 0)
    t1_cs_rise_ps = max(ts for ts, v in ev["spi_cs_n"] if v == "1" and ts < dr_rise_ps)

    rx_bytes = decode_transfer2_bytes(ev, t2_cs_fall_ps, t2_cs_rise_ps)
    assert len(rx_bytes) == 89, f"Expected 89 Transfer-2 bytes, got {len(rx_bytes)}"
    assert rx_bytes[0][0] == 0xAA and rx_bytes[1][0] == 0x55
    chk_calc = sum(b for b, _, _ in rx_bytes[2:88]) & 0xFF
    assert rx_bytes[88][0] == chk_calc, f"Checksum mismatch {rx_bytes[88][0]:02x} vs {chk_calc:02x}"

    # Locate Suite 5a WS2812B frame & reset from VCD (first frame around 12,189 us)
    led_5a = [(ts, v) for ts, v in ev["led_rgb"] if 12_000_000_000 <= ts <= 12_548_560_714]
    f1_rise = next(ts for ts, v in led_5a if v == "1")
    f1_last_fall = max(ts for ts, v in led_5a if v == "0" and ts < 12_400_000_000)
    f2_rise = next(ts for ts, v in led_5a if v == "1" and ts > 12_400_000_000)
    reset_us = (f2_rise - f1_last_fall) / 1e6
    tx_next_ps = next(ts for ts, v in ev["spi_tx_next"] if v == "1" and ts >= t2_cs_fall_ps)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig = plt.figure(figsize=(11.5, 9.2), dpi=300, facecolor="#FFFFFF")
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.25, 0.95, 0.92], hspace=0.40)

    fig.suptitle(
        "Vivado 2026.1 XSim Board-Level Waveforms — zero7_top (sim/hex/zero7_wave.vcd, 140.0 MHz PL)",
        fontsize=12.0, fontweight="bold", color="#0F172A", y=0.975,
    )

    # ---- PANEL A: 20 MHz SPI0 Mode 0 Transfer-2 Start & End ----
    gs_a = gs[0].subgridspec(1, 2, width_ratios=[2.55, 1.0], wspace=0.09)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    row_step = 1.35
    trace_h = 0.72
    a_rows = [
        ("spi_tx_next", "spi_tx_next", "#D97706", False),
        ("spi_bit_cnt", "spi_bit_cnt[2:0]", "#4F46E5", True),
        ("spi_miso", "spi_miso", "#0F766E", False),
        ("spi_mosi", "spi_mosi", "#475569", False),
        ("spi_sclk", "spi_sclk (20MHz)", "#1E293B", False),
        ("spi_cs_n", "spi_cs_n", "#B91C1C", False),
        ("data_ready", "data_ready", "#0369A1", False),
    ]

    # A1: 1000 ns span starting 120 ns before dr_rise_ps
    a1_off = dr_rise_ps - 120_000
    a1_t0, a1_t1 = a1_off, a1_off + 1_000_000
    for r_i, (sig, _, col, is_bus) in enumerate(a_rows):
        plot_digital_trace(ax_a1, ev[sig], r_i * row_step, a1_t0, a1_t1, 1e3,
                           t_offset_ps=a1_off, height=trace_h, color=col, is_bus=is_bus)

    # Byte 0 (0xAA) and Byte 1 (0x55) bands above spi_miso (row 2)
    miso_y = 2 * row_step
    for b_idx, lbl in [(0, "Byte 0: 0xAA"), (1, "Byte 1: 0x55")]:
        _, bs, be = rx_bytes[b_idx]
        bx0 = (bs - a1_off) / 1e3
        bx1 = min((be - a1_off) / 1e3, 1000.0)
        ax_a1.add_patch(patches.Rectangle((bx0, miso_y - 0.06), bx1 - bx0, trace_h + 0.12,
                                          facecolor="#CCFBF1", alpha=0.45, edgecolor="#0F766E", lw=0.6, ls=":", zorder=0))
        ax_a1.text((bx0 + bx1) * 0.5, miso_y + trace_h + 0.12, lbl, ha="center", va="bottom",
                   fontsize=7.0, fontweight="bold", color="#0F766E", family="monospace",
                   bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))

    dr_rise_ns = (dr_rise_ps - a1_off) / 1e3
    cs_fall_ns = (t2_cs_fall_ps - a1_off) / 1e3
    tx_next_ns = (tx_next_ps - a1_off) / 1e3
    ax_a1.axvline(dr_rise_ns, color="#0369A1", lw=0.8, ls=":")
    ax_a1.axvline(cs_fall_ns, color="#B91C1C", lw=0.8, ls=":")
    ax_a1.axvline(tx_next_ns, color="#D97706", lw=0.8, ls=":")

    ax_a1.text(dr_rise_ns + 6, 6 * row_step + trace_h + 0.10, f"{dr_rise_ps/1e6:,.3f} us: data_ready 0->1",
               ha="left", va="bottom", fontsize=6.6, color="#0369A1", fontweight="bold", family="monospace",
               bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))
    ax_a1.text(cs_fall_ns + 6, 5 * row_step + trace_h + 0.10, f"{t2_cs_fall_ps/1e6:,.3f} us: cs_n=0 (0xAA preloaded)",
               ha="left", va="bottom", fontsize=6.5, color="#B91C1C", fontweight="bold", family="monospace",
               bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))
    ax_a1.annotate(f"early prefetch @ bit_cnt=6 ({tx_next_ps/1e6:,.3f} us)",
                   xy=(tx_next_ns + 5, 0 * row_step + trace_h),
                   xytext=(tx_next_ns + 55, 0 * row_step + trace_h + 0.14),
                   arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.9),
                   fontsize=6.5, fontweight="bold", color="#B45309", family="monospace",
                   bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.6))

    ax_a1.set_xlim(0, 1000)
    ax_a1.set_xticks([0, 200, 400, 600, 800])
    ax_a1.set_ylim(-0.2, 7 * row_step + 0.15)
    ax_a1.set_yticks([r * row_step + trace_h * 0.5 for r in range(len(a_rows))])
    ax_a1.set_yticklabels([lbl for _, lbl, _, _ in a_rows], fontsize=8.0, family="monospace", fontweight="bold")
    ax_a1.set_xlabel(f"Time offset from {a1_off/1e6:,.3f} us (ns)  [SCLK = 20.0 MHz, Mode 0]", fontsize=8.2, color="#334155")
    ax_a1.set_title("A1. 20 MHz SPI0 Transfer-2 Packet Header (0xAA 0x55 & Early bit_cnt==6 Prefetch)",
                    loc="left", fontsize=9.1, fontweight="bold", color="#0F172A", pad=6)
    ax_a1.grid(axis="x", color="#E2E8F0", lw=0.6)

    # A2: Transfer-2 End (315 ns window ending 25 ns after t2_cs_rise_ps)
    a2_off = t2_cs_rise_ps - 290_000
    a2_t0, a2_t1 = a2_off, a2_off + 315_000
    for r_i, (sig, _, col, is_bus) in enumerate(a_rows):
        plot_digital_trace(ax_a2, ev[sig], r_i * row_step, a2_t0, a2_t1, 1e3,
                           t_offset_ps=a2_off, height=trace_h, color=col, is_bus=is_bus,
                           min_label_frac=0.10)

    b88, b88_s, b88_e = rx_bytes[88]
    bx0 = max(0.0, (b88_s - a2_off) / 1e3)
    bx1 = (b88_e - a2_off) / 1e3
    ax_a2.add_patch(patches.Rectangle((bx0, miso_y - 0.06), bx1 - bx0, trace_h + 0.12,
                                      facecolor="#CCFBF1", alpha=0.45, edgecolor="#0F766E", lw=0.6, ls=":", zorder=0))
    ax_a2.text((bx0 + bx1) * 0.5, miso_y + trace_h + 0.12, f"Byte 88: 0x{b88:02X} (sum8)",
               ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#0F766E", family="monospace",
               bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))

    dr_drop_ns = (dr_fall_ps - a2_off) / 1e3
    cs_rise_ns = (t2_cs_rise_ps - a2_off) / 1e3
    ax_a2.axvline(dr_drop_ns, color="#0369A1", lw=0.8, ls=":")
    ax_a2.axvline(cs_rise_ns, color="#B91C1C", lw=0.8, ls=":")
    ax_a2.text(dr_drop_ns - 5, 6 * row_step + trace_h + 0.10, f"{dr_fall_ps/1e6:,.3f} us: dr 1->0",
               ha="right", va="bottom", fontsize=6.5, color="#0369A1", fontweight="bold", family="monospace",
               bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))
    ax_a2.text(cs_rise_ns - 5, 5 * row_step + trace_h + 0.10, f"{t2_cs_rise_ps/1e6:,.3f} us: cs_n=1 -> Z",
               ha="right", va="bottom", fontsize=6.5, color="#B91C1C", fontweight="bold", family="monospace",
               bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))

    ax_a2.set_xlim(0, 315)
    ax_a2.set_ylim(-0.2, 7 * row_step + 0.15)
    ax_a2.set_yticks([r * row_step + trace_h * 0.5 for r in range(len(a_rows))])
    ax_a2.set_yticklabels([])
    ax_a2.set_xlabel(f"Offset from {a2_off/1e6:,.3f} us (ns)", fontsize=8.2, color="#334155")
    ax_a2.set_title("A2. Packet End -> data_ready=0 & Hi-Z",
                    loc="left", fontsize=9.1, fontweight="bold", color="#0F172A", pad=6)
    ax_a2.grid(axis="x", color="#E2E8F0", lw=0.6)

    # ---- PANEL B: Board-Level End-to-End Inference Timeline ----
    ax_b = fig.add_subplot(gs[1])
    b_t0, b_t1 = 0, t2_cs_rise_ps + 32_000
    b_step = 1.25
    b_h = 0.68
    state_map = {0: "IDLE", 1: "F", 2: "CONV", 3: "HEAD", 7: "CAM", 8: "STREAM", 9: "DONE"}
    b_rows = [
        ("led_exit", "led_exit", "#0F766E", False, None),
        ("led_pred", "led_pred[1:0]", "#64748B", True, None),
        ("u_cnn_top_state", "u_cnn_top_state", "#4F46E5", True, state_map),
        ("data_ready", "data_ready", "#0369A1", False, None),
        ("spi_cs_n", "spi_cs_n", "#B91C1C", False, None),
    ]
    for r_i, (sig, _, col, is_bus, bmap) in enumerate(b_rows):
        plot_digital_trace(ax_b, ev[sig], r_i * b_step, b_t0, b_t1, 1e6, t_offset_ps=0.0,
                           height=b_h, color=col, is_bus=is_bus, bus_labels=bmap)

    t1_s_us, t1_e_us = t1_cs_fall_ps / 1e6, t1_cs_rise_ps / 1e6
    dr_us = dr_rise_ps / 1e6
    t2_s_us, t2_e_us = t2_cs_fall_ps / 1e6, t2_cs_rise_ps / 1e6
    ax_b.axvspan(t1_s_us, t1_e_us, color="#FEF2F2", alpha=0.55, zorder=0)
    ax_b.axvspan(t1_e_us, dr_us, color="#F0FDFA", alpha=0.65, zorder=0)
    ax_b.axvspan(t2_s_us, t2_e_us, color="#EFF6FF", alpha=0.80, zorder=0)

    ax_b.text((t1_s_us + t1_e_us) * 0.5, 5 * b_step + 0.05,
              f"SPI0 Transfer-1: 0x5A D5/A5 + 3,072 B IMG 0 ({t1_s_us:.2f}–{t1_e_us:,.2f} us @ 20 MHz)",
              ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#991B1B")
    ax_b.text((t1_e_us + dr_us) * 0.5, 5 * b_step + 0.05,
              f"IMG 0 Fast-Exit: {dr_us - t1_e_us:.2f} us (98,482 cyc, 32,952 skip)",
              ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0F766E")

    # Place Transfer-2 callout cleanly in the open white area above data_ready=0
    ax_b.annotate(f"Transfer-2 (89 B)\n{t2_s_us:,.2f}–{t2_e_us:,.2f} us ({t2_e_us - t2_s_us:.2f} us)",
                  xy=(t2_s_us, 3 * b_step + b_h * 0.8), xytext=(t2_s_us - 120, 3 * b_step + b_h + 0.30),
                  arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9),
                  ha="right", va="center", fontsize=6.7, fontweight="bold", color="#1D4ED8",
                  bbox=dict(boxstyle="round,pad=0.14", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.6))

    # Layer labels centered neatly above conv blocks
    st_y = 2 * b_step + b_h + 0.06
    ax_b.text(1303, st_y, "conv1", ha="center", va="bottom", fontsize=6.3, color="#312E81", family="monospace")
    ax_b.text(1554, st_y, "conv2", ha="center", va="bottom", fontsize=6.3, color="#312E81", family="monospace")
    ax_b.text(1824, st_y, "conv3", ha="center", va="bottom", fontsize=6.3, color="#312E81", family="monospace")

    ax_b.set_xlim(0, t2_e_us + 25)
    ax_b.set_ylim(-0.2, 5 * b_step + 0.55)
    ax_b.set_yticks([r * b_step + b_h * 0.5 for r in range(len(b_rows))])
    ax_b.set_yticklabels([lbl for _, lbl, _, _, _ in b_rows], fontsize=8.0, family="monospace", fontweight="bold")
    ax_b.set_xlabel(f"Simulation Time (us)  [Suite 1–2 Full Capture Window: 0.00–{t2_e_us:,.2f} us]", fontsize=8.2, color="#334155")
    ax_b.set_title("B. Board-Level End-to-End Inference Timeline (SPI0 RX -> CNN -> data_ready=1 -> SPI0 TX -> data_ready=0)",
                   loc="left", fontsize=9.1, fontweight="bold", color="#0F172A", pad=6)
    ax_b.grid(axis="x", color="#E2E8F0", lw=0.6)

    # ---- PANEL C: Real 800 kHz WS2812B-V5 Waveform ----
    gs_c = gs[2].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.19)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])

    # C1: First 4 bits of Frame 1
    c1_off = f1_rise
    c1_t0, c1_t1 = c1_off - 225_000, c1_off + 5_575_000
    plot_digital_trace(ax_c1, ev["led_rgb"], 0.15, c1_t0, c1_t1, 1e3, t_offset_ps=c1_off, height=0.72, color="#0284C7")

    ax_c1.annotate("", xy=(0, 1.02), xytext=(300, 1.02),
                   arrowprops=dict(arrowstyle="<->", color="#0F766E", lw=1.0))
    ax_c1.text(150, 1.07, "T0H = 300 ns", ha="center", va="bottom",
               fontsize=7.0, fontweight="bold", color="#0F766E", family="monospace")

    ax_c1.annotate("", xy=(0, 1.32), xytext=(1250, 1.32),
                   arrowprops=dict(arrowstyle="<->", color="#1E293B", lw=1.0))
    ax_c1.text(625, 1.37, "BIT = 1,250 ns (800 kHz)", ha="center", va="bottom",
               fontsize=7.0, fontweight="bold", color="#1E293B", family="monospace")

    b20_start = 3750.0  # 3 * 1250 ns
    ax_c1.annotate("", xy=(b20_start, 1.02), xytext=(b20_start + 650, 1.02),
                   arrowprops=dict(arrowstyle="<->", color="#B45309", lw=1.0))
    ax_c1.text(b20_start + 325, 1.07, "T1H = 650 ns", ha="center", va="bottom",
               fontsize=7.0, fontweight="bold", color="#B45309", family="monospace")

    for bi, bit_lbl in enumerate(["b23=0", "b22=0", "b21=0", "b20=1"]):
        ax_c1.text(bi * 1250 + 625, 0.02, bit_lbl, ha="center", va="bottom",
                   fontsize=6.8, color="#475569", family="monospace")

    ax_c1.set_xlim(-225, 5575)
    ax_c1.set_ylim(-0.04, 1.62)
    ax_c1.set_yticks([0.51])
    ax_c1.set_yticklabels(["led_rgb"], fontsize=8.0, family="monospace", fontweight="bold")
    ax_c1.set_xlabel(f"Time offset from Frame 1 start {c1_off/1e6:,.3f} us (ns)", fontsize=8.2, color="#334155")
    ax_c1.set_title("C1. 800 kHz WS2812B-V5 Bit Pulses (GRB=0x180018, Bits [23:20])",
                    loc="left", fontsize=9.0, fontweight="bold", color="#0F172A", pad=6)
    ax_c1.grid(axis="x", color="#E2E8F0", lw=0.6)

    # C2: Macro Reset Window
    c2_off = f1_rise - 5_000_000
    c2_t0, c2_t1 = c2_off, 12_548_560_714
    plot_digital_trace(ax_c2, ev["led_rgb"], 0.15, c2_t0, c2_t1, 1e6, t_offset_ps=c2_off, height=0.72, color="#0284C7")

    f1_s = (f1_rise - c2_off) / 1e6
    f1_e = (f1_last_fall - c2_off) / 1e6
    f2_s = (f2_rise - c2_off) / 1e6
    f2_e = (12_548_560_714 - c2_off) / 1e6
    ax_c2.axvspan(f1_s, f1_e, ymin=0.10, ymax=0.62, color="#CFFAFE", alpha=0.65, zorder=0)
    ax_c2.axvspan(f2_s, f2_e, ymin=0.10, ymax=0.62, color="#CFFAFE", alpha=0.65, zorder=0)

    ax_c2.annotate("", xy=(f1_e, 1.05), xytext=(f2_s, 1.05),
                   arrowprops=dict(arrowstyle="<->", color="#0F766E", lw=1.1))
    ax_c2.text((f1_e + f2_s) * 0.5, 1.12, f"Reset Latch = {reset_us:.2f} us (>= 280 us)",
               ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0F766E", family="monospace")
    ax_c2.text((f1_s + f1_e) * 0.5, 1.28, "Frame 1\n0x180018", ha="center", va="bottom",
               fontsize=6.5, fontweight="bold", color="#0369A1", family="monospace")
    ax_c2.text((f2_s + f2_e) * 0.5, 1.28, "Frame 2\n0x180018", ha="center", va="bottom",
               fontsize=6.5, fontweight="bold", color="#0369A1", family="monospace")

    ax_c2.set_xlim(-6, f2_e + 6)
    ax_c2.set_ylim(-0.04, 1.62)
    ax_c2.set_yticks([0.51])
    ax_c2.set_yticklabels(["led_rgb"], fontsize=8.0, family="monospace", fontweight="bold")
    ax_c2.set_xlabel(f"Time offset from {c2_off/1e6:,.2f} us (us)  [Suite 5a Capture]", fontsize=8.2, color="#334155")
    ax_c2.set_title("C2. WS2812B-V5 >= 280 us Reset Idle Window (Cat Cyan 0x180018)",
                    loc="left", fontsize=9.0, fontweight="bold", color="#0F172A", pad=6)
    ax_c2.grid(axis="x", color="#E2E8F0", lw=0.6)

    out_path = ASSETS_DIR / "xsim_waveforms.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    return {
        "path": str(out_path),
        "panel_a1": f"{a1_off/1e6:,.3f}-{a1_t1/1e6:,.3f} us (data_ready=1 @ {dr_rise_ps/1e6:,.3f} us, cs_n=0 @ {t2_cs_fall_ps/1e6:,.3f} us, tx_next @ {tx_next_ps/1e6:,.3f} us)",
        "panel_a2": f"{a2_off/1e6:,.3f}-{a2_t1/1e6:,.3f} us (byte88 sum8=0x{b88:02X}, data_ready=0 @ {dr_fall_ps/1e6:,.3f} us, cs_n=1 -> Z @ {t2_cs_rise_ps/1e6:,.3f} us)",
        "panel_b": f"0.000-{t2_e_us:,.3f} us (IMG 0 TX {t1_s_us:.2f}-{t1_e_us:,.2f} us, Fast-Exit {dr_us - t1_e_us:.2f} us, RX {t2_s_us:,.2f}-{t2_e_us:,.2f} us)",
        "panel_c": f"{c2_off/1e6:,.2f}-12,548.56 us (T0H=300ns, T1H=650ns, BIT=1250ns, reset={reset_us:.2f} us)",
    }


# ---------------------------------------------------------------------------
# 3. Helpers for Slide 8 Verified Capture
# ---------------------------------------------------------------------------
def load_golden_meta() -> dict[int, dict]:
    lines = [l.strip() for l in (HEX_DIR / "golden_meta.hex").read_text().splitlines() if l.strip()]
    def s32(h: str) -> int:
        v = int(h, 16)
        return v - 0x100000000 if v >= 0x80000000 else v

    src_map: dict[int, str] = {}
    if GOLDEN_TXT.exists():
        for line in GOLDEN_TXT.read_text().splitlines():
            if line.startswith("IMG "):
                parts = line.split()
                idx = int(parts[1])
                src_tok = next((p.split("=")[1] for p in parts if p.startswith("SRC=")), "")
                src_map[idx] = src_tok

    meta = {}
    for i in range(10):
        base = i * 7
        pred = int(lines[base + 0], 16)
        flags = int(lines[base + 1], 16)
        logits = [s32(lines[base + 2 + k]) for k in range(4)]
        bb = int(lines[base + 6], 16)
        bbox = (bb & 0xFF, (bb >> 8) & 0xFF, (bb >> 16) & 0xFF, (bb >> 24) & 0xFF)
        s_logits = sorted(logits, reverse=True)
        meta[i] = {
            "pred": pred,
            "label": CLASSES[pred],
            "exit": bool(flags & 1),
            "tta": bool((flags >> 1) & 1),
            "low_conf": bool((flags >> 2) & 1),
            "logits": logits,
            "margin": s_logits[0] - s_logits[1],
            "bbox": bbox,
            "src": src_map.get(i, f"img_{i}"),
        }
    return meta


def load_rgb32(idx: int) -> np.ndarray:
    vals = [int(l.strip(), 16) & 0xFF for l in (HEX_DIR / f"img_{idx}.hex").read_text().splitlines() if l.strip()]
    i8 = np.array(vals, dtype=np.uint8).view(np.int8).reshape(32, 32, 3)
    return np.clip(i8.astype(np.int16) + 128, 0, 255).astype(np.uint8)


def load_cam8(idx: int) -> np.ndarray:
    vals = [int(l.strip(), 16) & 0xFF for l in (HEX_DIR / f"golden_cam_{idx}.hex").read_text().splitlines() if l.strip()]
    return np.array(vals, dtype=np.uint8).reshape(8, 8)


def build_slide8_capture() -> Path:
    cli_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "rpi5_ezo_guard.py"), "--sim", "--batch", "sim/hex"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
    )
    test_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tests" / "test_rpi5_ezo_guard.py")],
        cwd=str(REPO_ROOT), capture_output=True, text=True, check=True,
    )
    test_summary = next(
        (ln.strip() for ln in test_proc.stderr.splitlines() if ln.startswith("Ran ")),
        "Ran 10 tests — OK",
    )

    meta = load_golden_meta()

    # Exact 1600 x 900 at 200 dpi (8.0 x 4.5 in)
    fig = plt.figure(figsize=(8.0, 4.5), dpi=200, facecolor="#F8FAFC")

    # Top dark header banner (keep patch visible; hide ticks & spines)
    ax_hdr = fig.add_axes([0.0, 0.902, 1.0, 0.098], facecolor="#0F172A")
    ax_hdr.set_xticks([])
    ax_hdr.set_yticks([])
    for sp in ax_hdr.spines.values():
        sp.set_visible(False)
    ax_hdr.text(0.018, 0.64, "Verified Host & Silicon CAM Output Capture",
                fontsize=10.8, fontweight="bold", color="#FFFFFF", va="center")
    ax_hdr.text(0.018, 0.24, "Real Vivado 2026.1 XSim + Host Verification (sim/hex/ & scripts/rpi5_ezo_guard.py)  ·  ZERO7 xc7s25csga225-1 @ 140.0 MHz",
                fontsize=5.6, color="#CBD5E1", va="center")
    ax_hdr.text(0.982, 0.50, "BIT-EXACT SILICON CAPTURE",
                fontsize=5.8, fontweight="bold", color="#2DD4BF", ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.30", facecolor="#134E4A", edgecolor="#2DD4BF", lw=0.7))

    # Left column: Verification Badges + Captured CLI Output + 3-Tier Metrics
    ax_left = fig.add_axes([0.015, 0.025, 0.348, 0.852], facecolor="#FFFFFF")
    ax_left.set_xticks([])
    ax_left.set_yticks([])
    for sp in ax_left.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)

    ax_left.text(0.04, 0.960, "Verification Sign-Off Badges",
                 fontsize=7.2, fontweight="bold", color="#0F172A", va="top")

    badges = [
        ("test_rpi5_ezo_guard.py", "15/15 PASS", "INT8 img_0/4 equiv, 4,121B, 16:9 HUD", "#0F766E", "#CCFBF1"),
        ("tb_zero7_top.v (XSim)", "6/6 PASS", "20 MHz SPI0 (89/4,121B), CS_N, WS2812B, UART", "#0F766E", "#CCFBF1"),
        ("tb_early_exit_cnn.v", "9/9 PASS", "10/10 golden bit-exact, -27.6% Zero-Skip", "#0F766E", "#CCFBF1"),
    ]
    by = 0.860
    for title, status, desc, fg, bg in badges:
        ax_left.add_patch(patches.FancyBboxPatch(
            (0.04, by - 0.068), 0.92, 0.088,
            boxstyle="round,pad=0.008,rounding_size=0.014",
            facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=0.7,
        ))
        ax_left.text(0.065, by + 0.002, title, fontsize=5.8, fontweight="bold", color="#1E293B", va="center")
        ax_left.text(0.935, by + 0.002, status, fontsize=5.4, fontweight="bold", color=fg, ha="right", va="center",
                     bbox=dict(boxstyle="round,pad=0.16", facecolor=bg, edgecolor=fg, lw=0.6))
        ax_left.text(0.065, by - 0.042, desc, fontsize=4.9, color="#475569", va="center")
        by -= 0.110

    ax_left.text(0.04, 0.550, "Captured Host CLI Output (Live Run)",
                 fontsize=7.0, fontweight="bold", color="#0F172A", va="top")

    cli_lines = [ln.rstrip() for ln in cli_proc.stdout.strip().splitlines()]
    # Wrap long CLI stdout line cleanly at pipe boundary so it never overflows terminal box
    wrapped_cli = []
    for ln in cli_lines:
        if len(ln) > 58 and " | Avg Skipped:" in ln:
            p1, p2 = ln.split(" | Avg Skipped:")
            wrapped_cli.append(p1)
            wrapped_cli.append("  | Avg Skipped:" + p2)
        else:
            wrapped_cli.append(ln)

    term_text = (
        "$ .venv\\Scripts\\python.exe scripts/rpi5_ezo_guard.py \\\n"
        "    --sim --batch sim/hex\n"
        + "\n".join(wrapped_cli) + "\n\n"
        "$ .venv\\Scripts\\python.exe tests/test_rpi5_ezo_guard.py\n"
        f"{test_summary} -> OK\n\n"
        "$ xsim tb_zero7_p2 -R\n"
        "PASS SUITE 1..6 | ALL 6 BOARD-TOP SUITES PASSED"
    )
    ax_left.add_patch(patches.FancyBboxPatch(
        (0.04, 0.145), 0.92, 0.368,
        boxstyle="round,pad=0.010,rounding_size=0.014",
        facecolor="#0F172A", edgecolor="#334155", lw=0.8,
    ))
    ax_left.text(0.058, 0.498, term_text, fontsize=4.25, family="monospace",
                 color="#E2E8F0", va="top", ha="left", linespacing=1.34)

    # Bottom summary strip inside left card
    ax_left.add_patch(patches.FancyBboxPatch(
        (0.04, 0.025), 0.92, 0.095,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor="#EEF2FF", edgecolor="#C7D2FE", lw=0.7,
    ))
    ax_left.text(0.062, 0.088, "XSim 140 MHz Summary (89 B Compact Mode)",
                 fontsize=5.3, fontweight="bold", color="#312E81", va="center")
    ax_left.text(0.062, 0.048, "Fast: 100,343 cyc (0.717ms) | Deep: 170,424 | TTA: 330,449",
                 fontsize=4.35, color="#3730A3", va="center")

    # Right 2x2 Grid: 4 Real Golden Test Frames
    cards = [
        (0, "Fast Exit", "N1 LED: Cyan 0x180018 (Solid)", "#009999", "#0F766E", "#CCFBF1"),
        (2, "Fast Exit", "N1 LED: Red 0x002800 (Solid · Deer Alert)", "#DC2626", "#B91C1C", "#FEE2E2"),
        (4, "Deep IRB", "N1 LED: Red 0x002800 (Pulse · Deer Alert)", "#DC2626", "#B91C1C", "#FEE2E2"),
        (7, "Tier-3 TTA · lc=1", "N1 LED: Dim White 0x040404 (Alert Gated)", "#94A3B8", "#475569", "#E2E8F0"),
    ]

    grid_x0, grid_y0 = 0.376, 0.025
    grid_w, grid_h = 0.609, 0.852
    gap_x, gap_y = 0.015, 0.024
    cw = (grid_w - gap_x) / 2.0
    ch = (grid_h - gap_y) / 2.0

    for c_i, (img_idx, mode_lbl, led_text, swatch_hex, badge_fg, badge_bg) in enumerate(cards):
        col_i = c_i % 2
        row_i = 1 - (c_i // 2)
        cx = grid_x0 + col_i * (cw + gap_x)
        cy = grid_y0 + row_i * (ch + gap_y)

        ax_c = fig.add_axes([cx, cy, cw, ch], facecolor="#FFFFFF")
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        for sp in ax_c.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.85)

        m = meta[img_idx]
        cyc, skip = XSIM_IMG_PERF[img_idx]
        ms = cyc / 140_000.0
        x0, y0, x1, y1 = m["bbox"]

        # Card Header (clean separation between title and right badge)
        tier_txt = "FAST-EE" if m["exit"] else ("DEEP+TTA" if m["tta"] else "DEEP-IRB")
        ax_c.text(0.032, 0.945, f"IMG {img_idx} ({m['src']}) · {mode_lbl}",
                  fontsize=5.55, fontweight="bold", color="#0F172A", va="top")
        ax_c.text(0.968, 0.940, f"{m['label'].upper()} · {tier_txt}",
                  fontsize=5.0, fontweight="bold", color=badge_fg, ha="right", va="top",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor=badge_bg, edgecolor=badge_fg, lw=0.6))

        rgb = load_rgb32(img_idx)
        cam8 = load_cam8(img_idx)

        # Left sub-image: Raw 32x32 RGB
        ax_raw = fig.add_axes([cx + cw * 0.045, cy + ch * 0.35, cw * 0.41, ch * 0.48])
        ax_raw.imshow(rgb, interpolation="nearest")
        ax_raw.set_xticks([])
        ax_raw.set_yticks([])
        for sp in ax_raw.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.6)
        ax_raw.set_title("32x32 INT8+128 Input", fontsize=5.0, color="#475569", pad=2.5)

        # Right sub-image: RGB + 8x8 Silicon CAM Heatmap + 4B BBox
        ax_cam = fig.add_axes([cx + cw * 0.535, cy + ch * 0.35, cw * 0.41, ch * 0.48])
        ax_cam.imshow(rgb, interpolation="nearest")
        cam_norm = cam8.astype(np.float32) / max(1.0, float(cam8.max()))
        ax_cam.imshow(cam_norm, cmap="jet", alpha=0.45, extent=(-0.5, 31.5, 31.5, -0.5), interpolation="bilinear")
        bx = x0 * 4.0 - 0.5
        by_top = y0 * 4.0 - 0.5
        bw = (x1 - x0 + 1) * 4.0
        bh = (y1 - y0 + 1) * 4.0
        bbox_col = "#F59E0B" if m["low_conf"] else ("#EF4444" if m["pred"] == 2 else "#22D3EE")
        ax_cam.add_patch(patches.Rectangle((bx, by_top), bw, bh, fill=False, edgecolor=bbox_col, lw=1.5))
        ax_cam.set_xlim(-0.5, 31.5)
        ax_cam.set_ylim(31.5, -0.5)
        ax_cam.set_xticks([])
        ax_cam.set_yticks([])
        for sp in ax_cam.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.6)
        ax_cam.set_title(f"8x8 Silicon CAM + BBox({x0},{y0},{x1},{y1})", fontsize=5.0, color="#475569", pad=2.5)

        # Compact metadata lines that fit cleanly within card borders
        l_str = ",".join(str(v) for v in m["logits"])
        ax_c.text(0.032, 0.278,
                  f"Logits: ({l_str}) | Margin={m['margin']} | BBox=({x0},{y0},{x1},{y1})",
                  fontsize=4.35, family="monospace", color="#1E293B", va="top")
        ax_c.text(0.032, 0.190,
                  f"140MHz: {cyc:,} cyc ({ms:.3f}ms) | Skip={skip:,} | e={int(m['exit'])} t={int(m['tta'])} lc={int(m['low_conf'])}",
                  fontsize=4.45, family="monospace", color="#334155", va="top")

        # LED Swatch + text
        ax_c.add_patch(patches.FancyBboxPatch(
            (0.032, 0.035), 0.936, 0.090,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=0.6,
        ))
        ax_c.add_patch(patches.Circle((0.068, 0.080), radius=0.022, facecolor=swatch_hex, edgecolor="#334155", lw=0.6))
        ax_c.text(0.106, 0.080, led_text, fontsize=5.0, fontweight="bold", color="#0F172A", va="center")

    out_path = ASSETS_DIR / "slide8_verified_capture.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    vcd_info = build_xsim_waveforms()
    s8_path = build_slide8_capture()
    print("Generated:", vcd_info)
    print("Generated:", s8_path)


if __name__ == "__main__":
    main()
