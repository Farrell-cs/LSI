# Technical Handoff — v3 Programmable Layer-ISA Early-Exit CNN (Spartan-7 ZERO7 / Zybo Z7-10)

This document is the single source of truth for the v3 30th LSI Design Contest in Hokkaido FPGA accelerator (`C:\Users\farre\Documents\S1\Projects\CNN`).

## 1. System Summary

- **Primary target**: Gigafirm ZERO7 (`xc7s25csga225-1`, `rtl/zero7_top.v`, `vivado/zero7_s7.xdc`, `B13` 20 MHz -> `MMCME2_BASE` -> **`100.0 MHz`**).
- **Prototype target**: Digilent Zybo Z7-10 (`xc7z010clg400-1`, `rtl/zybo_top.v`, `vivado/zybo_z7_10.xdc`, `K17` 125 MHz -> `MMCME2_BASE` -> **`100.0 MHz`**).
- **Architecture**: 100% PL-only Verilog-2001, `16 x 64-bit` programmable Layer-ISA (`CONV3X3`, `DW3X3`, `PW1X1`, `GAP_FC`, `BRANCH_EE`, `HALT`), 8-layer Hybrid Dense + DSConv model (`47.25 KB` conv weights), 2-pixel shared-weight WP486 Dual-INT8 SIMD (`64 INT8 MACs/cyc` in `32 DSP48E1`), 4-lane 2-stage pipelined write-back (`623 LUTs`, `-72.4%` vs v2), 4-bank 64-bit streaming line buffer with registered non-zero bitmask zero-skipping, unified `8x8x32` CAM, and 20 MHz SPI0 / 115,200 bps UART (`CLKS_PER_BIT=868`).

## 2. Verified v3 Metrics

### 2.1 ML Accuracy (Public Datasets Only, Zero Test Leakage)

| Dataset | Images | EE-Only | Deep-Only | Combined (`THR=34`) | EE Rate | EE-Taken Acc | Per-Class (`cat/dog/deer/horse`) |
|---|---:|---:|---:|---:|---:|---:|---|
| CIFAR-4 Official Test | 4,000 | 82.75% | 87.22% | **87.12%** (-0.10%) | **52.62%** | 97.20% | `81.30% / 85.00% / 90.80% / 91.40%` |
| STL-10 Official Test (`32x32`) | 3,200 | 72.59% | 75.91% | **75.91%** (0.00%) | **43.72%** | 90.71% | `73.00% / 63.25% / 85.12% / 82.25%` |

Note: A ResNet-18 teacher-student KD ablation (`python/train_kd_v3.py`, teacher val `95.00%` CIFAR-4 / `85.50%` STL-10) hit `88.28%` Deep / `87.98%` Comb on CIFAR-4 (`61.20%` EE) and `75.53%` Deep / `75.38%` Comb on STL-10; Run 2 `.hex` exports were kept for best real-photo STL-10 accuracy.

### 2.2 XSim 7-Suite Verification (`sim/tb_early_exit_cnn.v`)

- **Suite 1 (10 golden images, 5 CIFAR-4 + 5 STL-10)**: `10/10` bit-exact (`2,048/2,048` FM bytes, `2,065 B` checksum). Avg Fast Exit **`59,057` cyc (`0.591 ms` / `1,693 FPS`)**, Avg Deep **`84,914` cyc (`0.849 ms` / `1,178 FPS`)**, sample-avg EE speedup **`1.44x`**, CIFAR-4 avg @ `THR=34`: **`71,308` cyc (`0.713 ms` / `1,402 FPS`)**.
- **Suite 2 (Zero-skip OFF -> ON, `IMG 5`)**: `115,096 -> 88,710` cyc (**`-22.9%` / `26,386` cyc saved**), bit-exact.
- **Suite 3 (20 MHz SPI0 E2E)**: `3,072 B` MOSI -> `2,065 B` MISO, bit-exact.
- **Suite 4 (115,200 bps UART E2E)**: `3,072 B` RX -> `2,065 B` TX, bit-exact.
- **Suite 5 (Runtime `0x5A 0xB5` thr)**: `+32767` forced `IMG 0` Deep; `0` forced `IMG 5` Fast Exit.
- **Suite 6 (`!busy` guard)**: `0/16` `img_bram` bytes corrupted mid-inference.
- **Suite 7 (Dynamic `0x5A 0xC5` ISA reload)**: Reprogrammed `PC=4` to `OP_HALT` over SPI0; `IMG 5` halted in `62,331` cyc.

### 2.3 Post-Route Vivado 2026.1 Signoff (Unified `100.0 MHz`, 0 DRC Errors, 0 Bitgen Warnings)

| Metric | ZERO7 Spartan-7 (`xc7s25csga225-1`) | Zybo Z7-10 (`xc7z010clg400-1`) |
|---|---:|---:|
| Clock (`MMCME2_BASE`) | `100.0 MHz` (`B13` `20 MHz * 50 / 10`) | `100.0 MHz` (`K17` `125 MHz * 8 / 10`) |
| Slice LUTs | `6,790 / 14,600` (`46.51%`, `140` LUTRAM) | `6,776 / 17,600` (`38.50%`, `140` LUTRAM) |
| `u_wb` LUTs | `623` (`-72.4%` vs v2's `2,254`) | `622` |
| Slice Registers (FF) | `7,107 / 29,200` (`24.34%`) | `7,090 / 35,200` (`20.14%`) |
| DSP48E1 | `32 / 80` (`40.00%`, `64 MACs/cyc` WP486) | `32 / 80` (`40.00%`) |
| Block RAM (`RAMB36` eq.) | `22 / 45` (`48.89%`: `21` RAMB36 + `2` RAMB18) | `22 / 60` (`36.67%`: `21` RAMB36 + `2` RAMB18) |
| Post-Route Timing | `WNS +0.338 ns`, `TNS 0.000 ns` (`0/24,382`), `Fmax 103.5 MHz`, `WHS +0.030 ns` | `WNS +0.258 ns`, `TNS 0.000 ns` (`0/24,333`), `Fmax 102.6 MHz`, `WHS +0.020 ns` |
| Vector-Less Power | `0.347 W` (`0.285` dyn + `0.063` stat, `26.3 C`) | `0.378 W` (`0.280` dyn + `0.097` stat, `29.4 C`) |
| Bitstream | `vivado/zero7_top_xc7s25.bit` (`1,242,004 B`) | `vivado/fpga_board_top_zybo_z7.bit` (`2,083,939 B`) |

Per-module hierarchy (`vivado/util_hier_xc7s25csga225.rpt`): `u_cnn` (`162` LUT, `44` LUTRAM, `361` FF, `19` RAMB36, `2` RAMB18), `u_conv` (`813` LUT, `834` FF), `u_lb` (`465` LUT, `96` LUTRAM, `2` RAMB36), `u_mac` (`3,332` LUT, `4,362` FF, `32` DSP), `u_wb` (`623` LUT, `376` FF), `u_head` (`1,001` LUT, `1,007` FF), `u_streamer` (`268` LUT, `85` FF), `u_spi_slave` (`63` LUT, `36` FF), `u_uart_rx` (`60` LUT, `40` FF).

## 3. 64-Bit Layer-ISA & Active Program (`sim/hex/prog_mem.hex`)

Bit fields: `[63:60] opcode (0=HALT,1=CONV3X3,2=DW3X3,3=PW1X1,4=GAP_FC,5=BRANCH_EE)`, `[59:58] src_sel`, `[57] dst_sel`, `[56] pool_en`, `[55:50] in_w`, `[49:44] in_h`, `[43:36] in_ch`, `[35:28] out_ch`, `[27:23] shift`, `[22:11] w_base`, `[10:1] b_base / target_pc[4:1]`, `[0] relu_en`.

Active slots: `PC=0` `CONV3X3 3->32+P`, `PC=1` `CONV3X3 32->32+P`, `PC=2` `CONV3X3 32->32`, `PC=3` `GAP_FC EE`, `PC=4` `BRANCH_EE -> 11`, `PC=5` `CONV3X3 32->64`, `PC=6` `DW3X3 64`, `PC=7` `PW1X1 64->96`, `PC=8` `DW3X3 96`, `PC=9` `PW1X1 96->32`, `PC=10` `GAP_FC Deep`, `PC=11..15` `HALT`. Total weights: `1,512 x 256b = 48,384 B` + `256 B` FC = **`48,640 B`**.

## 4. Dual-Transport Protocol (SPI0 20 MHz Mode 0 & UART 115,200 bps 8N1)

- `0x5A 0xA5` + `3,072 B`: Load `32x32x3` signed INT8 image & auto-start (`!busy` guarded).
- `0x5A 0xB5 <lo> <hi>`: Update signed INT16 LE Early-Exit threshold (`0` = Fast, `32767` = Deep).
- `0x5A 0xC5 <idx> <8B LE>`: Reload `prog_mem[idx[3:0]]` live (`!busy` guarded).
- `0x5A 0xD5 <flags>`: `bit[0] = zero_skip_en` (default `1`).
- TX packet (`2,065 B`): `0xAA 0x55` + `pred(u8)` + `exit(u8)` + `cycles(u32 LE)` + `4x logit(i16 LE)` + `2,048 B` `8x8x32` FM + `sum8`.

ZERO7 pins (`vivado/zero7_s7.xdc`): `B13` `20 MHz`, `A8` `SCLK`, `D9` `CS_N`, `A6` `MOSI`, `A7` `MISO`, `B6` `UART_RX`, `C7` `UART_TX`, `R4` `RST_N`, `B1` `EE_EN`, `R3/R2` `LED_PRED`, `B10` `LED_EXIT`, `N1` `LED_BUSY`.

## 5. Build, Sim & Run Commands

```powershell
xvlog rtl/*.v sim/tb_early_exit_cnn.v; xelab tb_early_exit_cnn -s tb_sim; xsim tb_sim -R
vivado -mode batch -source vivado/synth_spartan7.tcl
vivado -mode batch -source vivado/impl_zybo_z7.tcl
.\scripts\start_demo.ps1 -Program
```

## 6. Sync Status & Remaining Item

- All v3 deliverables (`dashboard/`, `diagrams/`, `docs/`, `slides/`, `submission/`, `HANDOFF.md`, `README.md`) are synced to the verified v3 `100.0 MHz` metrics above and committed on `main`.
- Remaining hardware step for v3: physical RPi 5 SPI0 bring-up on the ZERO7 board once connected.

## 7. Planned v4 Upgrade ("Ezo-Guard" 4-Pillar Spec — Pending Review & Verification)

Full rationale, beginner explanations, and study links are in `docs/V4_STUDY_AND_DESIGN.md`. Committed `main` remains on verified v3 until v4 passes full XSim + dual-board `100.0 MHz` Vivado signoff.

- **Pillar 1 — Residual Layer-ISA (`OP_RES_ADD` + 2 KB `fm_skip` + Signed Linear `PW1x1`)**: Expand `prog_mem` to `32 x 64-bit` (`pc[4:0]`), fix `!relu_en` in `wb_postproc_8.v` to signed `>>>` + `[-128..127]` clamp, and add `OP_RES_ADD = 6` (`ir[0]=0`: save `8x8x32` skip to 2 KB `fm_skip` / `1 RAMB36E1`; `ir[0]=1`: `ReLU(fm_skip_u7 + fm_src_s8)` clamped `[0..127]`, QAT scale-matched `act_scale(proj) == act_scale(skip)`, 256 cyc, 0 DSP) for MobileNetV2 Inverted Residual Blocks (`<= 43 KB` weights).
- **Pillar 2 — Sparsity-Aware QAT + Live `skipped_cycles`**: L1 activation penalty targets `75–85%` ReLU zeros (driving existing Zero-Skip from `-22.9%` to `-35..48%` at 0 extra LUTs); expose `skipped_cycles[31:0]` in TX packet header `[8..11]`.
- **Pillar 3 — 3-Tier Anytime Confidence (2-XOR H-Flip TTA)**: Fast Exit -> Deep IRB -> selective horizontal-flip pass (`col_eff = 31 - col` on `img_bram`, averaging Pass-0 + Pass-1 logits) when `tta_en` is set and deep margin `< DEF_TTA_THR`, plus `low_conf` header warning bit (never overrides 4-class predictions).
- **Pillar 4 — On-Chip Silicon CAM + 4B BBox (`89 B` Compact Mode) + ZERO7 `N1` WS2812B Fix**: Compute `8x8` uint8 CAM (`64 B`) + `(x0, y0, x1, y1)` BBox inside `early_exit_head.v` (+1 DSP -> `33/80`), add `89 B` Compact Mode vs `2,073 B` Full FM Mode via `0x5A 0xD5` (`bit[0]=zero_skip_en`, `bit[1]=tta_en`, `bit[2]=compact_cam_en`), and replace plain GPIO on ZERO7 pin `N1` with an 800 kHz `ws2812b_driver.v` (`Red`=Deer, `Amber`=Horse, `Cyan`=Cat, `Blue`=Dog).
- **Explicitly cut from v4**: `XADC` thermal throttling, `BUFGCE` clock-splitting (preserves tight `WHS`), Dual-Brain (`+12 BRAM`), Mixed INT4, and 16-bit MISR.
- **Projected v4 XC7S25 targets**: `~7,350 LUTs (50%)`, `33/80 DSP (41%)`, `23/45 BRAM (51%)`, `100.0 MHz`, CIFAR-4 `~89–91%`, STL-10 `~79–82%`.
