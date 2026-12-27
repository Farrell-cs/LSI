# Ezo-Guard v4 (Phase 2) — INT8 Anytime Early-Exit CNN FPGA Accelerator

**30th LSI Design Contest in Hokkaido — Class 1 (4-Class `32x32` Image Classification) · Level 3**  
**Primary Target:** Gigafirm ZERO7 (`xc7s25csga225-1` + Raspberry Pi 5 over `20 MHz` SPI0 Mode 0) @ **`140.0 MHz`**  
**Secondary Target:** Digilent Zybo Z7-10 (`xc7z010clg400-1`, PL-only Verilog-2001) @ **`140.0 MHz`**

---

## Highlights

| Metric | ZERO7 (`xc7s25csga225-1`, Post-Route) | Notes / Scope |
| :--- | :---: | :--- |
| **CIFAR-4 Official Test (`4,000` imgs)** | **90.72%** (`54.00%` Fast Exit, `17.08%` TTA) | `+2.10%` vs Phase 1 (`88.62%`); EE `86.33%` · Deep `89.15%` |
| **STL-10 Official Test Split (`3,200` real photos)** | **81.41%** (`42.31%` Fast Exit, `28.66%` TTA) | `+4.79%` vs Phase 1 (`76.62%`); `Dog` **`72.75%`** (`+11.13%`) |
| **Oxford-IIIT Pet Trimap BBox IoU (`3,662` imgs)** | **0.3888 mIoU** (`6.64%` `0xFF` sat @ `CAM_SHIFT=7`) | `3.77x` less `0xFF` saturation vs `cam_shift=5` (`25.06%`); `0.0%` zero-CAM |
| **Core Compute Latency @ `140.0 MHz`** | **0.717 ms** Fast · **1.217 ms** Deep · **2.360 ms** TTA | Avg: **`159,913` cyc (`1.142 ms` / `875 FPS`)** CIFAR-4 (`-6.2%` vs Deep) · **`186,636` cyc (`1.333 ms` / `750 FPS`)** STL-10 (`+9.5%`) |
| **End-to-End I/O Throughput** | **`~415 FPS`** wire-speed @ `20 MHz` SPI0 (`89 B`) | `~265 FPS` @ `10 MHz` SPI0 · `~3.63 FPS` UART `89 B` · `~1.60 FPS` UART Full (`4,121 B`) |
| **Slice LUTs / Registers (FFs)** | **9,253 / 14,600 (63.38%)** / **9,578 / 29,200 (32.80%)** | `8,996` Logic LUTs + `252` LUTRAM + `5` SRL (`0` latches) |
| **DSP48E1 / BRAM36 Tiles** | **32 / 80 (40.00%)** / **42.5 / 45 (94.44%)** | `41 RAMB36 + 3 RAMB18`; `115.28 KB` (`118,048 B`) weights + `1,184` biases |
| **Timing (`140.0 MHz`)** | **WNS `+0.063 ns`** (`141.24 MHz`) · **WHS `+0.029 ns`** · **WPWS `+2.321 ns`** | `0 / 32,508` failing endpoints; active `spi_miso` STA; `4`-lvl WB critical path |
| **DRC, CDC & Method (`xc7s25`)** | **0 DRC** · **0 `REQP-1839/1840`** · **0 `DPIP-1`** | **0** method errors/crit · **0** Unsafe/Unknown CDC (`3` Safe) |
| **SAIF Fanless Power (`xc7s25`)** | **0.391 W** (`0.326` dyn + `0.065` stat, `Tj = 29.7 °C`) | `6,500 us` XSim SAIF (`0 LFM`, `ThetaJA = 12.0 C/W`, `Medium` conf) |
| **Zybo Z7-10 (`xc7z010`, `140 MHz`)** | **9,001 LUTs (51.14%)** · **WNS `+0.014 ns`** (`140.28 MHz`) | **0** DRC / `0` `DPIP-1` · **0.565 W** (`Tj = 31.5 °C`) |

---

## Four v4-Phase2 Architectural Pillars

1. **64-Channel Residual Layer-ISA (`OP_RES_ADD` + `4 KB fm_skip`)**: Executes a `32/64-ch` trunk plus two `64-ch` MobileNetV2 Inverted Residual Blocks (`64->192->64`, `64->256->64`) across `17` ISA PCs (`0..16`) in `115.28 KB` of on-chip BRAM with runtime ISA reload (`0x5A 0xC5`) and pipelined `OP_RES_ADD` (`514` cyc). `mac_array_2px.v` instantiates `32` `DSP48E1` primitives (`DREG/AREG/ADREG/BREG/MREG/PREG`, `4`-cycle pipe, **`0` `DPIP-1`**), packing **two 8-bit weights** into each **25-bit** (`D + A`) pre-adder multiplied by one 8-bit activation (`B`) for `64` INT8 MACs/cycle.
2. **Sparsity-Aware QAT + Zero-Bubble Broadcast Zero-Skip**: Controlled `l1_sparsity = 2e-3` + `ConvNeXt-Tiny` KD + EMA + MixUp/CutMix QAT + pre-registered `line_buffer_4bank.v` lookahead (**`0` `!nz_valid_r` bubbles**) cuts single deep frame `IMG 4` from `233,211` to `168,862` cycles (**`-27.6%` / `64,349` net cyc saved**, `64,487` skipped taps) with live `skipped_cycles` telemetry.
3. **3-Tier Anytime + 2-XOR H-Flip TTA (`PC=3` Skip)**: Easy frames take Fast Exit (`100,343` cyc, `1.70x` EE speedup); hard frames run Deep IRB (`170,424` cyc); ambiguous frames (`margin < 264`) run a horizontally mirrored second pass (`330,449` cyc), skipping discarded `PC=3` `ee_head` execution in 1 cycle and applying `x -> 7 - x` output un-flip plus `low_conf` flagging.
4. **Pipelined Silicon CAM (`cam_shift=7`) + 4B BBox + `N1` WS2812B-V5 LED**: Zero-extra-DSP `64 B` heatmap (`4,420` cyc, `1` ch/cyc) + `4 B` bounding box (`89 B` Compact Mode, `46.3x` smaller than `4,121 B` Full FM). `ws2812b_driver.v` is parameterized for `140.0 MHz` (`300/650/1250 ns` + `300 us` reset) and gates `low_conf` frames to dim white `0x040404`.

---

## Hardware Pinout & Verification Status

- **Updated ZERO7 Pinout (`vivado/zero7_s7.xdc`)**: `ee_enable -> C9` (`rp_gpio25`, moved off `B1` I2C1 SDA), `data_ready -> D8` (`rp_gpio24`), `spi_miso -> A7` (tri-stated `1'bz` when `spi_cs_n=1`).
- **[PENDING PHYSICAL ZERO7 BOARD ARRIVAL]**: Physical verification of `R4` reset polarity (`RST_ACTIVE_LOW = 1` default), `N1` WS2812B-V5 `3.3V` vs `5V` `V_IH`, `20 MHz` SPI0 signal integrity, real USB watt-meter power, and fanless thermal measurement.

---

## Quick Start & Verification

- **Host Unit Tests, Lint & Dry-Run (`15/15` pass)**:
  ```bash
  ruff check scripts/rpi5_ezo_guard.py tests/
  python3 -m unittest -v tests/test_rpi5_ezo_guard.py
  python3 scripts/rpi5_ezo_guard.py --sim
  python3 scripts/rpi5_ezo_guard.py --sim --batch sim/hex
  ```
- **Raspberry Pi 5 ZERO7 SPI0 Host**:
  ```bash
  python3 scripts/rpi5_ezo_guard.py --spi --compact --batch sim/hex --ready-gpio 24
  python3 scripts/rpi5_ezo_guard.py --spi --compact --camera
  ```
- **Vivado XSim (`9/9` core + `6/6` board-top)**:
  - Core golden suite: `sim/tb_early_exit_cnn.v` (`9/9` 100% bit-exact, `-L unisims_ver`, `glbl.v`)
  - Board-top suite: `sim/tb_zero7_top.v` (`6/6` pass: high-Z MISO, `20 MHz` SPI0 `89 B` & `4,121 B`, `CS_N` abort recovery, `data_ready`, WS2812B-V5 + `low_conf`, `CLKS_PER_BIT=1215` UART)
- **WebSerial X-Ray Dashboard**: Serve `dashboard/` over HTTP and open `dashboard/index.html` in Chrome/Edge.
- **Presentation & Report**:
  - 10-slide web deck: `slides/index.html`
  - 10-slide PowerPoint: `docs/LSI_Contest_EarlyExit_CNN.pptx` and `submission/LSI_Contest_EarlyExit_CNN.pptx` (built via `docs/build_academic_pptx.js`)
  - Guide & 10-min oral playbook: `docs/ARCHITECTURE_GUIDE.md`
  - Final contest report, Vivado reports & bitstream bundle: `submission/`
