# Ezo-Guard v4 (Phase 2): Architecture Guide & Contest Oral Playbook

Ezo-Guard v4 (Phase 2) is a 100% programmable-logic (PL-only) INT8 Convolutional Neural Network (CNN) accelerator built for the **30th LSI Design Contest in Hokkaido — Class 1 (Image Classification: 4 classes `cat`/`dog`/`deer`/`horse`, `32x32` input), Level 3** (`XC7S25CSGA225-1` synthesis required). It targets the Gigafirm ZERO7 (`xc7s25csga225-1` + Raspberry Pi 5 over `20 MHz` SPI0 Mode 0) and maintains a parameterized PL-only secondary target on Zybo Z7-10 (`xc7z010clg400-1`), both running at **`140.0 MHz`**.

---

## 1. Plain-English System Overview

Think of the accelerator as a three-lane wildlife checkpoint with an on-chip spotlight:
- **Tier-1 Express Lane (Fast Exit)**: After 3 shared convolutions (`PC 0..4`, widening `conv2`/`conv3` to `64` channels), `early_exit_head.v` checks the gap (`margin = top1 - top2`) between the highest two class scores. If `margin >= 68`, execution stops immediately in **`100,343` cycles (`0.717 ms` / `1,395 FPS` core)**.
- **Tier-2 Deep Lane (64-ch MobileNetV2 IRB)**: Harder photos continue through two `64`-channel MobileNetV2 Inverted Residual Blocks (`64->192->64` and `64->256->64`, `PC 5..15`) using pipelined `OP_RES_ADD` (`514` cycles) and a dedicated `4 KB` `fm_skip` BRAM, finishing in **`170,424` cycles (`1.217 ms` / `822 FPS` core, `1.70x` EE speedup)**.
- **Tier-3 Second-Look Lane (2-XOR H-Flip TTA)**: If the deep margin is below `264`, the hardware mirrors the input image left-to-right using 5 inverters (`col_eff = 31 - col`), runs a second pass skipping discarded `PC=3` `ee_head` execution in 1 cycle (`tta_pass=1`), averages both logit sets `(p0 + p1) >>> 1`, sets `low_conf` if uncertainty persists, and un-flips the `8x8` output coordinates (`x -> 7 - x`) in **`330,449` cycles (`2.360 ms` / `424 FPS` core)**.
- **On-Chip Spotlight (Pipelined Silicon CAM + 4B BBox + LED)**: After `OP_HALT` (`PC 16`), `early_exit_head.v` computes an `8x8` Class Activation Map (`64 B`, 1 ch/cycle, `4,420` cycles, using `cam_shift = 7` to cut `0xFF` pixel saturation from `25.06%` to `6.64%`) and a `4 B` half-max bounding box with zero extra DSPs, streams `89 B` Compact or `4,121 B` Full (`8x8x64`) packets, and drives ZERO7's `N1` WS2812B-V5 LED (`low_conf` gates the LED to dim white `0x040404` so uncertain scenes never flash a false Red Deer alert).

---

## 2. Verified Implementation Metrics & Hardware Status

### 2.1 Accuracy, Ablations, BBox IoU & Latency

Thresholds (`DEF_EE_THR = 68`, `DEF_TTA_THR = 264`) were tuned strictly on validation splits (`1,000` CIFAR-4 val, `200` STL-10 val) using `ev_vcf`/`ev_vsf` validation H-flip evaluations. Training used `19,000` CIFAR-4 train images, `1,800` STL-10 train images, `3,680` Oxford-IIIT Pet trainval images, MixUp/CutMix + anti-aliased `64->32` crops, and a fine-tuned **`ConvNeXt-Tiny`** teacher (`98.20%` Val CIFAR-4 / `95.50%` Val STL-10) with Stage 3 QAT KD and EMA (`python/train_export.py`, `sim/hex/model_meta.json`).

Controlled ablations:
- **ECA (`k=3`) Gate**: `without-ECA` (`89.78%` CIFAR-4 / `80.00%` STL-10) beat `with-ECA` (`89.60%` / `79.78%`), so `OP_ECA` was omitted per the `>= +0.5%` accuracy gate.
- **`l1_sparsity` Sweep (`0.0, 2e-3, 5e-3, 1e-2`)**: `2e-3` was selected, maintaining `37.6%–73.9%` (CIFAR-4) and `35.5%–73.2%` (STL-10) ReLU sparsity.

| Metric | Verified Phase 2 Value | Notes |
| :--- | :--- | :--- |
| **CIFAR-4 Official Test (`4,000` imgs)** | **90.72%** (`+2.10%` vs Phase 1 `88.62%`) | `54.00%` Fast Exit (`98.24%` EE-taken acc), `17.08%` TTA; EE-only `86.33%` · Deep-only `89.15%`; class `[84.50, 90.10, 93.10, 95.20]%` |
| **STL-10 Official Test Split (`3,200` real photos)** | **81.41%** (`+4.79%` vs Phase 1 `76.62%`) | `42.31%` Fast Exit (`95.49%` EE-taken acc), `28.66%` TTA; EE-only `76.75%` · Deep-only `79.66%`; class `[77.25, 72.75, 89.25, 86.38]%` (`Dog +11.13%`) |
| **Oxford-IIIT Pet Trimap BBox IoU (`3,662` imgs)** | `cam_shift=7` (`delta=2`): `0.3888` fg mIoU (`28.75%` `>=0.5`), **`6.64%` `0xFF` sat** (`59.80%` imgs) | vs `cam_shift=5`: `0.5871` mIoU (`25.06%` `0xFF` sat, `99.89%` imgs) & `cam_shift=6`: `0.4869` (`15.16%` sat); `0.0%` zero-CAM, `86.13%` Pet cls acc |
| **Core Latency @ `140.0 MHz`** | Fast **`0.717 ms`** (`100,343` cyc) · Deep **`1.217 ms`** (`170,424` cyc) · TTA **`2.360 ms`** (`330,449` cyc) | Measured in `tb_early_exit_cnn.v` (`9/9` suites bit-exact); `1.70x` EE speedup |
| **3-Tier Weighted Avg (CIFAR-4)** | **`159,913` cyc (`1.142 ms` / `875 FPS` core)** | `6.2%` faster and `+1.57%` more accurate than Deep-only (`170,424` cyc) |
| **3-Tier Weighted Avg (STL-10)** | **`186,636` cyc (`1.333 ms` / `750 FPS` core)** | **`9.5%` slower** than Deep-only due to `28.66%` TTA rate, `+1.75%` accuracy |
| **End-to-End I/O Throughput** | **`~415 FPS`** wire-speed @ `20 MHz` SPI0 (`89 B`) · **`~265 FPS`** @ `10 MHz` SPI0 (`89 B`) | `~504 FPS` Fast Exit / `~384 FPS` STL-10 avg @ `20 MHz` SPI0; UART `115,200 bps`: **`~3.63 FPS`** (`89 B`) · **`~1.60 FPS`** (`4,121 B`) |
| **Zero-Skip Savings (`IMG 4`)** | `233,211 -> 168,862` cyc (**`-27.6%`** / `64,349` net cyc saved, `64,487` skipped taps) | Single deep frame `IMG 4`; **`0` `!nz_valid_r` bubbles** via pre-registered lookahead |
| **Weight & Bias Footprint** | **`115.28 KB`** (`118,048 B`: `3,673 x 256-bit` conv = `114.78 KB` + `512 B` FC) + `1,184` biases | 100% on-chip BRAM (`0` external DRAM) |

### 2.2 Vivado 2026.1 Implementation & XSim Verification

| Target | Key Verified Numbers | Status & Caveats |
| :--- | :--- | :--- |
| **ZERO7 (`xc7s25csga225-1`, `zero7_top` @ `140.0 MHz`)** | **`9,253 / 14,600` LUTs (`63.38%`: `8,996` Logic, `252` LUTRAM, `5` SRL)** · **`9,578 / 29,200` FFs (`32.80%`)** · **`42.5/45` BRAM36 (`94.44%`: `41 RAMB36 + 3 RAMB18`)** · **`32/80` DSP48E1 (`40.00%`)** | **Post-Route Rebuilt**; `WNS = +0.063 ns` (**`Fmax = 141.24 MHz`**), `WHS = +0.029 ns`, `WPWS = +2.321 ns`, `0 / 32,508` failing endpoints; active `spi_miso` STA; critical path is 4-level (`6.876 ns`) `fm_a_bram_reg_1 -> u_wb/dst_wr_data_reg[26]` |
| **ZERO7 DRC, Method & CDC** | **`0` DRC Errors** · **`0` `REQP-1839/1840`** · **`0` `DPIP-1`** | **`0` methodology errors/critical warnings** (`62` info/warning); **`0` Unsafe / `0` Unknown CDC** (`3` Safe, `1` `No ASYNC_REG`) |
| **ZERO7 SAIF Fanless Power** | **`0.391 W`** (`0.326 W` dyn + `0.065 W` stat, **`Tj = 29.7 °C`**) | `6,500 us` XSim `tb_zero7_top` SAIF (`5,533/29,513` nets), fanless `0 LFM`, `heatsink=none`, `ThetaJA = 12.0 C/W`, `Medium` conf; real USB watt-meter **`[PENDING PHYSICAL ZERO7 BOARD ARRIVAL]`** |
| **ZERO7 Pinout & Board Checks** | `ee_enable -> C9` (`rp_gpio25`, moved off `B1` I2C1 SDA) · `data_ready -> D8` (`rp_gpio24`) · `spi_miso -> A7` (tri-state when `spi_cs_n=1`) | `R4` (`RST_ACTIVE_LOW = 1` default) and `N1` WS2812B-V5 (`T0H=300 ns`, `T1H=650 ns`, `BIT=1250 ns`, `RST=300 us`, `16-bit` `cyc_cnt`; `3.3V` vs `5V` `V_IH`) **`[PENDING PHYSICAL ZERO7 BOARD ARRIVAL]`** |
| **Zybo Z7-10 (`xc7z010clg400-1`, `zybo_top` @ `140.0 MHz`)** | **`9,001 / 17,600` LUTs (`51.14%`)** · **`9,490 / 35,200` FFs (`26.96%`)** · **`42.5/60` BRAM36 (`70.83%`)** · **`32/80` DSP (`40.00%`)** | Rebuilt via `-generic`; **`WNS = +0.014 ns` (`140.28 MHz` Fmax)**, `WHS = +0.029 ns`, `WPWS = +2.000 ns`, `0 / 32,308` failing; `0` DRC (`ZPS7-1` only), `0` `DPIP-1`, **`0.565 W`** (`Tj = 31.5 °C`, `Medium` conf) |
| **XSim & Host Regression** | `tb_early_exit_cnn.v`: **`9/9` suites 100% bit-exact** · `tb_zero7_top.v`: **`6/6` suites 100% pass** · `test_rpi5_ezo_guard.py`: **`15/15` pass** | Covers `0` `!nz_valid_r` bubbles, `514`-cyc `OP_RES_ADD`, `tta_pass=1` `PC=3` skip, `4,420`-cyc CAM, `1'bz` MISO, `20 MHz` SPI0 Compact (`89 B`) & Full (`4,121 B`), `CS_N` abort, WS2812B-V5 + `low_conf`, `CLKS_PER_BIT=1215` UART |

---

## 3. 10-Minute Contest Presentation & 5-Minute Q&A Playbook

This playbook maps directly to the 10-slide presentation deck (`docs/LSI_Contest_EarlyExit_CNN.pptx` / `submission/LSI_Contest_EarlyExit_CNN.pptx`).

### 3.1 10-Minute Presentation Script (10 Slides)

- **Slide 1 — Title & Contest Scope (0:00 – 0:45)**: "Hello judges. We are presenting Ezo-Guard v4 Phase 2 for Class 1 Image Classification at Level 3, targeting the Gigafirm ZERO7 Spartan-7 `xc7s25csga225-1` at `140.0 MHz`. Our goal is real-time 4-class wildlife classification (`cat`, `dog`, `deer`, `horse`) using 100% programmable logic with zero external DRAM."
- **Slide 2 — Problem & 3-Tier Anytime Concept (0:45 – 1:45)**: "Small edge FPGAs face a tight tradeoff: shallow CNNs miss cluttered wildlife scenes, while deep models waste cycles on easy frames. Ezo-Guard v4 solves this with a 3-tier anytime pipeline: easy photos exit early in `0.717 ms` (`1,395 FPS`), harder scenes run two 64-channel MobileNetV2 residual blocks in `1.217 ms`, and near-ties trigger a hardware horizontal-flip second look in `2.360 ms`."
- **Slide 3 — Hardware Architecture & 64-Ch Residual Layer-ISA (1:45 – 3:00)**: "Every layer runs from a 32-entry, 64-bit Residual Layer-ISA inside `prog_mem`. In Phase 2, we scaled `conv2`, `conv3`, and both MobileNetV2 Inverted Residual Blocks to 64 channels (`64->192->64` and `64->256->64`), fitting `115.28 KB` of INT8 weights and `1,184` biases inside `42.5/45` BRAM36 tiles. We ran a controlled ECA (`k=3`) ablation and omitted `OP_ECA` cleanly when `without-ECA` outperformed `with-ECA` (`89.78%` vs `89.60%`)."
- **Slide 4 — RTL Pipelining, DSP48E1 Primitives & Host Interface (3:00 – 4:00)**: "To lift Fmax from `100.57 MHz` to `141.24 MHz`, we pipelined the old 18-level FC/CAM rounding path in `early_exit_head.v`, instantiated `32` `DSP48E1` primitives with full `DREG/AREG/ADREG/BREG/MREG/PREG` pipelining in `mac_array_2px.v` (`0` `DPIP-1` warnings), and upgraded `wb_postproc_8.v` to a 6-stage pipe with signed MaxPool and 5-bit shifts. `spi_slave.v` runs `20 MHz` SPI0 Mode 0 with `bit_cnt==6` prefetch, tri-stated `A7` MISO, `D8` `data_ready`, and `CS_N` abort recovery."
- **Slide 5 — Sparsity-Aware QAT & Zero-Bubble Broadcast Zero-Skip (4:00 – 5:00)**: "After ablating `l1_sparsity` across `{0.0, 2e-3, 5e-3, 1e-2}`, we selected `2e-3` to keep `37.6%–73.9%` activation sparsity without hurting accuracy. By replacing Phase 1's 1-cycle `!nz_valid_r` stall with pre-registered lookahead in `conv_layer_ctrl.v` (`0` bubbles), pipelining `OP_RES_ADD` (`514` cycles), and skipping `PC=3` `ee_head` on `tta_pass=1`, single deep frame `IMG 4` drops from `233,211` to `168,862` cycles (`-27.6%`, `64,349` net cycles saved), with `9/9` core + `6/6` board-top XSim passing bit-exact."
- **Slide 6 — Accuracy, Pareto Curve & Honest Latency (5:00 – 6:15)**: "Using a fine-tuned `ConvNeXt-Tiny` teacher (`98.20%` Val CIFAR-4 / `95.50%` Val STL-10) with Stage 3 QAT KD, EMA, MixUp/CutMix, and validation-tuned thresholds (`EE_THR=68`, `TTA_THR=264`), Ezo-Guard v4 reaches `90.72%` on CIFAR-4 (`4,000` images, `159,913` avg cycles / `1.142 ms` / `875 FPS` core, `-6.2%` faster than Deep-only) and `81.41%` on the STL-10 official test split (`3,200` real photos, `Dog` up `+11.13%` to `72.75%`, `186,636` avg cycles / `1.333 ms`, `+9.5%` vs Deep-only due to `28.66%` TTA)."
- **Slide 7 — Dual-Board `140.0 MHz` Implementation & SAIF Fanless Power (6:15 – 7:30)**: "Post-route Vivado 2026.1 results on `xc7s25csga225-1` at `140.0 MHz` use `9,253` LUTs (`63.38%`), `9,578` FFs (`32.80%`), `42.5/45` BRAM36 (`94.44%`), and `32` DSP48E1 (`40.00%`). Timing closes at `WNS = +0.063 ns` (`Fmax = 141.24 MHz`), `WHS = +0.029 ns`, `0` DRC, `0` `DPIP-1`, `0` methodology errors, and `0` Unsafe/Unknown CDC. Using `6,500 us` XSim SAIF switching under fanless ZERO7 conditions (`0 LFM`, no heatsink), total power is `0.391 W` (`Tj = 29.7 °C`, `Medium` confidence). Our secondary Zybo Z7-10 target also closes `140.0 MHz` (`WNS = +0.014 ns` / `140.28 MHz`, `9,001` LUTs `51.14%`, `0.565 W`)."
- **Slide 8 — On-Chip Silicon CAM (`cam_shift=7`), BBox IoU & WS2812B-V5 Output (7:30 – 8:30)**: "In `early_exit_head.v`, pipelining CAM to `1` ch/cycle cuts runtime to `4,420` cycles (`0` extra DSPs). Setting `cam_shift=7` (`FC_SHIFT + 2`) reduces `0xFF` pixel saturation `3.77x` from `25.06%` to `6.64%` on `3,662` held-out Oxford-IIIT Pet trimaps (`0.3888` fg mIoU, `0.0%` zero-CAM, `86.13%` Pet acc). Compact `89 B` packets (`46.3x` smaller than `4,121 B` Full FM) reach `~415 FPS` wire-speed over `20 MHz` SPI0 (`~3.63 FPS` UART `89 B`, `~1.60 FPS` UART `4,121 B`), and `ws2812b_driver.v` gates `low_conf` frames to dim white `0x040404`."
- **Slide 9 — Host Integration & Verification Coverage (8:30 – 9:20)**: "Our Python host (`scripts/rpi5_ezo_guard.py`) matches `train_export.py` INT8 `(b - 128) & 0xFF` quantization byte-for-byte with `15/15` passing unit tests (`tests/test_rpi5_ezo_guard.py`) and zero `ruff` warnings. In XSim, `tb_early_exit_cnn.v` passes `9/9` suites bit-exact and `tb_zero7_top.v` passes `6/6` board-top suites. Physical `R4` reset polarity, `N1` `3.3V` vs `5V` `V_IH`, and real bench watt-meter checks remain queued for ZERO7 board arrival."
- **Slide 10 — Summary & Contest Readiness (9:20 – 10:00)**: "In summary, Ezo-Guard v4 Phase 2 closes `140.0 MHz` (`141.24 MHz` Fmax) on Spartan-7 ZERO7 (`0.391 W` fanless SAIF) and `140.28 MHz` on Zybo Z7-10 with `0` DRC errors, `0` `DPIP-1` warnings, `90.72%` CIFAR-4 / `81.41%` STL-10 accuracy, and `9/9 + 6/6 + 15/15` end-to-end verification. Thank you, and we welcome your questions."

### 3.2 5-Minute Judge Q&A Prep (Top 10 Questions)

1. **Why is 3-Tier Anytime faster than Deep-only on CIFAR-4 (`-6.2%`), yet slower on STL-10 (`+9.5%`)?**  
   On CIFAR-4, `54.00%` of images exit early at `100,343` cycles, offsetting the `17.08%` TTA frames (`330,449` cycles) for a `159,913`-cycle average (`1.142 ms` vs `170,424` Deep-only). On harder STL-10 photos, `42.31%` exit fast while `28.66%` invoke TTA, raising the average to `186,636` cycles (`1.333 ms`) in exchange for `+1.75%` higher accuracy (`81.41%` vs `79.66%`).
2. **How do you implement `64`-ch MobileNetV2 residual additions without extra DSPs?**  
   During QAT, projection output scale is locked to match the skip tensor scale (`act_scale(proj) == act_scale(skip)`). Pipelined `OP_RES_ADD` streams `fm_skip_u7 + fm_src_s8` at `1` word/cycle (`514` cycles for `512` words) and clamps ReLU `[0..127]` using plain LUT adders with zero multipliers.
3. **Why did you omit `OP_ECA` channel attention from the final Phase 2 model?**  
   We ran a controlled ablation (`with ECA k=3` vs `without ECA`) under identical training recipes. Because `without-ECA` (`89.78%` CIFAR-4 / `80.00%` STL-10) outperformed `with-ECA` (`89.60%` / `79.78%`), we omitted `OP_ECA` per our `>= +0.5%` gain gate, saving LUTs and BRAM36 headroom.
4. **How did you raise Fmax from `100.57 MHz` to `141.24 MHz` and clear all `32` `DPIP-1` warnings?**  
   First, we broke the 18-level FC/CAM rounding path in `early_exit_head.v` by pre-adding `round_off_r` and registering `fc_shifted_reg` and `gap_word_r`. Second, we instantiated `32` `DSP48E1` primitives in `mac_array_2px.v` with internal `DREG/AREG/ADREG/BREG/MREG/PREG` (`4`-cycle pipe, `0` `DPIP-1`). Third, we upgraded `wb_postproc_8.v` to a 6-stage pipeline with replicated select FFs.
5. **What is the saturation vs. BBox IoU tradeoff when shifting CAM from `cam_shift=5` to `7`?**  
   At `cam_shift=5`, `25.06%` of CAM pixels clip to `0xFF` (`99.89%` of images saturate), flattening spatial peaks. Setting `cam_shift=7` (`FC_SHIFT + 2`) cuts `0xFF` saturation `3.77x` to `6.64%` (`0.0%` zero-CAM images) on `3,662` held-out Oxford-IIIT Pet trimaps, with `0.3888` fg mIoU using the fixed `0.5*max` threshold.
6. **How does INT8 dual-MAC WP486 packing work on DSP48E1 in `mac_array_2px.v`?**  
   Each `DSP48E1` primitive packs **two 8-bit weights** into the **25-bit** (`signed [24:0]`) pre-adder (`D + A`, shifting `w_hi` left by 16 bits and sign-extending `w_lo`), then multiplies by **one 8-bit activation** (`B`, `signed [17:0]`). Using `32` `DSP48E1` slices (`16` per output pixel x `2` pixels) executes `64` INT8 MACs/cycle (`40.00%` of XC7S25 DSPs).
7. **How does the Raspberry Pi 5 run `20 MHz` SPI0 Mode 0 without dropping `0xAA` or corrupting Bit 7?**  
   `spi_slave.v` preloads `0xAA` while `spi_cs_n = 1`, tri-states `spi_miso` (`1'bz`) when deselected, and asserts `tx_next` early at `bit_cnt == 6` (`1` full SCLK = `50 ns` ahead) to buffer byte `N+1` in `tx_buf` before the Bit 7->0 boundary. `scripts/rpi5_ezo_guard.py` splits image TX and result RX across two `CS_N` frames using `D8` `data_ready`.
8. **How did you fix the zero-skip bubble and ISA encoding limits at `256` channels?**  
   Pre-registered lookahead in `conv_layer_ctrl.v` fetches `nz_even_mask_r`/`nz_odd_mask_r` on the final cycle of each 8-channel group (`0` `!nz_valid_r` bubbles, `-27.6%` cycles on `IMG 4`). In the 64-bit ISA, `ch == 8'd0` decodes to `256` channels and `b_base` stores `b_base >> 1` (`2,048` bias reachability).
9. **Is there test-set leakage in `DEF_EE_THR = 68` or `DEF_TTA_THR = 264`?**  
   No. Thresholds were grid-searched strictly on held-out validation splits (`1,000` CIFAR-4 val, `200` STL-10 val) using `ev_vcf`/`ev_vsf` validation H-flip evaluations before running the `4,000` CIFAR-4, `3,200` STL-10, and `3,662` Oxford-IIIT Pet test evaluations.
10. **What happens if a host sends a new image while the FPGA is computing, and what limits E2E FPS?**  
    The ingress loader enforces a `!busy` guard on image loads (`0x5A 0xA5`) and ISA reloads (`0x5A 0xC5`, `0/16` corrupted bytes in XSim Suite 8a). Core compute averages `875 FPS` (CIFAR-4) / `750 FPS` (STL-10), while E2E wire throughput is `~415 FPS` over `20 MHz` SPI0 (`89 B` Compact), `~3.63 FPS` over `115,200 bps` UART (`89 B`), and `~1.60 FPS` in UART Full (`4,121 B`).

---

## 4. References

[1] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2018, pp. 4510–4520. [Online]. Available: https://arxiv.org/abs/1801.04381  
[2] AMD Xilinx, "Deep Learning with INT8 Optimization on Xilinx Devices," White Paper WP486, v1.0.1, 2017. [Online]. Available: https://docs.amd.com/v/u/en-US/wp486-deep-learning-int8
