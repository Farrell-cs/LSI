# Ezo-Guard v4 (Phase 2): Programmable Residual Layer-ISA INT8 Anytime Early-Exit CNN Accelerator

**30th LSI Design Contest in Hokkaido — Technical Summary Report**  
**Contest Category:** Class 1 (Image Classification: 4 classes `cat`/`dog`/`deer`/`horse`, `32x32` input) — **Level 3** (`XC7S25CSGA225-1` synthesis required)  
**Target Hardware:** Gigafirm ZERO7 Spartan-7 (`xc7s25csga225-1` + Raspberry Pi 5 over `20 MHz` SPI0) and Digilent Zybo Z7-10 (`xc7z010clg400-1`), 100% PL-only Verilog-2001 @ **`140.0 MHz`**

---

## 1. Executive Summary

Ezo-Guard v4 (Phase 2) is a 100% programmable-logic (PL-only) INT8 Convolutional Neural Network (CNN) accelerator built for real-time 4-class wildlife classification on the ZERO7 Spartan-7 (`xc7s25csga225-1`) FPGA at **`140.0 MHz`**. Using a **32-entry programmable Residual Layer-ISA** (`PC 0..16`), the accelerator scales the deep backbone to **64 channels** (`115.28 KB` weights, `1,184` biases in `42.5/45` BRAM36 tiles) while keeping a **3-tier anytime execution engine**: easy frames exit after 3 shared convolutions (`100,343` cycles / `0.717 ms`), harder frames run two `64`-channel MobileNetV2 inverted residual blocks (`170,424` cycles / `1.217 ms`), and ambiguous frames trigger a hardware 2-XOR horizontal-flip test-time augmentation (TTA) pass (`330,449` cycles / `2.360 ms`).

Trained with a fine-tuned **`ConvNeXt-Tiny`** teacher (`98.20%` Val CIFAR-4 / `95.50%` Val STL-10), Stage 3 QAT KD, EMA, MixUp/CutMix, and `ev_vcf`/`ev_vsf` validation-tuned thresholds (`DEF_EE_THR = 68`, `DEF_TTA_THR = 264`), Ezo-Guard v4 achieves **90.72%** on full CIFAR-4 (`4,000` images, `+2.10%` vs Phase 1) and **81.41%** on the **STL-10 official test split (`3,200` real photos)** (`+4.79%` vs Phase 1, with `Dog` up `+11.13%` to `72.75%`). On `3,662` held-out Oxford-IIIT Pet trimap images, `cam_shift=7` reduces `0xFF` CAM pixel saturation `3.77x` (`25.06% -> 6.64%`, `0.3888` fg mIoU, `0.0%` zero-CAM).

Post-route Vivado 2026.1 results on `xc7s25csga225-1` (`zero7_top` @ `140.0 MHz`) use **`9,253` LUTs (`63.38%`)**, **`9,578` FFs (`32.80%`)**, **`32` DSP48E1 (`40.00%`)**, and **`42.5/45` BRAM36 (`94.44%`)**, closing timing at **`WNS = +0.063 ns`** (**`Fmax = 141.24 MHz`**), **`WHS = +0.029 ns`**, **`0` DRC errors**, **`0` `REQP-1839/1840`**, **`0` `DPIP-1`** warnings, **`0` methodology errors**, **`0` Unsafe/Unknown CDC**, and **`0.391 W`** SAIF-annotated fanless power (`29.7 °C` Tj, `0 LFM`). The secondary Zybo Z7-10 (`xc7z010clg400-1`) PL-only build also closes `140.0 MHz` (`WNS = +0.014 ns` / `140.28 MHz`, `9,001` LUTs, `0.565 W`).

---

## 2. Four Architectural Pillars

Think of the accelerator like a highway checkpoint with three lanes and an automated spotlight: clear photos take the express lane, crowded scenes take the deep lane, and near-ties get a quick mirrored second look before the chip stamps a bounding box and updates the status LED.

1. **Programmable 64-Ch Residual Layer-ISA (`OP_RES_ADD` + `4 KB fm_skip`)**: Every layer runs as a 64-bit microcode instruction inside `prog_mem[0..31]`. Pipelined `OP_RES_ADD` (`N+2 = 514` cycles for `512` words) with `4 KB` `fm_skip_bram` executes `64->192->64` and `64->256->64` MobileNetV2 IRBs in `115.28 KB` of on-chip weights (`0` extra DSPs). In `mac_array_2px.v`, `32` instantiated `DSP48E1` primitives (`DREG/AREG/ADREG/BREG/MREG/PREG`, `4`-cycle pipe, **`0` `DPIP-1`**) pack two 8-bit weights into each 25-bit pre-adder multiplied by one 8-bit activation (`64` INT8 MACs/cycle).
2. **Sparsity-Aware QAT + Zero-Bubble Broadcast Zero-Skip**: Controlled `l1_sparsity = 2e-3` ablation preserves `35.5%–73.9%` ReLU sparsity across deep layers. Pre-registered lookahead in `conv_layer_ctrl.v` removes Phase 1's 1-cycle `!nz_valid_r` stall (**`0` bubbles**), cutting single deep frame `IMG 4` execution from `233,211` to `168,862` cycles (**`-27.6%` / `64,349` net cycles saved**, `64,487` skipped taps) bit-exact.
3. **3-Tier Anytime Confidence Engine with 2-XOR H-Flip TTA (`PC=3` Skip)**: When Tier-1 Fast Exit (`margin >= 68`) is not met, Tier-2 executes both `64`-ch IRBs. If deep margin `< 264`, Tier-3 mirrors input columns (`col_eff = 31 - col`), skips discarded `PC=3` `ee_head` execution in 1 cycle (`tta_pass=1`), averages logits via `(p0 + p1) >>> 1`, and flags `tta_used` and `low_conf`, while `x -> 7 - x` un-flips output CAMs, BBoxes, and feature maps.
4. **Pipelined Silicon CAM (`cam_shift=7`), 4B BBox & `N1` WS2812B-V5 LED**: `early_exit_head.v` runs 1-ch/cycle pipelined FC and CAM (`4,420` cycles, `0` extra DSPs, `round_off_r` pre-added + `fc_shifted_reg` breaking the Phase 1 18-level critical path) and uses `cam_shift = FC_SHIFT + 2 = 7` to stop `0xFF` plateau saturation. Compact Mode trims telemetry from `4,121 B` (`8x8x64`) to **`89 B`** (`46.3x` smaller). `ws2812b_driver.v` scales cleanly to `140.0 MHz` (`300/650/1250 ns` + `300 us` reset) and gates `low_conf` frames to `0x040404`.

---

## 3. Model Architecture & Layer-ISA Schedule

All `118,048 B` (`115.28 KB`) of INT8 weights (`3,673 x 256-bit` conv words = `114.78 KB` + `512 B` FC) and `1,184 x 32-bit` conv biases reside in on-chip BRAM (`ch==8'd0 -> 256`, `b_base >> 1` ISA encoding). Controlled `k=3` ECA ablation showed `without-ECA` (`89.78%` CIFAR-4 / `80.00%` STL-10) beat `with-ECA` (`89.60%` / `79.78%`), so `OP_ECA` was omitted per the `>= +0.5%` gate.

| PC | Layer | Opcode | Resolution | Channels | Shift | Notes |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| 0 | `conv1` | `CONV3X3` | 32x32 -> 16x16 | 3 -> 32 | 7 | Fused 2x2 MaxPool + ReLU (`img -> fm_a`, `8 KB`) |
| 1 | `conv2` | `CONV3X3` | 16x16 -> 8x8 | 32 -> 64 | 6 | Fused 2x2 MaxPool + ReLU (`fm_a -> fm_b`, `4 KB`) |
| 2 | `conv3` | `CONV3X3` | 8x8 | 64 -> 64 | 7 | Shared trunk ReLU (`fm_b -> fm_a`, `4 KB`) |
| 3 | `ee_head` | `GAP_FC` | 8x8 -> 1x1 | 64 -> 4 | 5 | Tier-1 logits (`fc_ee`, skipped in 1 cyc if `tta_pass=1`) |
| 4 | `ee_gate` | `BRANCH_EE` | — | — | — | If `!tta_pass && margin >= 68` jump to `PC=16` |
| 5 | `irb1_sv` | `OP_RES_ADD` | 8x8 | 64 | — | `ir[0]=0`: Save `fm_a -> fm_skip` (`514` cyc) |
| 6 | `irb1_ex` | `PW1X1` | 8x8 | 64 -> 192 | 7 | Expansion + ReLU (`fm_a -> fm_b`, `12 KB`) |
| 7 | `irb1_dw` | `DW3X3` | 8x8 | 192 -> 192 | 7 | Depthwise 3x3 + ReLU (`fm_b -> fm_a`, `12 KB`) |
| 8 | `irb1_pr` | `PW1X1` | 8x8 | 192 -> 64 | 7 | Signed linear projection (`relu=0`, `fm_a -> fm_b`, `4 KB`) |
| 9 | `irb1_ad` | `OP_RES_ADD` | 8x8 | 64 | — | `ir[0]=1`: `clamp(ReLU(fm_skip + fm_b), 0, 127)` (`514` cyc) |
| 10 | `irb2_sv` | `OP_RES_ADD` | 8x8 | 64 | — | `ir[0]=0`: Save `fm_a -> fm_skip` (`514` cyc) |
| 11 | `irb2_ex` | `PW1X1` | 8x8 | 64 -> 256 | 7 | Expansion + ReLU (`fm_a -> fm_b`, `16 KB`) |
| 12 | `irb2_dw` | `DW3X3` | 8x8 | 256 -> 256 | 7 | Depthwise 3x3 + ReLU (`fm_b -> fm_a`, `16 KB`) |
| 13 | `irb2_pr` | `PW1X1` | 8x8 | 256 -> 64 | 7 | Signed linear projection (`relu=0`, `fm_a -> fm_b`, `4 KB`) |
| 14 | `irb2_ad` | `OP_RES_ADD` | 8x8 | 64 | — | `ir[0]=1`: `clamp(ReLU(fm_skip + fm_b), 0, 127)` (`514` cyc) |
| 15 | `deep_head` | `GAP_FC` | 8x8 -> 1x1 | 64 -> 4 | 5 | Tier-2 logits; triggers Tier-3 TTA if `margin < 264` |
| 16 | `halt` | `HALT` | — | — | — | Compute `64B` CAM (`cam_shift=7`) + `4B` BBox, stream TX, update LED |

---

## 4. Quantitative Verification Results

### 4.1 Official Test Accuracy & Oxford-IIIT Pet BBox IoU (`EE_THR = 68`, `TTA_THR = 264`)

| Benchmark | Images | EE-Only | Deep-Only | Combined (No TTA) | 3-Tier Anytime (v4-P2) | Fast Exit Rate | Tier-3 TTA Rate | Per-Class (Cat / Dog / Deer / Horse) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-4 Official Test** | 4,000 | 86.33% | 89.15% | 89.18% | **90.72%** | 54.00% | 17.08% | 84.50% / 90.10% / 93.10% / 95.20% |
| **STL-10 Official Test Split** | 3,200 | 76.75% | 79.66% | 79.75% | **81.41%** | 42.31% | 28.66% | 77.25% / 72.75% / 89.25% / 86.38% |

On `3,662` valid held-out Oxford-IIIT Pet trimaps (`annotations/test.txt`, `86.13%` classification accuracy, `0.0%` zero-CAM images): `cam_shift=5` (`delta=0`) has `0.5871` fg mIoU (`71.63% >= 0.5`) with `25.06%` `0xFF` pixel saturation (`99.89%` imgs); `cam_shift=6` (`delta=1`) has `0.4869` mIoU (`15.16%` sat); exported `cam_shift=7` (`delta=2`) cuts `0xFF` pixel saturation to **`6.64%`** (`59.80%` imgs) with `0.3888` fg mIoU (`28.75% >= 0.5`).

### 4.2 Cycle-Accurate XSim Performance (`140.0 MHz`, `9/9` Core + `6/6` Board-Top Suites)

Both `tb_early_exit_cnn.v` (`9/9` suites 100% bit-exact) and `tb_zero7_top.v` (`6/6` board-top suites: deselected `spi_miso === 1'bz`, `20 MHz` SPI0 Compact `89 B` & Full `4,121 B`, `CS_N` abort recovery, `data_ready`, WS2812B-V5 + `low_conf` `0x040404` LED gating, and `CLKS_PER_BIT=1215` UART) pass with `0` errors.

| Execution Tier / Workload | Measured Cycles | Core Latency @ 140 MHz | Core Throughput | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Tier-1 Fast Exit (`IMG 0..3`)** | **100,343** | **0.717 ms** | **1,395 FPS** | `1.70x` vs Deep · `3.29x` vs TTA |
| **Tier-2 Deep IRB (`IMG 4..6`)** | **170,424** | **1.217 ms** | **822 FPS** | `1.00x` baseline |
| **Tier-3 H-Flip TTA (`IMG 7..9`)** | **330,449** | **2.360 ms** | **424 FPS** | `0.52x` vs Deep |
| **3-Tier Weighted Avg (CIFAR-4)** | **159,913** | **1.142 ms** | **875 FPS** | `6.2%` faster & `+1.57%` more accurate than Deep-only |
| **3-Tier Weighted Avg (STL-10)** | **186,636** | **1.333 ms** | **750 FPS** | `9.5%` slower than Deep-only due to `28.66%` TTA rate |

**End-to-End Host Throughput (Compute + I/O)**: Including `3,074 B` ingress + telemetry egress, `20 MHz` SPI0 (`89 B` Compact) delivers **`~415 FPS`** wire-speed on CIFAR-4 (`~504 FPS` Fast Exit, `~384 FPS` STL-10 avg; `~265 FPS` at `10 MHz` SPI0), whereas `115,200 bps` UART delivers **`~3.63 FPS`** (`89 B` Compact) or **`~1.60 FPS`** (`4,121 B` Full).

### 4.3 Vivado 2026.1 Post-Route Implementation (`140.0 MHz`)

| Target FPGA Board | LUTs | FFs | DSP48E1 | BRAM36 | Timing (`140.0 MHz`) | SAIF / Fanless Power | DRC, Method & CDC |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **ZERO7 (`xc7s25csga225-1`, Post-Route)** | **9,253 / 14,600 (63.38%)** (`8,996` Logic, `252` LUTRAM) | **9,578 / 29,200 (32.80%)** | **32 / 80 (40.00%)** | **42.5 / 45 (94.44%)** (`41` R36 + `3` R18) | **WNS `+0.063 ns`** (**`141.24 MHz`**) · **WHS `+0.029 ns`** · **WPWS `+2.321 ns`** (`0 / 32,508` failing) | **`0.391 W`** (`0.326` dyn + `0.065` stat, `Tj 29.7 °C`, `0 LFM`, `Medium` conf) | **`0` DRC**, **`0` `REQP-1839/1840`**, **`0` `DPIP-1`**, **`0` Method err**, **`0` Unsafe CDC** |
| **Zybo Z7-10 (`xc7z010clg400-1`, `-generic` `140 MHz`)** | **9,001 / 17,600 (51.14%)** | **9,490 / 35,200 (26.96%)** | **32 / 80 (40.00%)** | **42.5 / 60 (70.83%)** (`41` R36 + `3` R18) | **WNS `+0.014 ns`** (**`140.28 MHz`**) · **WHS `+0.029 ns`** · **WPWS `+2.000 ns`** (`0 / 32,308` failing) | **`0.565 W`** (`0.464` dyn + `0.101` stat, `Tj 31.5 °C`, `Medium` conf) | **`0` DRC** (`ZPS7-1` only), **`0` `REQP-1839/1840`**, **`0` `DPIP-1`** |

---

## 5. Host Interface, Control Protocol & Live Demo

Both `SPI0` (`20 MHz` Mode 0) and `UART` (`115,200 bps`) share one command parser (`0x5A 0xA5` `3,072 B` image, `0x5A 0xB5` INT16 EE threshold, `0x5A 0xC5` 64-bit ISA reload, `0x5A 0xD5` control flags) and stream `0xAA 0x55` packets (`89 B` Compact or `4,121 B` Full `8x8x64`). `scripts/rpi5_ezo_guard.py` (`15/15` unit tests in `tests/test_rpi5_ezo_guard.py`, `ruff check` clean) and `dashboard/index.html` (`140 MHz`, `64` ch, `cam_shift=7`) are synced to Phase 2.

---

## 6. References

[1] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, Salt Lake City, UT, USA, Jun. 2018, pp. 4510–4520. [Online]. Available: https://arxiv.org/abs/1801.04381  
[2] AMD Xilinx, "Deep Learning with INT8 Optimization on Xilinx Devices," White Paper WP486, v1.0.1, Apr. 2017. [Online]. Available: https://docs.amd.com/v/u/en-US/wp486-deep-learning-int8  
[3] S. Teerapittayanon, B. McDanel, and H. T. Kung, "BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks," in *Proc. 23rd Int. Conf. Pattern Recognition (ICPR)*, Cancun, Mexico, Dec. 2016, pp. 2464–2469. [Online]. Available: https://arxiv.org/abs/1709.01686  
[4] B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, and A. Torralba, "Learning Deep Features for Discriminative Localization," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, Las Vegas, NV, USA, Jun. 2016, pp. 2921–2929. [Online]. Available: https://arxiv.org/abs/1512.04150
