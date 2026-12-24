# Hardware-Portable Programmable Layer-ISA INT8 Early-Exit CNN with Live CAM

**30th LSI Design Contest in Hokkaido — Technical Summary**  
Primary Target: Gigafirm ZERO7 (`xc7s25csga225-1`, AMD Spartan-7)  
Prototype Target: Digilent Zybo Z7-10 (`xc7z010clg400-1`, PL-only)  
Task: 4-Class Image Classification (Cat, Dog, Deer, Horse) with Real-Time Spatial X-Ray CAM

---

## 1. Overview and Architectural Originality

This design is a 100% Programmable Logic (PL) INT8 convolutional neural network (CNN) accelerator built around a **64-bit Programmable Layer-ISA** (`16 x 64-bit` microcode store), **2-pixel shared-weight WP486 Dual-INT8 SIMD** (`64 MACs/cycle` in `32 DSP48E1`), **broadcast scalar zero-skipping**, and a **unified `8x8x32` Class Activation Map (CAM)** interface. Think of it like a tiny assembly line controlled by a mini-CPU whose instructions are whole neural-network layers: clear animal photos exit early after `conv3` with `97.2%` precision on CIFAR-4, while harder photos continue through hybrid dense + depthwise-separable layers.

Five hardware decisions keep the design fast, compact, and portable across 7-series FPGAs:

- **64-Bit Programmable Layer-ISA (`prog_mem`, `16 x 64b`)**: Supports `CONV3X3`, `DW3X3`, `PW1X1`, `GAP_FC`, `BRANCH_EE`, and `HALT`, reloadable live over SPI0/UART (`0x5A 0xC5`) without re-synthesizing — directly addressing the contest theme ("any number of layers").
- **2-Pixel Shared-Weight WP486 SIMD (`64 INT8 MACs/cyc`)**: Packing two signed INT8 operands into each of `32 DSP48E1` slices (`40%` of the 80-DSP cap) doubles throughput per DSP with zero extra weight BRAM.
- **4-Lane 2-Stage Pipelined Write-Back (`wb_postproc_8.v`)**: Moving ReLU, rounding shift, clamping, and fused `2x2` MaxPooling into a shared 4-lane pipeline cut `u_wb` from `2,254` to **`623 LUTs` (`-72.4%`)** and closed **`100.0 MHz`** on both boards.
- **Broadcast Scalar Zero-Skipping (`0x5A 0xD5`)**: A 1-bit non-zero bitmask skips all 32/64 MACs when a broadcasted input activation is zero after ReLU, saving **`22.9%`** cycles on `IMG 5` (`115,096 -> 88,710`) with zero accuracy loss.
- **Unified `8x8x32` CAM & Dual-Transport I/O**: Both exits share one GAP+FC head and one `2,065`-byte packet streamer over **20 MHz RPi SPI0** (`A6/A7/A8/D9`, ~`1.2 ms` RX / `0.83 ms` TX) with **115,200 bps UART** fallback (`B6/C7`).

---

## 2. Quantized Model, Unbiased Full-Test Accuracy, and Pareto Policy

The 8-layer hybrid network (`conv1–conv4` standard `3x3`, `dw5/pw5` and `dw6/pw6` depthwise-separable) uses **strictly public datasets** with zero test leakage: official CIFAR-10 4-class (`19,000` train / `1,000` val / **`4,000` untouched test**), STL-10 4-class real photos (`1,800` train / `200` val / **`3,200` untouched test**, bilinear `96x96 -> 32x32`), and Oxford-IIIT Pet `trainval` (`3,680` public cat/dog photos balanced 25/25/25/25 during training only). After Cross-Layer Equalization (`87.10% -> 87.10%`) and Quantization-Aware Training (QAT), the default threshold (`EE_THRESHOLD = 34`) is selected strictly on the validation split. A ResNet-18 teacher-student knowledge distillation ablation (`train_kd_v3.py`, teacher val `95.00%` CIFAR-4 / `85.50%` STL-10) reached `88.28%` Deep / `87.98%` Combined on CIFAR-4 (`61.20%` EE) but dipped slightly on real-photo STL-10 (`75.38%` vs `75.91%`), so the Run 2 model below was kept for maximum real-photo generalization.

| PC | Layer | Opcode | Shape (`in -> out`) | Pool | `src -> dst` | Weights (`w_base`, words) | Shift | ReLU Zeros (C4 / STL) |
|---:|---|---|---|---|---|---:|---:|---:|
| 0 | `conv1` | `CONV3X3` | `32x32x3 -> 16x16x32` | 1 | `img -> fm_a` | `0` (`27` w / `864 B`) | `>> 7` | 0.55% / 0.57% |
| 1 | `conv2` | `CONV3X3` | `16x16x32 -> 8x8x32` | 1 | `fm_a -> fm_b` | `27` (`288` w / `9,216 B`) | `>> 7` | 40.24% / 38.29% |
| 2 | `conv3` | `CONV3X3` | `8x8x32 -> 8x8x32` | 0 | `fm_b -> fm_a` | `315` (`288` w / `9,216 B`) | `>> 8` | 49.98% / 49.52% |
| 3 | `fc_ee` | `GAP_FC` | `8x8x32 -> 4` | — | `fm_a -> fc_ee` | `128 B` FC | `>> 5` | — |
| 4 | — | `BRANCH_EE` | `target_pc = 11` | — | `margin >= 34` | — | — | — |
| 5 | `conv4` | `CONV3X3` | `8x8x32 -> 8x8x64` | 0 | `fm_a -> fm_b` | `603` (`576` w / `18,432 B`) | `>> 7` | **81.41% / 80.71%** |
| 6 | `dw5` | `DW3X3` | `8x8x64 -> 8x8x64` | 0 | `fm_b -> fm_a` | `1179` (`18` w / `576 B`) | `>> 7` | 51.66% / 52.03% |
| 7 | `pw5` | `PW1X1` | `8x8x64 -> 8x8x96` | 0 | `fm_a -> fm_b` | `1197` (`192` w / `6,144 B`) | `>> 7` | 56.89% / 56.90% |
| 8 | `dw6` | `DW3X3` | `8x8x96 -> 8x8x96` | 0 | `fm_b -> fm_a` | `1389` (`27` w / `864 B`) | `>> 7` | 62.21% / 61.87% |
| 9 | `pw6` | `PW1X1` | `8x8x96 -> 8x8x32` | 0 | `fm_a -> fm_b` | `1416` (`96` w / `3,072 B`) | `>> 7` | 63.68% / 63.11% |
| 10 | `fc_deep` | `GAP_FC` | `8x8x32 -> 4` | — | `fm_b -> fc_deep` | `128 B` FC | `>> 5` | — |
| 11–15 | — | `HALT` | Stream `8x8x32` FM | — | — | **Total: `48,640 B`** | Int-Only | — |

| Dataset (Untouched Official Test Split) | INT8 EE-Only | INT8 Deep-Only | INT8 Combined (`THR=34`) | Early-Exit Rate | EE-Taken Acc | Per-Class (`cat/dog/deer/horse`) |
|---|---:|---:|---:|---:|---:|---|
| **CIFAR-4 Full Test** (`4,000` imgs) | 82.75% | 87.22% | **87.12%** (-0.10% drop) | **52.62%** | **97.20%** | `81.30% / 85.00% / 90.80% / 91.40%` |
| **STL-10 Real Photos** (`3,200` imgs) | 72.59% | 75.91% | **75.91%** (0.00% drop) | **43.72%** | **90.71%** | `73.00% / 63.25% / 85.12% / 82.25%` |

| Runtime `EE_THRESHOLD` | CIFAR-4 Exit | CIFAR-4 Acc | STL-10 Exit | STL-10 Acc | CIFAR-4 Avg Cycles (`100 MHz`) | Avg Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| **0** (Always Fast) | 100.00% | 82.75% | 100.00% | 72.59% | `59,057` (`0.591 ms`) | **1.44x** |
| **16** (High Speed) | 75.8% | 86.67% | 69.4% | 75.34% | `65,314` (`0.653 ms`) | 1.30x |
| **24** (Fast-Balanced) | 65.3% | 87.02% | 56.7% | 75.69% | `68,030` (`0.680 ms`) | 1.25x |
| **34 (Default)** | **52.62%** | **87.12%** | **43.72%** | **75.91%** | **`71,308` (`0.713 ms`)** | **1.19x** |
| **44** (Conservative) | 41.3% | 87.17% | 32.3% | 75.84% | `74,234` (`0.742 ms`) | 1.14x |
| **32767** (Deep Only) | 0.00% | 87.22% | 0.00% | 75.91% | `84,914` (`0.849 ms`) | 1.00x |

---

## 3. RTL Microarchitecture and Dataflow

Figure 1 shows the top-level PL architecture (`zero7_top` / `zybo_top` wrapping `early_exit_cnn_top`). A dual-transport command parser handles `0x5A 0xA5` image load (`!busy`-guarded), `0x5A 0xB5` INT16 LE threshold override, `0x5A 0xC5` live 64-bit ISA reload (`!busy`-guarded), and `0x5A 0xD5` runtime zero-skip control.

[INSERT_FIG_1]

Figure 2 shows the programmable Layer-ISA execution FSM. `PC=0..2` execute the shared trunk (`conv1–3`), `PC=3..4` run the Early-Exit `GAP_FC` head and `BRANCH_EE` comparator, jumping directly to `PC=11` (`HALT` + `2,065 B` stream) on confident frames or continuing through `PC=5..10` (`conv4`, `dw5/pw5`, `dw6/pw6`, `fc_deep`).

[INSERT_FIG_2]

Figure 3 shows the streaming memory and compute datapath. Four Even/Odd 64-bit line-buffer banks (`2 RAMB36E1`) with a `96 LUTRAM` non-zero bitmask feed the 2-pixel WP486 `mac_array_2px` (`32 DSP48E1 = 64 MACs/cyc`). Shadowed accumulators hand off to the 4-lane 2-stage `wb_postproc_8` (`623 LUTs`), fusing ReLU, rounding shift, `[0, 127]` clamp, and `2x2` MaxPool write-back.

[INSERT_FIG_3]

---

## 4. Verification, Dual-Board Post-Route Signoff, and Live X-Ray Demo

All **7 automated suites** in Vivado 2026.1 XSim (`sim/tb_early_exit_cnn.v`) passed **100% bit-exact**:

1. **10 Real Golden Images (5 CIFAR-4 + 5 STL-10, Zero-Skip ON)**: `10/10` bit-exact across `pred_class`, `exit_flag`, 40 INT16 logits, `20,480 / 20,480` CAM bytes, and `2,065 B` checksums. Avg Fast Exit: **`59,057` cyc (`0.591 ms` / `1,693 FPS`)**; Avg Deep Path: **`84,914` cyc (`0.849 ms` / `1,178 FPS`)**.
2. **Zero-Skip OFF vs ON (`IMG 5`)**: `115,096 -> 88,710` cyc (**`-22.9%` / `26,386` cyc saved**), `2,048/2,048` bit-exact.
3. **20 MHz SPI0 Loopback**: `3,072 B` MOSI -> inference -> `2,065 B` MISO, bit-exact.
4. **115,200 bps UART Loopback**: `3,072 B` RX -> inference -> `2,065 B` TX, bit-exact.
5. **Runtime Threshold (`0x5A 0xB5`)**: `+32767` forced `IMG 0` to Deep Path; `0` forced `IMG 5` to Fast Exit.
6. **`!busy` Corruption Guard**: `0 / 16` `img_bram` bytes corrupted during active inference.
7. **Dynamic ISA Reload (`0x5A 0xC5`)**: Reprogrammed `PC=4` to `OP_HALT` over SPI0; `IMG 5` halted in `62,331` cyc.

Real post-route Vivado 2026.1 implementation completed cleanly on **BOTH** boards at **`100.0 MHz`** (`0` DRC errors, `0` Bitgen warnings, `0` failing endpoints):

| Resource / Metric | ZERO7 Spartan-7 (`xc7s25csga225-1`) | Zybo Z7-10 (`xc7z010clg400-1`) | Contest Limit |
|---|---:|---:|---|
| **Clock (`MMCME2_BASE`)** | **100.0 MHz** (`B13` 20 MHz x 50 / 10) | **100.0 MHz** (`K17` 125 MHz x 8 / 10) | Positive WNS |
| **Slice LUTs** | **6,790 / 14,600 (46.51%)** *(140 LUTRAM)* | **6,776 / 17,600 (38.50%)** *(140 LUTRAM)* | `<= 14,600` |
| **Slice Registers (FF)** | **7,107 / 29,200 (24.34%)** | **7,090 / 35,200 (20.14%)** | `<= 29,200` |
| **DSP48E1 Slices** | **32 / 80 (40.00%)** *(64 MACs/cyc WP486)* | **32 / 80 (40.00%)** | `<= 80` |
| **Block RAM (`RAMB36` eq.)** | **22 / 45 (48.89%)** *(`21x36 + 2x18`)* | **22 / 60 (36.67%)** *(`21x36 + 2x18`)* | `<= 45` |
| **Post-Route Timing** | **WNS `+0.338 ns`** (`Fmax 103.5 MHz`), WHS `+0.030 ns` | **WNS `+0.258 ns`** (`Fmax 102.6 MHz`), WHS `+0.020 ns` | Clean closure |
| **Total Power (vector-less)** | **0.347 W** (`0.285` dyn + `0.063` stat, `26.3 C`) | **0.378 W** (`0.280` dyn + `0.097` stat, `29.4 C`) | Low power |
| **Verified Bitstream** | `vivado/zero7_top_xc7s25.bit` (`1,242,004 B`) | `vivado/fpga_board_top_zybo_z7.bit` (`2,083,939 B`) | Ready |

For live contest-day judging, the zero-dependency WebSerial X-Ray Dashboard (`dashboard/`) supports arbitrary photo drag-drop/upload and webcam capture (`32x32` RGB -> INT8), live Early-Exit Threshold tuning (`0x5A 0xB5`), live Zero-Skip toggling (`0x5A 0xD5`), stress-test perturbations (Noise / Blur / Occlusion), a live 16-entry `prog_mem` Layer-ISA viewer, and real-time `8x8x32` thermal CAM visualization.

---

## 5. References

1. Y. Fu, E. Wu, A. Sirasao, S. Attia, K. Khan, and R. Wittig, *Deep Learning with INT8 Optimization on Xilinx Devices (WP486)*, Xilinx White Paper, v1.0.1, Apr. 2017. Available: https://docs.amd.com/v/u/en-US/wp486-deep-learning-int8
2. S. Teerapittayanon, B. McDanel, and H. T. Kung, "BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks," in *Proc. 23rd Int. Conf. Pattern Recognit. (ICPR)*, Cancun, Mexico, Dec. 2016, pp. 2464–2469. Available: https://arxiv.org/abs/1709.01686
3. B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, and A. Torralba, "Learning Deep Features for Discriminative Localization," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, Jun. 2016, pp. 2921–2929. Available: https://arxiv.org/abs/1512.04150
4. A. G. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," *arXiv:1704.04861*, Apr. 2017. Available: https://arxiv.org/abs/1704.04861
5. Advanced Micro Devices (AMD), *7 Series FPGAs Data Sheet: Overview (DS180)*, v2.6.1, Sep. 2020. Available: https://docs.amd.com/v/u/en-US/ds180_7Series_Overview
