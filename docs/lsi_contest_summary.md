# Hardware-Portable INT8 Early-Exit CNN Accelerator with Live Class Activation Mapping

**30th LSI Design Contest in Hokkaido — Technical Summary**  
Target FPGAs: AMD Spartan-7 (`xc7s25csga225-1`, ZERO7 Board) and Digilent Zybo Z7-10 (`xc7z010clg400-1`)  
Task: 4-Class Image Classification (Cat, Dog, Deer, Horse) with Real-Time Spatial X-Ray CAM

---

## 1. Overview and Architectural Originality

This design is a 100% Programmable Logic (PL) INT8 convolutional neural network (CNN) accelerator that combines dynamic early-exit inference, Xilinx WP486 Dual-INT8 DSP packing, and live Class Activation Map (CAM) visualization on entry-level 7-series FPGAs. Instead of pushing every input frame through all six convolutional layers, an integer early-exit gate inspects the top-two logit margin after Conv3 and halts deeper layers immediately on clear frames. Think of it like an airport express lane: clear animals exit right after the first checkpoint, while ambiguous photos continue to the deeper inspection layers.

Four hardware choices keep the design fast, explainable, and directly portable between the Zybo Z7-10 prototype and the Spartan-7 ZERO7 contest board:

- **32 Parallel INT8 MACs in 16 DSP48E1 Slices (WP486)**: Packing two signed INT8 weights into one DSP48E1 pre-adder path doubles throughput to 2.0 MACs/DSP (32 parallel lanes using only 20% of the 80-DSP contest limit).
- **Zero Floating-Point Hardware**: Every convolution, BatchNorm fold, Global Average Pool (`sum >> 6`), linear classifier, and early-exit check uses INT8/INT32 fixed-point arithmetic with power-of-two rounding shifts.
- **Unified 8x8x32 CAM Interface & Runtime Threshold Control**: Both the Fast Exit (Conv3) and Deep Path (Conv6) end at an identical `8x8x32` INT8 feature tensor, sharing one GAP+FC head and one 2,065-byte UART packet streamer. A runtime UART command (`0x5A 0xB5 <thr_lo> <thr_hi>`) lets judges tune the exit threshold live without resynthesizing.
- **Strict PL-Only Portability**: The Verilog-2001 RTL uses zero Zynq PS7 or vendor-locked IP blocks, relying solely on standard 7-series LUT6, FDRE, DSP48E1, and RAMB36E1/RAMB18E1 primitives.

---

## 2. Quantized Model, Unbiased Full-Test Accuracy, and Pareto Policy

The 6-layer network is trained exclusively on publicly available datasets with strict train/test separation and zero custom or synthetic sets: official CIFAR-10 4-class animal split (19,000 train, 1,000 train-carved validation, 4,000 untouched test) and official STL-10 4-class real-photo split (1,800 train, 200 train-carved validation, 3,200 untouched test, downscaled bilinear from 96x96 to 32x32). Input pixels shift from `[0, 255]` to signed INT8 `[-128, 127]`. After 120 FP32 epochs with BatchNorm folding and power-of-two scale calibration, 40 epochs of Quantization-Aware Training (QAT) produce a bit-exact integer model whose default exit threshold (`EE_THRESHOLD = 34`) is selected strictly on the validation split.

| Layer / Stage | Input Shape | Output Shape | Config | Weights (B) | Requant Shift | Path |
| :--- | :--- | :--- | :--- | ---: | :---: | :--- |
| **Conv1 + Pool** | 32x32x3 | 16x16x32 | 3x3, s=1, MaxPool 2x2 | 864 | `>> 7` | Shared Trunk |
| **Conv2 + Pool** | 16x16x32 | 8x8x32 | 3x3, s=1, MaxPool 2x2 | 9,216 | `>> 6` | Shared Trunk |
| **Conv3** | 8x8x32 | 8x8x32 | 3x3, s=1, pad=1 | 9,216 | `>> 8` | Shared Trunk |
| **EE Head (Gate)** | 8x8x32 | 4 logits | GAP (`>>6`) + 32x4 FC | 128 | `>> 5` | Fast Exit Gate |
| **Conv4** | 8x8x32 | 8x8x64 | 3x3, s=1, pad=1 | 18,432 | `>> 6` | Deep Path Only |
| **Conv5** | 8x8x64 | 8x8x64 | 3x3, s=1, pad=1 | 36,864 | `>> 8` | Deep Path Only |
| **Conv6** | 8x8x64 | 8x8x32 | 3x3, s=1, pad=1 | 18,432 | `>> 9` | Deep Path Only |
| **Deep Head** | 8x8x32 | 4 logits | GAP (`>>6`) + 32x4 FC | 128 | `>> 5` | Deep Path Only |
| **Total Model** | 32x32x3 | 4 logits + 8x8x32 FM | 6 Conv + 2 Linear Heads | **93,280** | Integer Only | Dual Path |

All reported accuracy figures below are unbiased, bit-exact INT8 evaluations across the entire official test sets (zero cherry-picking):

| Dataset (Untouched Official Test Split) | INT8 EE-Only | INT8 Deep-Only | INT8 Combined (`THR=34`) | Early-Exit Rate | EE-Taken Acc | Avg Cycles (`125 MHz` ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIFAR-4 Full Test** (4,000 images) | 81.67% | 86.48% | **86.48%** (0.00% drop) | **50.98%** | 97.01% | 272,854 (2.183 ms) |
| **STL-10 Real Photos** (3,200 images, 32x32) | 71.06% | 74.53% | **74.72%** (+0.19% gain) | **41.72%** | 91.99% | 288,910 (2.311 ms) |

Per-class combined INT8 accuracy at `THR = 34` is `81.90% / 79.80% / 91.70% / 92.50%` (Cat / Dog / Deer / Horse) on full CIFAR-4 and `71.50% / 57.38% / 86.12% / 83.88%` on full STL-10. Sweeping the runtime threshold traces a smooth speed-vs-accuracy Pareto frontier:

| Runtime `EE_THRESHOLD` | CIFAR-4 Exit Rate | CIFAR-4 Acc | STL-10 Exit Rate | STL-10 Acc | CIFAR-4 Avg Cycles | Avg Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** (Always Fast) | 100.00% | 81.67% | 100.00% | 71.06% | 187,857 | 1.92x |
| **16** (High Speed) | 74.90% | 85.50% | 68.50% | 74.09% | 231,378 | 1.56x |
| **24** (Fast-Balanced) | 63.65% | 86.25% | 55.09% | 74.31% | 250,885 | 1.44x |
| **34 (Default)** | **50.98%** | **86.48%** | **41.72%** | **74.72%** | **272,854** | **1.32x** |
| **40** (Conservative) | 43.92% | 86.50% | 35.22% | 74.62% | 285,095 | 1.27x |
| **32767** (Deep Only) | 0.00% | 86.48% | 0.00% | 74.53% | 361,249 | 1.00x |

---

## 3. RTL Microarchitecture and Dataflow

Figure 1 shows the top-level PL architecture (`fpga_board_top` wrapping `early_exit_cnn_top`). A `!busy`-guarded UART RX loader (`115,200 bps 8N1`) receives `32x32x3` INT8 frames (`0x5A 0xA5` + 3,072 bytes) into `img_bram` (4 KB) and latches runtime INT16 little-endian threshold updates (`0x5A 0xB5 <thr_lo> <thr_hi>`) cleanly for the next frame. A single shared 32-lane convolution controller (`conv_layer_ctrl`) executes all six layers across ping-pong feature-map BRAMs (`fm_a_bram` 8 KB and `fm_b_bram` 4 KB).

[INSERT_FIG_1]

As shown in Figure 2, the top-level FSM runs `CONV1+POOL`, `CONV2+3`, and `HEAD_EE`. Inside `early_exit_head`, a pipelined GAP+FC comparator evaluates `top1 - top2 >= reg_THR` and jumps straight to `STREAM` on confident frames, skipping `CONV4..6` and `HEAD_DP`.

[INSERT_FIG_2]

Figure 3 shows the memory and compute datapath. Three 512-byte RAMB18E1 banks implement a rolling 3-row line buffer (max row size 512 B for both `16x32` and `8x64` feature maps), cutting feature-map reads by ~3x. Weights are packed 32 output channels wide (`256 bits x 2,907 words` = 90.8 KB), feeding `mac_array_32` where 16 DSP48E1 slices execute 32 INT8 MACs per cycle via WP486 pre-adder packing (`packed_w = (w_hi << 16) + sign_ext(w_lo)` with exact borrow correction). ReLU, power-of-two rounding shifts, `[0, 127]` clamping, and pipelined 2x2 MaxPooling happen on-the-fly during write-back.

[INSERT_FIG_3]

---

## 4. Verification, Post-Route Implementation, and Live X-Ray Demo

Behavioral simulation in Vivado 2026.1 XSim (`sim/tb_early_exit_cnn.v`) passed all four test suites 100% bit-exact:

1. **10 Balanced Golden Images (5 CIFAR-4 + 5 STL-10)**: `IMG 0..4` took Fast Exit (`187,857 cycles`) and `IMG 5..9` took Deep Path (`361,249 cycles`), matching Python 100% bit-exact on every predicted class, exit flag, all 40 INT16 logits, all `20,480 / 20,480` CAM feature bytes, and all `2,065`-byte UART checksums.
2. **End-to-End Bit-Serial UART Loopback**: Streaming `0x5A 0xA5` + 3,072 bytes over `uart_rx` triggered inference and returned the exact 2,065-byte `uart_tx` telemetry packet.
3. **Runtime UART Threshold Override**: Sending `0x5A 0xB5 0xFF 0x7F` (`32767`) forced `IMG 0` onto the Deep Path (`361,249` cycles); sending `0x5A 0xB5 0x00 0x00` (`0`) forced `IMG 5` onto Fast Exit (`187,857` cycles).
4. **`!busy` Corruption Guard**: Injecting `0x5A 0xA5` plus 16 poison bytes during active Deep Path inference corrupted `0 / 16` bytes in `img_bram` and preserved bit-exact output.

Fast Exit runs in **187,857 cycles** (`1.503 ms` / 665 FPS @ 125 MHz; `1.879 ms` @ 100 MHz) versus **361,249 cycles** (`2.890 ms` / 346 FPS @ 125 MHz; `3.612 ms` @ 100 MHz) on Deep Path — a **1.92x hardware speedup** (48.0% cycle reduction).

| Resource / Metric | Used (Post-Route PL) | Zybo Z7-10 (`xc7z010clg400-1`) | ZERO7 Spartan-7 (`xc7s25csga225-1`)* | Contest Limit |
| :--- | ---: | ---: | ---: | :--- |
| **Slice LUTs** | 5,202 | 29.56% (of 17,600) | **35.63%** (of 14,600) | <= 14,600 |
| **LUTRAM / Latches** | 0 / 0 | 0.00% | 0.00% | BRAM clean |
| **Slice Registers (FF)** | 3,775 | 10.72% (of 35,200) | **12.93%** (of 29,200) | <= 29,200 |
| **DSP48E1 Slices** | 16 | 20.00% (of 80) | **20.00%** (of 80) | <= 80 DSP |
| **Block RAM Tiles** | 34.5 (155.25 KB) | 57.50% (of 60 / 270 KB) | **76.67%** (of 45 / 202.5 KB) | <= 45 BRAM36 |
| **Bonded IOBs** | 9 (Fixed) | 9.00% (of 100) | **6.00%** (of 150) | Minimal I/O |
| **Post-Route Timing @ 125 MHz** | WNS +0.170 ns | Met (`Fmax = 127.7 MHz`, 0 failing) | Same `-1` 7-series fabric @ 100 MHz | Positive WNS |
| **Post-Route Hold / Power** | WHS +0.023 ns / 0.293 W | 0.196 W dyn + 0.097 W static (28.4 °C) | 0.64 mJ/frame avg (CIFAR-4) | Low power |

*Honest Spartan-7 Synthesis Status: Full post-route implementation (`opt_design`, `place_design`, `route_design`, timing, and power) completed with 0 errors, 0 critical warnings, and 0 routing warnings on `xc7z010clg400-1` @ 125 MHz (`vivado/impl_zybo_z7.tcl`, `vivado/zybo_z7_10.xdc`). Running `vivado/synth_spartan7.tcl` on this local Vivado 2026.1 installation exited with `ERROR: Target part xc7s25csga225-1 is NOT installed in this Vivado installation` because the local install omits the `spartan7` device pack. Because the netlist is 100% PL-only 7-series primitives, `xc7s25csga225-1` utilization percentages map directly from the exact post-route primitive counts, and both `vivado/synth_spartan7.tcl` and `vivado/zero7_s7.xdc` (100 MHz, `CLKS_PER_BIT=868`) are ready for one-command execution on a Spartan-7 install.*

For contest-day judging with unseen photos, the zero-dependency WebSerial X-Ray Dashboard (`dashboard/`) supports drag-and-drop photo upload and live webcam capture (auto center-crop and resize to `32x32` RGB -> INT8), a live Early-Exit Threshold slider wired directly to `0x5A 0xB5 <thr_lo> <thr_hi>` with Pareto telemetry, live Stress-Test perturbations (Gaussian noise, box blur, occlusion patch) to demonstrate Fast-to-Deep path switching and CAM shifts, and exact 2,065-byte UART packet decoding with bilinear and raw 8x8 CAM visualization.

---

## 5. References

1. B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, and A. Torralba, "Learning Deep Features for Discriminative Localization," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, Jun. 2016, pp. 2921–2929. Available: https://arxiv.org/abs/1512.04150
2. S. Teerapittayanon, B. McDanel, and H. T. Kung, "BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks," in *Proc. 23rd Int. Conf. Pattern Recognit. (ICPR)*, Cancun, Mexico, Dec. 2016, pp. 2464–2469. Available: https://arxiv.org/abs/1709.01686
3. Y. Fu, E. Wu, A. Sirasao, S. Attia, K. Khan, and R. Wittig, *Deep Learning with INT8 Optimization on Xilinx Devices (WP486)*, Xilinx White Paper, v1.0.1, Apr. 2017. Available: https://docs.amd.com/v/u/en-US/wp486-deep-learning-int8
4. Advanced Micro Devices (AMD), *7 Series FPGAs Data Sheet: Overview (DS180)*, v2.6.1, Sep. 2020. Available: https://docs.amd.com/v/u/en-US/ds180_7Series_Overview
5. A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," Tech. Rep., University of Toronto, Apr. 2009 (CIFAR-10 dataset); A. Coates, A. Ng, and H. Lee, "An Analysis of Single-Layer Networks in Unsupervised Feature Learning," in *Proc. AISTATS*, 2011, pp. 215–223 (STL-10 dataset).
