# Architecture Guide — v3 Early-Exit CNN FPGA Accelerator

This guide explains how our v3 Spartan-7 (`XC7S25CSGA225-1`) CNN accelerator works in plain English, plus a **3-minute presentation script** and **Top-10 Judge Q&A** ready for contest day.

---

## 1. Big Picture: Five Simple Ideas Working Together

| Idea | Plain-English Analogy | Verified v3 Impact |
|---|---|---|
| **64-bit Layer-ISA (`prog_mem`)** | A mini-CPU whose instructions are whole CNN layers (`CONV3X3`, `DW3X3`, `PW1X1`, `GAP_FC`, `BRANCH_EE`, `HALT`). | Arbitrary layer count; live reload via `0x5A 0xC5`. |
| **Hybrid Dense + DSConv** | Keep early layers rich (`conv1–4`), split widest layers into spatial + channel mix (`dw5/pw5`, `dw6/pw6`). | `47.25 KB` weights; **`22 / 45` BRAM36 (`48.9%`)**. |
| **2-Pixel WP486 SIMD (`64 MACs/cyc`)** | One cook uses one recipe card for two neighboring pixels, packing two INT8 multiplies into one DSP. | `32 DSP48E1` (`40%`), **`100.0 MHz`** timing closed. |
| **4-Lane Pipelined WB + Zero-Skip** | Share 4 ReLU+shift lanes across outputs (`-72.4%` LUTs) and skip zero pixels after ReLU in one gate. | `u_wb = 623 LUTs`; **`-22.9%` cycles** on `IMG 5`. |
| **Early Exit + Unified `8x8x32` CAM** | Airport express lane: clear animals exit after `conv3`; both paths emit the same `8x8x32` heatmap. | **`87.12%`** CIFAR-4 (`52.6%` EE), **`75.91%`** STL-10 (`43.7%` EE). |

---

## 2. 3-Minute Plain-English Presentation Script (For Judges)

**[0:00–0:30 · Problem & Hook]**  
"Good morning. For the 30th LSI Design Contest, we built a pure Programmable Logic INT8 Early-Exit CNN on the Spartan-7 ZERO7 that answers three goals at once: **speed, accuracy on real unseen photos, and explainability**. On a real post-route `100 MHz` Spartan-7 build, it recognizes cat, dog, deer, and horse in **0.59 milliseconds** on easy photos and **0.85 milliseconds** on hard photos — over **1,690 frames per second** — while fitting inside **46.5% LUTs, 40% DSPs, and 48.9% BRAM** at just **0.35 watts**."

**[0:30–1:15 · General Architecture — Mini-CPU + Express Lane]**  
"Instead of hardcoding one fixed network, we built a **64-bit programmable Layer-ISA** with 16 instruction slots. Think of it like a tiny CPU whose instructions are whole CNN layers: `CONV3X3`, depthwise `DW3X3`, pointwise `PW1X1`, `GAP_FC`, `BRANCH_EE`, and `HALT`. You can even reprogram a layer live over SPI without re-synthesizing. On top of that, our **early-exit gate** works like an airport express lane: after `conv3`, we check the integer gap between the top two class scores. If it meets the threshold, we jump straight to `HALT` and skip the deep layers — catching **52.6% of CIFAR-4 photos at 97.2% precision** with almost zero accuracy drop."

**[1:15–2:00 · Hardware Tricks — Fast & Tiny]**  
"Three simple hardware tricks make it fast on a small Spartan-7. First, **2-pixel WP486 Dual-INT8 SIMD** packs two INT8 multiplies into one DSP48E1, so **32 DSPs do 64 MACs every cycle**. Second, moving ReLU and shifting into a shared **4-lane 2-stage write-back pipeline** cut our post-processing logic by **72.4%** and helped us close **100 MHz** cleanly on both ZERO7 and Zybo Z7-10. Third, **broadcast scalar zero-skipping**: after ReLU, up to **81% of `conv4` pixels are zero**. Because one pixel broadcasts to every filter, one 1-bit check skips the entire cycle — saving **22.9% of cycles** on `IMG 5` with zero accuracy loss."

**[2:00–2:40 · Generalization & Fast I/O]**  
"We tested strictly on untouched public test sets: **87.12%** on all 4,000 CIFAR-4 images and **75.91%** on all 3,200 real STL-10 photos — adding public Oxford-IIIT Pet cat/dog photos during training boosted STL-10 dog accuracy noticeably. And to keep our I/O from bottlenecking a sub-millisecond chip, we wired ZERO7's **20 MHz Raspberry Pi SPI0** (`~1.2 ms` transfer) instead of relying only on 115.2k UART."

**[2:40–3:00 · Live Demo & Close]**  
"Both exit paths emit the exact same `8x8x32` feature map, so our WebSerial X-Ray dashboard lets judges drop any unseen photo, move the threshold slider live over `0x5A 0xB5`, toggle zero-skipping over `0x5A 0xD5`, and watch the CNN's focus heatmap update in real time. All 7 simulation suites pass 100% bit-exact, and both board bitstreams are verified. Thank you — I'm happy to take questions."

---

## 3. Step-by-Step: What Happens to One Image

1. **Image arrives (`0x5A 0xA5` + `3,072` B)**: Sent over 20 MHz SPI0 (`A6/A7/A8/D9`) or 115.2k UART (`B6/C7`). A `!busy` guard protects `img_bram` (`4 KB`) during active inference.
2. **Trunk (`PC=0..2`)**: `conv1` (`32->16`, pool), `conv2` (`16->8`, pool), and `conv3` (`8x8x32`).
3. **Early-Exit Gate (`PC=3..4`)**: Averages each channel (`sum >> 6`), multiplies by `fc_ee_weights` (`32->4`), shifts right by `5`, and checks `top1 - top2 >= active_ee_thr` (default `34`). If met, jumps to `PC=11` (`exit_flag=1`).
4. **Deep Path (`PC=5..10`, if margin < `34`)**: Runs `conv4` (`32->64`, `81.4%` zeros), `dw5/pw5` (`64->96`), `dw6/pw6` (`96->32`), and `fc_deep` (`exit_flag=0`).
5. **Unified Output (`PC=11: HALT`)**: Streams `2,065 B` (`0xAA 0x55`, class, exit flag, `cycle_count`, 4 INT16 logits, `2,048 B` `8x8x32` FM, `sum8`).

---

## 4. Top-10 Judge Q&A Cheat Sheet

1. **Why a 64-bit Layer-ISA instead of hardcoding layers?** Hardcoded FSMs only run one fixed net. Our `16 x 64b` `prog_mem` executes `CONV3X3`, `DW3X3`, `PW1X1`, `GAP_FC`, `BRANCH_EE`, and `HALT`, and reloads live via `0x5A 0xC5` (verified in XSim Suite 7).
2. **Why Hybrid Dense + DSConv?** Pure DSConv without residuals plateaued around `83.8%`/`69%`. Keeping `conv1–4` dense preserves accuracy (`87.12%` / `75.91%`), while making `conv5–6` depthwise-separable keeps total weights at `47.25 KB` (`22/45` BRAM36).
3. **How does WP486 Dual-INT8 DSP packing avoid sign-bit bugs?** Two signed INT8 values share one DSP48E1 pre-adder path with exact borrow correction when the lower product is negative. Verified `20,480/20,480` FM bytes bit-exact vs Python.
4. **How did you hit `100.0 MHz` and drop `u_wb` by `72.4%`?** We shrunk write-back from 8 lanes to a clean **4-lane 2-stage pipeline** (`2,254 -> 623 LUTs`) and registered the 1-cycle zero-skip mask in `conv_layer_ctrl.v` (`+0.338 ns` WNS on XC7S25, `+0.258 ns` on Zybo).
5. **Does zero-skipping hurt accuracy?** No — `0 * w = 0`. A 1-bit non-zero bitmask skips all 32/64 lanes in one gate, saving `26,386` cycles (`-22.9%`) on `IMG 5` with identical output bytes.
6. **How fast is end-to-end recognition?** Compute is `0.591 ms` (Fast) / `0.849 ms` (Deep) @ `100 MHz`; 20 MHz SPI0 transfers the `3,072 B` image in `~1.2 ms` (vs `266.7 ms` over 115.2k UART).
7. **Did you test ResNet-18 distillation?** Yes (`train_kd_v3.py`, teacher val `95.0%`/`85.5%`). It lifted CIFAR-4 to `87.98%` (`61.2%` EE), but dipped slightly on real STL-10 (`75.38%` vs `75.91%`), so we kept Run 2 for best real-photo accuracy.
8. **How do judges tune speed vs accuracy live?** Send `0x5A 0xB5 <lo> <hi>` (e.g., `0` = 100% Fast Exit, `34` = default, `32767` = 100% Deep Path) with zero re-synthesis.
9. **Why not INT4 or Winograd?** INT4 risks losing fine `cat`/`dog` cues on unseen photos; Dual-INT8 already fits in `40%` of DSPs. Winograd adds heavy LUT overhead and complicates INT8 scaling.
10. **How did you verify everything?** 7 automated XSim suites (10 real golden images, zero-skip equivalence, SPI0 E2E, UART E2E, threshold override, `!busy` guard, live ISA reload) — all `7/7` passed bit-exact.

---

## 5. References

1. Y. Fu et al., *Deep Learning with INT8 Optimization on Xilinx Devices (WP486)*, Xilinx, 2017. https://docs.amd.com/v/u/en-US/wp486-deep-learning-int8
2. S. Teerapittayanon, B. McDanel, and H. T. Kung, "BranchyNet," in *Proc. ICPR*, 2016, pp. 2464–2469. https://arxiv.org/abs/1709.01686
3. B. Zhou et al., "Learning Deep Features for Discriminative Localization," in *Proc. CVPR*, 2016, pp. 2921–2929. https://arxiv.org/abs/1512.04150
4. A. G. Howard et al., "MobileNets," *arXiv:1704.04861*, 2017. https://arxiv.org/abs/1704.04861
5. AMD, *7 Series FPGAs Data Sheet: Overview (DS180)*, v2.6.1, 2020. https://docs.amd.com/v/u/en-US/ds180_7Series_Overview
