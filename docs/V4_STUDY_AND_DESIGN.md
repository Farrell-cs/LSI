# v4 "Ezo-Guard" Design Blueprint & Study Guide

This guide explains **what** we are upgrading from v3 to v4, **why** each piece beats competing teams in the 30th LSI Design Contest in Hokkaido, and **where to learn each concept** from scratch (assuming zero prior CNN or FPGA background).

---

## 1. The Big Picture (Why "Ezo-Guard"?)

The 30th LSI Design Contest is held in **Hokkaido**, and the four mandatory classes are **cat, dog, deer, and horse** (`32×32` photos tested live on unseen organizer images using a Gigafirm **ZERO7** Spartan-7 `xc7s25csga225-1` Raspberry Pi HAT).

In Hokkaido, Ezo-deer (*Ezo-shika*) car collisions hit a record **6,705 cases in 2025** (mostly at dusk and night). Framing our hardware around a real-time roadside animal warning system ("Ezo-Guard") connects our architecture directly to the contest's 40-point rubric (*Academic Originality, Real-Life Utility, FPGA Prototype Quality, Presentation*):
- At 100 km/h, a human takes ~700 ms (~19 meters of road) to react.
- Our Spartan-7 classifies an animal and drives ZERO7's onboard RGB alert LED directly in hardware in **~0.5–0.7 ms** (<2 cm of road), using **~0.35 W**.

---

## 2. The 4 Locked v4 Pillars (and How Each Works)

Think of v4 as a **tiny custom CPU whose instructions are whole CNN layers**, upgraded with four clean, uniform-INT8 improvements:

| Pillar | What Changes vs. v3 | Hardware Cost on `xc7s25` | Why It Matters |
| :--- | :--- | :--- | :--- |
| **1. Residual Layer-ISA (`OP_RES_ADD` + 2 KB `fm_skip`)** | Adds MobileNetV2 **Inverted Residual Blocks** (`PW 1×1 -> DW 3×3 -> signed linear PW 1×1 + ReLU(skip + proj)`) inside a `32×64-bit` instruction ROM. | `~75 LUTs`, `0 DSP`, `+1 RAMB36` (`23/45` BRAM total) | Plain deep DSConv hits an accuracy wall. Skip connections act like an express lane preserving early shape details, targeting **~89–91% CIFAR-4** and **~79–82% real-photo STL-10** with `<= 43 KB` weights. |
| **2. Sparsity-Aware QAT + `skipped_cycles` Telemetry** | Trains with a small L1 penalty on ReLU outputs so **75–85%** of activations become zero; streams hardware `skipped_cycles` in the TX packet header. | **`0 LUTs`, `0 DSP`, `0 BRAM`** *(reuses v3's Zero-Skip circuit!)* | Because one activation broadcasts to 32 filters, `act == 0` skips all 32 multiplies in 1 check—pushing Zero-Skip savings from `−22.9%` up to **`−35% to −48%`** cycles with zero accuracy loss. |
| **3. 3-Tier Anytime Confidence (2-XOR Hardware H-Flip TTA)** | **Tier 1:** Fast Exit (`~0.5 ms`) → **Tier 2:** Deep IRB (`~0.7 ms`) → **Tier 3:** On the hardest ~15% uncertain photos, hardware mirrors `img_bram` (`col = 31 - col`) for a 2nd pass and averages both logits + sets a `low_conf` header warning bit. | `~90 LUTs`, `0 DSP`, `0 BRAM` | Free **+1.5–2.5% real-photo accuracy** on ambiguous unseen organizer photos with zero extra weights, while never overriding closed-set 4-class predictions. |
| **4. True On-Chip Silicon CAM + 4-Byte BBox (`89 B` Compact Mode) + ZERO7 `N1` WS2812B Fix** | Computes the `8×8` Class Activation Map and `(x0, y0, x1, y1)` bounding box directly inside `early_exit_head.v` (reusing 1 DSP -> `33/80`), adds an **`89 B` Compact Mode** (`23×` less serial traffic, `>120 FPS` even on 115k UART), and replaces the plain GPIO wire on ZERO7 pin `N1` with a real 800 kHz **WS2812B RGB LED driver**. | `~340 LUTs`, `+1 DSP` (`33/80`), `0 BRAM` | Answers the "your heatmap is just browser JS" critique, fixes a real pin bug on ZERO7 (`N1` is WS2812B, not plain GPIO), and gives instant color-coded hardware alerts (`Red`=Deer, `Amber`=Horse, `Cyan`=Cat, `Blue`=Dog). |

### Key Technical Bug Fixed in Pillar 1
In MobileNetV2, the final `PW 1×1` projection before a residual add must stay **signed (`[-128..127]`, no ReLU)** so the block can both *add* and *subtract* features from the skip tensor. In v3, `wb_postproc_8.v` used an unsigned right-shift even when `relu_en == 0`, which would corrupt negative values into `+127`. In v4:
- When `relu_en == 0`, `wb_postproc_8.v` uses signed arithmetic shift (`>>>`) and clamps to `[-128, 127]`.
- Training enforces `act_scale(proj) == act_scale(skip)`, so hardware `OP_RES_ADD` needs **zero multipliers and zero shifters**: just `ReLU(skip_u7 + proj_s8)` clamped to `[0, 127]`.

### What We Deliberately Cut (and Why)
Keeping the design clean for a 10-minute / 10-slide presentation and `100.0 MHz` timing closure meant cutting four tempting but risky extras:
- **No `XADC` Thermal Throttling**: Hard to justify thermal throttling on a `0.35 W / 26 °C` FPGA during judge Q&A.
- **No `BUFGCE` Clock Splitting**: Splitting clocks risks hold-time violations on our tight routed `WHS = +0.020/+0.030 ns` margin.
- **No Dual-Brain (`+12 BRAM`) or Mixed INT4**: Dual-Brain pushes BRAM to 78% and splits our narrative (`0x5A 0xC5` live ISA reload already proves generality); INT4 adds unpacking muxes and hurts fine-grained `cat` vs. `dog` accuracy.
- **No 16-bit Hardware MISR**: Toggling Zero-Skip OFF→ON live (`0x5A 0xD5`) already proves bit-exact identical output bytes on stage without LFSR Q&A clutter.

---

## 3. Recommended Videos & Reading Material (Start Here)

Watch or skim these in order—each one maps directly to a block inside our Verilog code:

### A. YouTube Videos (Beginner-Friendly Visual Intuition)
1. **CNN Basics (Filters, Feature Maps, Pooling)**
   - Search YouTube: **"StatQuest Image Classification with Convolutional Neural Networks (CNNs)"** *(Josh Starmer — clearest step-by-step numerical walkthrough of 3×3 convolution and MaxPool).*
   - Search YouTube: **"3Blue1Brown But what is a convolution?"** *(Grant Sanderson — best geometric intuition for sliding filters).*
2. **Depthwise Separable Convolution & MobileNetV2 Inverted Residuals (Pillar 1)**
   - Search YouTube: **"Code Emporium Depthwise Separable Convolutions - Explained!"** *(shows why splitting 3×3 spatial + 1×1 channel mix cuts weights/MACs by 5–8×).*
   - Search YouTube: **"MobileNetV2 Inverted Residuals and Linear Bottlenecks explained"** *(explains why `PW -> DW -> linear PW + skip` needs signed linear projections without ReLU).*
3. **Class Activation Maps / CAM (Pillar 4)**
   - Search YouTube: **"Class Activation Maps (CAM) explained Global Average Pooling"** *(shows how multiplying `8×8×32` features by the winning class's `32` FC weights highlights where the animal is).*
4. **Fixed-Point / INT8 Quantization (Why Zero Floating-Point Hardware)**
   - Search YouTube: **"Quantization Aware Training explained INT8"** *(explains how floating-point weights map to 8-bit integers + bit-shifts).*

### B. Primary Papers & Official Engineering Specs (For Deep Dives & Citations)
1. **MobileNetV2 (Inverted Residuals + Linear Bottlenecks — Pillar 1):** M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 4510–4520. [Online]. Available: https://arxiv.org/abs/1801.04381
2. **BranchyNet (Early-Exit CNNs — Pillar 3):** S. Teerapittayanon, B. McDanel, and H. T. Kung, "BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks," in *Proc. 23rd Int. Conf. Pattern Recognit. (ICPR)*, 2016, pp. 2464–2469. [Online]. Available: https://arxiv.org/abs/1709.01686
3. **Class Activation Mapping (CAM — Pillar 4):** B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, and A. Torralba, "Learning Deep Features for Discriminative Localization," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 2921–2929. [Online]. Available: https://arxiv.org/abs/1512.04150
4. **Dual-INT8 DSP48E1 Packing (2 MACs per DSP):** Y. Fu, E. Wu, A. Sirasao, S. Attia, K. Khan, and R. Wittig, "Deep Learning with INT8 Optimization on Xilinx Devices," Xilinx White Paper WP486, Apr. 2017. [Online]. Available: https://www.xilinx.com/support/documentation/white_papers/wp486-deep-learning-int8.pdf
5. **7-Series FPGA & Contest Spec:** AMD, *7 Series FPGAs Data Sheet: Overview (DS180)*, [Online]. Available: https://docs.amd.com/v/u/en-US/ds180_7Series_Overview; LSI Design Contest Committee, *30th LSI Design Contest Specification*, [Online]. Available: https://www.lsi-contest.com/shiyou_1e.html

---

## 4. Reading Order Inside This Repository

1. [HANDOFF.md](../HANDOFF.md) — Exact v3 verified metrics + locked v4 hardware/protocol spec (1-page source of truth).
2. [ARCHITECTURE_GUIDE.md](./ARCHITECTURE_GUIDE.md) — Plain-English module-by-module guide, 3-minute oral script, and Top-10 Judge Q&A.
3. [rtl/early_exit_cnn_top.v](../rtl/early_exit_cnn_top.v) & [rtl/mac_array_2px.v](../rtl/mac_array_2px.v) — Top-level Layer-ISA sequencer and Dual-INT8 DSP48E1 compute core.
