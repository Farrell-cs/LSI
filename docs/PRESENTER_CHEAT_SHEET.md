# Ezo-Guard v4 — Plain-English Presenter Cheat Sheet (Hokkaido Finals)

This guide explains the entire project in plain English so you can deliver the **10-minute presentation** and handle **5 minutes of senior professor Q&A** with total confidence—even without a deep background in CNNs or FPGA design.

---

## 1. The 30-Second Elevator Pitch (Memorize This)

> "Our project, **Ezo-Guard v4**, is a tiny hardware AI chip built inside an AMD Spartan-7 FPGA (`ZERO7`) that recognizes four animals—**Cat, Dog, Deer, and Horse**—at **140 MHz** using **zero external DRAM** and **0.391 W**. Instead of spending the same time on every photo, it works like a **three-lane wildlife checkpoint**: easy photos finish early in **0.717 ms**, cluttered photos go through deeper residual layers in **1.217 ms**, and near-ties get a quick mirrored second look before the chip draws an on-chip bounding box and lights up an alert LED."

---

## 2. Plain-English Glossary (So No Buzzword Trips You Up)

| Term | Plain-English Meaning | Concrete Analogy |
| :--- | :--- | :--- |
| **CNN (Convolutional Neural Network)** | A stack of image filters that slides `3×3` or `1×1` windows over a `32×32` picture to spot edges, fur, ears, and antlers, then votes on the 4 animals. | Like checking a photo through layers of transparent stencils, from simple edges up to whole animal shapes. |
| **INT8 Quantization & QAT** | Instead of heavy 32-bit decimal numbers (FP32), every weight and pixel is stored as an 8-bit whole number (`-128` to `+127`). **QAT** means we trained the model while simulating this rounding so accuracy stays high. | Like measuring with millimeters instead of nanometers—4× smaller memory and much cheaper hardware math. |
| **PL-Only (Programmable Logic Only)** | 100% of the AI math runs in our custom Verilog circuits on the FPGA fabric—zero CPU cores, zero external DDR memory. | A dedicated custom calculator chip rather than software running on a general-purpose computer. |
| **Residual Layer-ISA (`prog_mem`)** | Instead of hardwiring one fixed CNN, our FPGA reads 64-bit instructions (like a tiny custom CPU for CNN layers) so you can change the network layers at runtime via `0x5A 0xC5` without rebuilding the chip. | Like a programmable player piano: swap the paper roll (`prog_mem`) to play a different CNN without rebuilding the piano. |
| **MobileNetV2 IRB + `OP_RES_ADD`** | An **Inverted Residual Block** expands channels (`64 → 192 → 64`) using cheap depthwise filters, then adds the original input back (`skip + proj`) so fine details aren't lost. | Keeping a photocopy of your original notes (`fm_skip`) and adding new highlights on top of it. |
| **DSP48E1 Dual-Weight Packing (WP486)** | Each Spartan-7 math block (`DSP48E1`) has a **25-bit pre-adder** (`D + A`) multiplied by an 18-bit input (`B`). We pack **two 8-bit weights** into `D + A` and multiply by **one shared 8-bit pixel** (`B`), doing **2 MACs per DSP** (32 DSPs = 64 MACs/cycle). | Multiplying two bills at once on one wide calculator display, then splitting the left and right halves of the answer. |
| **0-Bubble Broadcast Zero-Skip** | After ReLU, negative values become `0`, and `0 × weight = 0`. Our hardware keeps a bitmask of non-zero channels and jumps straight over the zeros, cutting `IMG 4` cycles by **27.6%** (`64,349` cycles saved) with **zero stall bubbles**. | Skipping blank pages in a workbook instead of turning each empty page one by one. |
| **3-Tier Anytime + H-Flip TTA** | Tier-1 checks if `top1 - top2 >= 68` (confident → stop early!). Tier-2 runs the deep residual blocks. If `top1 - top2 < 264` (still unsure), Tier-3 flips the photo left-to-right in hardware (`col = 31 - col`), runs again, averages both votes, and un-flips the output (`x = 7 - x`). | If you aren't sure whether a blurry roadside shadow is a dog or a deer, you tilt your head and take a second look. |
| **On-Chip Silicon CAM + 4B BBox** | Instead of shipping `4,121` bytes of raw feature maps off the chip, the FPGA reuses its existing classifier multiplier (`0` extra DSPs) to build an `8×8` heatmap (`64 B`) and `4 B` bounding box (`89 B` total—**46.3× smaller**). | Sending a thumbnail with a red box around the deer instead of mailing the entire raw camera sensor dump. |

---

## 3. Numbers to Know Cold (Quick Memory Card)

- **Contest Entry:** Class 1 (Image Classification: `cat / dog / deer / horse`, `32×32`) — **Level 3** (`XC7S25CSGA225-1` required).
- **Accuracy (Official Test Splits, Zero Test-Set Tuning):**
  - **CIFAR-4 (`4,000` test):** **`90.72%`** (Fast Exit `54.0%` @ `98.24%` accuracy when taken; TTA `17.08%`).
  - **STL-10 (`3,200` real photos):** **`81.41%`** (Dog jumped `+11.13%` from `61.62%` → **`72.75%`**; Deer **`89.25%`**).
- **Silicon Sign-Off (`Vivado 2026.1` @ `140.0 MHz`):**
  - **ZERO7 (`xc7s25csga225-1`):** `9,253` LUTs (`63.38%`), `9,578` FFs (`32.80%`), `42.5/45` BRAM36 (`94.44%`, `115.28 KB` weights), `32/80` DSP48E1 (`40.00%`).
  - **Timing:** `WNS = +0.063 ns` (**`141.24 MHz` Fmax**), `WHS = +0.029 ns`, `0` failing endpoints.
  - **Cleanliness:** **`0` DRC errors, `0` `REQP-1839/1840`, `0` `DPIP-1`, `0` methodology errors, `0` Unsafe CDC**.
  - **Power (Real SAIF Fanless `0 LFM`):** **`0.391 W`** (`29.7 °C` Tj).
  - **Secondary Zybo Z7-10 (`xc7z010clg400-1`):** Also closes **`140.0 MHz`** (`140.28 MHz`, `WNS +0.014 ns`, `0` DRC/`DPIP-1`, `0.565 W`).
- **Speed (Core vs. Real Wire-Speed I/O):**
  - **Core compute @ `140 MHz`:** Fast `0.717 ms` (`1,395 FPS`) · Deep `1.217 ms` (`822 FPS`) · C4 Avg **`1.142 ms` (`875 FPS`)** · STL-10 Avg **`1.333 ms` (`750 FPS`)**.
  - **Real End-to-End SPI0 (`20 MHz`, `89 B` Compact):** **`~415 FPS`** (including sending the `3,074 B` photo!).
  - **UART Debug (`115,200 bps`):** `~3.63 FPS` (`89 B`) / `~1.60 FPS` (`4,121 B`).

---

## 4. How to Handle Tough Judge Questions (Stay Calm & Honest)

1. **"Is STL-10 completely unseen?"**
   - **Answer honestly:** *"No—we disclose transparently that training used 19,000 CIFAR-4 train images, 1,800 STL-10 train images, 3,680 Oxford-IIIT Pet trainval images, and a ConvNeXt-Tiny teacher. Thresholds (`EE=68`, `TTA=264`) were selected strictly on held-out validation splits, and all headline numbers are measured on the official 4,000 CIFAR-4 and 3,200 STL-10 test splits."* *(Judges love scientific honesty!)*
2. **"Why didn't you include channel attention (ECA) or 64 DSPs?"**
   - **Answer with data:** *"We ran a controlled ablation: `without-ECA` scored `89.78% / 80.00%` vs `with-ECA` `89.60% / 79.78%`, so ECA did not clear our `+0.5%` gate and we omitted it. For DSPs, 32 explicitly pipelined `DSP48E1` primitives keep LUTs at `63.38%` and close `141.24 MHz` with `0` `DPIP-1` warnings; 64 DSPs would double fabric accumulators and hurt timing closure on XC7S25."*
3. **"Why is your STL-10 average latency slower than Deep-only?"**
   - **Answer honestly:** *"On CIFAR-4, 54% Fast Exit makes 3-Tier `6.2%` faster than Deep-only (`1.142 ms` vs `1.217 ms`) and `+1.57%` more accurate. On harder STL-10 photos, `28.66%` trigger Tier-3 TTA, so average latency rises `+9.5%` (`1.333 ms`) in exchange for `+1.75%` higher accuracy (`81.41%` vs `79.66%`). Fast Exit subsidizes the accuracy gain of TTA."*
4. **"How does your DSP48E1 packing work?"**
   - **Exact fact (do NOT mix up weights vs activations or 25 vs 27 bits!):** *"Each 7-series `DSP48E1` has a **25-bit** pre-adder (`D + A`) and an 18-bit `B` input. We pack **two 8-bit weights** into `D + A` (shifting `w_hi` left by 16 bits) and multiply by **one shared 8-bit activation** (`B`), with sign-bit carry correction on `P[15]`."*
5. **"Have you tested it on a physical ZERO7 board?"**
   - **If board hasn't arrived yet:** *"All board-less verification—`9/9` core XSim, `6/6` full `zero7_top` XSim with `20 MHz` SPI0 and `300 us` WS2812B-V5, `0` DRC/`0` `DPIP-1`/`0` Unsafe CDC, and SAIF fanless power—is complete; we parameterized `RST_ACTIVE_LOW` for `R4` and explicitly isolated physical `R4`/`N1`/watt-meter bench checks for board bring-up."* *(Once the board arrives, replace this with your real board photo and watt-meter number!)*
6. **"Why does `cam_shift=7` lower Oxford-Pet mIoU from `0.587` to `0.389`?"**
   - **Sharp insight:** *"At `cam_shift=5`, `25.06%` of CAM pixels clip to `0xFF`, inflating the bounding box so it accidentally overlaps large full-frame pet masks. Shifting to `cam_shift=7` cuts saturation `3.77×` (`6.64%`), sharpening the heatmap peak onto the animal's head/face—tighter than full-body trimaps, but much more informative visually and never saturated."*
