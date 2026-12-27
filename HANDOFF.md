# Project Handoff — Ezo-Guard v4 Phase 2 (30th LSI Design Contest in Hokkaido)

**Contest Category:** Class 1 (Image Classification: 4 classes `cat`/`dog`/`deer`/`horse`, `32x32` input) — **Level 3** (`XC7S25CSGA225-1` synthesis required).  
**Status:** Phase 2 Complete (M1 ML/QAT/BBox IoU, M2 RTL/XSim, M3a `XC7S25` `140.0 MHz` Closure, M3b Host/Dashboard Sync, and M4 SAIF Fanless Power/Methodology/CDC + Zybo Z7-10 Rebuild + Docs/PDF/PPTX/Submission Bundle Sync). Physical ZERO7 board-only checks remain marked `[PENDING PHYSICAL ZERO7 BOARD ARRIVAL]`.

---

## 1. Verified Phase 2 Metrics Summary (M1, M2, M3a & M3b)

- **Scaled Model (`sim/hex/model_meta.json`, `python/eval_bbox_iou.py`)**: `EarlyExitMobileNetV2` v4-Phase2 (`64-ch`: `conv1 3->32 pool`, `conv2 32->64 pool`, `conv3 64->64`, `IRB1 64->192->64`, `IRB2 64->256->64`, `17` ISA PCs `0..16`). Total footprint: **`118,048 B` (`115.28 KB`)** weights (`3,673` x 256-bit conv words = `114.78 KB` + `512 B` FC) and **`1,184`** conv biases (`32-bit`), 100% on-chip BRAM.
- **Controlled ML Ablations & Training Upgrades**:
  - **ECA (`k=3`) Gate**: `without-ECA` (`89.78%` CIFAR-4 / `80.00%` STL-10) outperformed `with-ECA` (`89.60%` / `79.78%`), so `OP_ECA` was omitted per the `>= +0.5%` gain gate.
  - **`l1_sparsity` Sweep (`0.0, 2e-3, 5e-3, 1e-2`)**: `2e-3` selected (ReLU sparsity `37.6%–73.9%` CIFAR-4, `35.5%–73.2%` STL-10).
  - **Teacher KD + QAT + Tuning**: Fine-tuned **`ConvNeXt-Tiny`** teacher (`98.20%` Val CIFAR-4 / `95.50%` Val STL-10) + Stage 3 QAT KD + EMA + MixUp/CutMix + anti-aliased `64->32` real-photo crops + `ev_vcf`/`ev_vsf` validation tuning (`DEF_EE_THR = 68`, `DEF_TTA_THR = 264`, `FC_SHIFT = 5`, `CAM_SHIFT_DELTA = 2` -> `CAM_SHIFT = 7`).
- **Official Test Accuracy (Zero Test-Set Leakage)**:
  - **CIFAR-4 Official Test (`4,000` imgs)**: **`90.72%`** (`+2.10%` vs Phase 1 `88.62%`), `EE=86.33%`, `Deep=89.15%`, `Combined no-TTA=89.18%`, `Exit=54.00%`, `TTA=17.08%`, `EE-taken acc=98.24%`, per-class `[84.50%, 90.10%, 93.10%, 95.20%]`.
  - **STL-10 Official Test Split (`3,200` real photos)**: **`81.41%`** (`+4.79%` vs Phase 1 `76.62%`), `EE=76.75%`, `Deep=79.66%`, `Combined no-TTA=79.75%`, `Exit=42.31%`, `TTA=28.66%`, `EE-taken acc=95.49%`, per-class `[77.25%, 72.75%, 89.25%, 86.38%]` (`Dog` **`+11.13%`** from `61.62% -> 72.75%`).
- **Oxford-IIIT Pet Trimap Ground-Truth BBox IoU (`annotations/test.txt`, `3,662` valid masks)**:
  - `delta=0` (`cam_shift=5`): `fg_mIoU=0.5871` (`71.63%` `>=0.5`), `0xFF` pixel sat **`25.06%`** (`99.89%` imgs).
  - `delta=1` (`cam_shift=6`): `fg_mIoU=0.4869` (`48.09%` `>=0.5`), `0xFF` pixel sat **`15.16%`** (`93.12%` imgs).
  - `delta=2` (`cam_shift=7`, exported): `fg_mIoU=0.3888` (`28.75%` `>=0.5`), `0xFF` pixel sat **`6.64%`** (`59.80%` imgs, `3.77x` reduction), `zero_cam=0.0%`, Pet classification acc `86.13%`.
- **XSim Performance @ `140.0 MHz` (`tb_early_exit_cnn.v` `9/9` bit-exact + `tb_zero7_top.v` `6/6` board-top pass)**:
  - Core compute: Fast Exit **`100,343` cyc (`0.717 ms` / `1,395 FPS`)** · Deep IRB **`170,424` cyc (`1.217 ms` / `822 FPS`, `1.70x` EE speedup)** · Tier-3 TTA **`330,449` cyc (`2.360 ms` / `424 FPS`)**.
  - 3-Tier Weighted Avg: **`159,913` cyc (`1.142 ms` / `875 FPS` core)** on CIFAR-4 (`-6.2%` vs Deep-only); **`186,636` cyc (`1.333 ms` / `750 FPS` core)** on STL-10 (`+9.5%` slower than Deep-only due to `28.66%` TTA rate).
  - End-to-End I/O Throughput: **`~415 FPS`** wire-speed @ `20 MHz` SPI0 (`89 B` Compact: `~504 FPS` Fast Exit, `~384 FPS` STL-10 avg; `~265 FPS` @ `10 MHz` SPI0); **`~3.63 FPS`** @ `115,200 bps` UART (`89 B` Compact); **`~1.60 FPS`** @ `115,200 bps` UART Full (`4,121 B`).
  - Zero-Skip (`IMG 4` single deep frame): `233,211 -> 168,862` cyc (**`-27.6%` / `64,349` net cyc saved**, `64,487` skipped taps) with **`0` `!nz_valid_r` bubbles**.
  - RTL Pipelining Monitors: `OP_RES_ADD` pipelined (`N+2 = 514` cyc for 512 words), `PC=3` `ee_head` skipped in 1 cyc on `tta_pass=1`, pipelined 1-ch/cyc CAM (`4,420` cyc), `mac_array_2px` `32` `DSP48E1` primitives (`4-cyc` pipe), `wb_postproc_8` 6-stage pipe + signed MaxPool + 5-bit `cfg_shift`.
- **Vivado 2026.1 Post-Route (`xc7s25csga225-1`, `zero7_top` @ `140.0 MHz`)**:
  - **Resources**: `9,253 / 14,600` Slice LUTs (**`63.38%`**: `8,996` Logic, `252` LUTRAM, `5` SRL), `9,578 / 29,200` FFs (**`32.80%`**, `0` latches), `42.5 / 45` BRAM36 (**`94.44%`**: `41 RAMB36E1 + 3 RAMB18E1`), `32 / 80` DSP48E1 (**`40.00%`**).
  - **Timing**: `WNS = +0.063 ns` (**`Fmax = 141.24 MHz`**), `WHS = +0.029 ns`, `WPWS = +2.321 ns`, `0 / 32,508` failing endpoints (`clk_mmcm_out` `7.143 ns`), active `spi_miso` STA; critical path is `4` logic levels (`6.876 ns`) on `fm_a_bram_reg_1 -> u_wb/dst_wr_data_reg[26]`.
  - **DRC (`vivado/drc_xc7s25csga225.rpt`)**: **`0` DRC Errors**, **`0` `REQP-1839/1840`**, and **`0` `DPIP-1`** DSP48E1 warnings.
  - **SAIF-Annotated Fanless Power (`vivado/power_xc7s25csga225.rpt`)**: **`0.391 W`** total (`0.326 W` dynamic [`MMCM=0.111 W`, `BRAM=0.106 W`, `Signals=0.037 W`, `Clocks=0.030 W`, `Logic=0.029 W`, `DSP=0.011 W`, `I/O <0.001 W`] + `0.065 W` static; down from `0.560 W` vectorless), `Effective ThetaJA = 12.0 C/W`, **`Tj = 29.7 C`**, `Max Ambient = 80.3 C`, `Confidence Level: Medium` (`5,533 / 29,513` nets matched from `6,500 us` XSim `tb_zero7_top` SAIF Suites 1–3; fanless ZERO7 `0 LFM`, `heatsink=none`, `board_layers=4to7`, `board=small`, `ambient_temp=25.0 C`).
  - **Methodology & CDC (`vivado/methodology_xc7s25csga225.rpt`, `cdc_xc7s25csga225.rpt`)**: **`0` methodology errors / `0` critical warnings** (`62` info/warning checks: `44 SYNTH-6`, `13 SYNTH-9`, `2 TIMING-24`, `1 TIMING-47`, `1 LUTAR-1`, `1 ULMTCS-1` `7.92%` control sets); **`0` Unsafe / `0` Unknown CDC** (`3` Safe endpoints under `No Common Primary Clock` / `False Path`, `1` `No ASYNC_REG` warning).
  - **Zybo Z7-10 (`xc7z010clg400-1`, `zybo_top` @ `140.0 MHz` via `-generic`)**: `9,001 / 17,600` LUTs (`51.14%`), `9,490 / 35,200` FFs (`26.96%`), `42.5 / 60` BRAM36 (`70.83%`: `41 RAMB36E1 + 3 RAMB18E1`), `32 / 80` DSP48E1 (`40.00%`); **`WNS = +0.014 ns` (`Fmax = 140.28 MHz`)**, `WHS = +0.029 ns`, `WPWS = +2.000 ns`, `0 / 32,308` failing endpoints; `0` DRC errors, `0` `REQP-1839/1840`, `0` `DPIP-1` (expected PL-only `ZPS7-1` note); **`0.565 W`** (`0.464 W` dyn + `0.101 W` stat, `ThetaJA = 11.5 C/W`, `Tj = 31.5 C`, `Confidence: Medium`).

---

## 2. Verified File Inventory

- **RTL (`rtl/*.v`)**: `early_exit_cnn_top.v`, `zero7_top.v`, `zybo_top.v`, `conv_layer_ctrl.v`, `mac_array_2px.v`, `line_buffer_4bank.v`, `wb_postproc_8.v`, `early_exit_head.v`, `result_streamer.v`, `ws2812b_driver.v`, `spi_slave.v`, `uart_rx.v`, `uart_tx.v`.
- **Constraints & Build (`vivado/`)**: `zero7_s7.xdc` (`ee_enable -> C9`, `data_ready -> D8`, `spi_miso -> A7` tri-state, active `20 MHz` SPI constraints), `zybo_z7_10.xdc`, `synth_spartan7.tcl`, `impl_zybo_z7.tcl`, `zero7_top_xc7s25.bit`, `*_xc7s25csga225.rpt`, `methodology_xc7s25csga225.rpt`, `cdc_xc7s25csga225.rpt`, `*_xc7z010clg400.rpt`.
- **Verification (`sim/`, `tests/`)**:
  - `sim/tb_early_exit_cnn.v`: `9/9` golden core suites (`100%` bit-exact, `4,096 B` FM & `64 B` CAM, `0` `!nz_valid_r` bubbles, `514`-cyc `OP_RES_ADD`, `tta_pass=1` `PC=3` skip, `4,420`-cyc CAM).
  - `sim/tb_zero7_top.v`: `6/6` board-top suites (`1'bz` MISO, `20 MHz` SPI0 Compact `89 B` & Full `4,121 B`, `CS_N` abort recovery, WS2812B-V5 `300/650/1250 ns + 300 us` + `low_conf` `0x040404` LED gating, `CLKS_PER_BIT=1215` UART).
  - `tests/test_rpi5_ezo_guard.py`: **`15/15`** unit tests pass (INT8 `(b - 128) & 0xFF` quantization, 1:1 center-crop, CLI flags, `4,121 B` Full FM parsing, `low_conf` alert gating, `DATA_READY` retry handling); `ruff check` clean.
- **Host & Demo (`scripts/`, `dashboard/`)**:
  - `scripts/rpi5_ezo_guard.py`: RPi 5 SPI0 + UART host (`140 MHz`, `PKT_FULL_LEN=4121`, `--sim`, `--spi`, `--uart`, `--compact`, `--full-fm`, `--ready-gpio`, `--batch`, `--camera`).
  - `dashboard/index.html`, `app.js`, `styles.css`, `mock_data.json`: WebSerial X-Ray dashboard synced to `140 MHz`, `64` ch, `cam_shift=7`.
- **Diagrams (`diagrams/`)**: `01-rtl-block-diagram.{html,png}`, `02-early-exit-fsm.{html,png}`, `03-bram-dsp-dataflow.{html,png}`.
- **Docs & Deliverables (`docs/`, `slides/`, `submission/`)**:
  - `docs/ARCHITECTURE_GUIDE.md` (10-min presentation script + 5-min Q&A playbook).
  - `docs/lsi_contest_summary.md` & `submission/LSI_Contest_30th_Final_Report.pdf`.
  - `docs/build_academic_pptx.js` -> `docs/LSI_Contest_EarlyExit_CNN.pptx` & `submission/LSI_Contest_EarlyExit_CNN.pptx` (10 slides, synced).
  - `slides/index.html` (10-slide web deck).
  - `submission/`: Contest bundle (`LSI_Contest_30th_Final_Report.pdf`, `LSI_Contest_EarlyExit_CNN.pptx`, `zero7_top_xc7s25.bit`, all `*_xc7s25csga225.rpt`, `methodology_xc7s25csga225.rpt`, `cdc_xc7s25csga225.rpt`, `*_xc7z010clg400.rpt`, XDCs, `synth_spartan7.tcl`, `impl_zybo_z7.tcl`).

---

## 3. Physical Bring-Up Checklist — [PENDING PHYSICAL ZERO7 BOARD ARRIVAL]

1. **Reset & LED Pin Verification**: Flash `submission/zero7_top_xc7s25.bit` onto the physical ZERO7 board, verify `R4` reset polarity (`RST_ACTIVE_LOW = 1` default, configurable to `0`), and confirm `N1` WS2812B-V5 latches cleanly at `3.3V` LVCMOS vs `5V` `V_IH` (`0.7 * VDD = 3.5V`).
2. **SPI0 & Host Integration**: Connect RPi 5 (`C9` `ee_enable`, `D8` `data_ready`, `A6/A7/A8/D9` SPI0) and run `python3 scripts/rpi5_ezo_guard.py --spi --compact --batch sim/hex` at `20 MHz` (fallback `10 MHz` if jumper wire ringing occurs).
3. **Bench Measurements & Final Submission**: Record real USB watt-meter power, fanless steady-state temperature, board photo, and 30-second backup demo video; insert board photo into `submission/LSI_Contest_30th_Final_Report.pdf` before submission (`31 Jan 2027` report / `5 Mar 2027` finals).
