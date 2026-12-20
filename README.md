# Pure-PL INT8 Early-Exit CNN Accelerator with Live X-Ray CAM

This project implements a 100% Programmable Logic (PL) 6-layer INT8 Early-Exit CNN with Xilinx WP486 Dual-INT8 DSP48E1 packing and live Class Activation Mapping (CAM) for the **30th LSI Design Contest in Hokkaido** (4-class image classification: Cat, Dog, Deer, Horse). It targets both the **AMD Spartan-7 ZERO7 (`xc7s25csga225-1`)** contest FPGA and the **Digilent Zybo Z7-10 (`xc7z010clg400-1`)** prototype board with zero Zynq PS7 compute dependencies.

## Verified Metrics Snapshot

| Metric | Verified Result | Source |
| :--- | :--- | :--- |
| **CIFAR-4 Full Test (4,000 imgs, INT8)** | **86.48%** combined (0.00% drop), **50.98%** Fast Exit | `sim/hex/model_meta.json` |
| **STL-10 Real Photos (3,200 imgs, INT8)** | **74.72%** combined (+0.19% gain), **41.72%** Fast Exit | `sim/hex/model_meta.json` |
| **Inference Latency & Speedup** | **187,857 cyc** Fast vs **361,249 cyc** Deep (**1.92x**, 1.503 / 2.890 ms @ 125 MHz) | Vivado 2026.1 XSim (4/4 suites) |
| **Post-Route Utilization (Zybo / S7-25\*)** | **5,202** LUTs (35.6% S7), **3,775** FFs (12.9%), **16** DSP48E1 (20.0%), **34.5** BRAM36 (76.7%) | `vivado/util_xc7z010clg400.rpt` |
| **Post-Route Timing & Power @ 125 MHz** | **WNS +0.170 ns** (`Fmax = 127.7 MHz`), **0.293 W** (28.4 °C, 0.64 mJ/frame) | `vivado/timing_*.rpt`, `power_*.rpt` |

*\*Full post-route sign-off completed on `xc7z010clg400-1` @ 125 MHz with 0 errors and 0 routing warnings; `xc7s25csga225-1` percentages map directly from the identical 7-series PL-only netlist pending local Spartan-7 device-pack installation.*

---

## 3-Step Operator Guide

### Step 1 — Run Spartan-7 Synthesis Report (After Installing Spartan-7 Device Pack)
Local Vivado 2026.1 currently omits the `spartan7` device pack. To generate the mandatory `xc7s25csga225-1` synthesis report:
1. Open **AMD Unified Installer / Vivado Add Design Tools or Devices**, sign in to your AMD account, and install **Spartan-7** device support.
2. Run the automated synthesis and archive script from PowerShell:
   ```powershell
   .\scripts\run_spartan7_synth.ps1
   ```
   This verifies `xc7s25csga225-1` availability, runs `vivado/synth_spartan7.tcl`, and copies `util_xc7s25csga225.rpt` and `timing_xc7s25csga225.rpt` directly into `submission/`.

### Step 2 — Wire Zybo Z7-10 Pmod JE & Launch Live X-Ray Demo
Wire a 3.3V USB-TTL UART adapter (or Digilent Pmod USBUART) to **Pmod Header JE** (`115,200 bps 8N1`):

| Zybo Z7-10 Pin | FPGA Port | Direction | Connect To (USB-TTL / Pmod USBUART) |
| :--- | :--- | :--- | :--- |
| **JE Pin 2 (`W16`)** | `uart_tx` | Output | **RXD** (Host receives 2,065 B CAM packet) |
| **JE Pin 3 (`J15`)** | `uart_rx` | Input (`PULLUP`) | **TXD** (Host sends `0x5AA5` image / `0x5AB5` THR) |
| **JE Pin 5 (`GND`)** | `GND` | Common | **GND** |

Board controls (`vivado/zybo_z7_10.xdc`):
- **Switches**: `SW0` (`G15`) UP = Early-Exit enabled; `SW1` (`P15`) UP = Run (DOWN = Active-Low Reset).
- **LEDs**: `LD0..LD1` (`M14`/`M15`) = Predicted class (`00` Cat, `01` Dog, `10` Deer, `11` Horse); `LD2` (`G14`) = Fast Exit taken; `LD3` (`D18`) = Core busy.

Connect the Zybo Z7-10 JTAG USB cable and run:
```powershell
.\scripts\start_demo.ps1 -Program
```
This programs `vivado/fpga_board_top_zybo_z7.bit` over JTAG, serves the dashboard at `http://localhost:8080/dashboard/` (required by WebSerial), and opens it in your browser. Click **Connect FPGA**, drop any photo or capture a webcam snapshot, sweep the live `0x5A 0xB5` threshold slider, and toggle Noise / Blur / Occlusion stress tests.

### Step 3 — Submit Package & Prepare Contest Presentation
1. **Final Submission Deadline — 31 Jan 2027**: Email the contents of `submission/` to **`support@LSI-contest.com`** (and monitor official organizer updates on the contest Slack workspace):
   - `submission/LSI_Contest_30th_Final_Report.pdf` (black-and-white academic report with embedded Figures 1–3)
   - `submission/LSI_Contest_EarlyExit_CNN.pptx` (10-slide presentation deck)
   - `submission/util_xc7z010clg400.rpt`, `timing_xc7z010clg400.rpt`, `power_xc7z010clg400.rpt` (plus `util_xc7s25csga225.rpt` & `timing_xc7s25csga225.rpt` after Step 1)
   - `submission/zybo_z7_10.xdc`, `zero7_s7.xdc`, `synth_spartan7.tcl`
2. **Presentation Day — 5 Mar 2027 (Hokkaido)** Checklist:
   - Strictly **10 slides max** (verified: `docs/LSI_Contest_EarlyExit_CNN.pptx` and `slides/index.html` both contain exactly 10 slides) for the 10-minute talk + 5-minute Q&A.
   - Leave **Slide 10 (Conclusions & References)** on screen during Q&A.
   - Keep `http://localhost:8080/dashboard/` open in Chrome/Edge for live unseen contest-day photo judging.

---

## Repository Layout

- `rtl/` — Pure-PL Verilog-2001 accelerator (`mac_array_32.v`, `conv_layer_ctrl.v`, `early_exit_head.v`, `result_streamer.v`, `early_exit_cnn_top.v`, `fpga_board_top.v`).
- `python/` — Public CIFAR-4 + STL-10 QAT training and bit-exact hex export (`train_export.py`).
- `sim/` — XSim 4-suite testbench (`tb_early_exit_cnn.v`), golden outputs, and `.hex` memory files.
- `vivado/` — Post-route reports, bitstream, JTAG programmer, XDC pinouts, and synthesis scripts.
- `dashboard/` — Zero-dependency WebSerial X-Ray CAM dashboard (`index.html`, `app.js`, `styles.css`, `mock_data.json`).
- `diagrams/` — Monochrome RTL, FSM, and BRAM/DSP dataflow diagrams (HTML + 2x PNG).
- `docs/` & `slides/` — Technical summary, 10-slide PPTX builder/deck, and 10-slide HTML deck.
- `scripts/` — Turnkey PowerShell automation (`run_spartan7_synth.ps1`, `start_demo.ps1`).
- `submission/` — Ready-to-email contest bundle.
