# Programmable Layer-ISA INT8 Early-Exit CNN Accelerator with Live CAM

100% Programmable Logic (PL) **64-bit Layer-ISA** INT8 Early-Exit CNN targeting the **30th LSI Design Contest in Hokkaido** (4-class classification: Cat, Dog, Deer, Horse). Verified post-route at **100.0 MHz** with DRC-clean bitstreams on both **Gigafirm ZERO7 (`xc7s25csga225-1`)** and **Digilent Zybo Z7-10 (`xc7z010clg400-1`)**.

## Verified v3 Metrics

| Metric | Verified Result |
|---|---|
| **CIFAR-4 Full Official Test (`4,000` imgs, INT8)** | **87.12%** combined (`-0.10%` drop), **52.62%** Fast Exit (`97.20%` EE-taken acc) |
| **STL-10 Real Photos (`3,200` imgs, INT8)** | **75.91%** combined (`0.00%` drop), **43.72%** Fast Exit (`90.71%` EE-taken acc) |
| **Latency @ `100.0 MHz` (XSim 7/7 Suites)** | **`59,057` cyc (`0.591 ms` / `1,693 FPS`)** Fast vs **`84,914` cyc (`0.849 ms` / `1,178 FPS`)** Deep |
| **Zero-Skip Savings (`0x5A 0xD5`)** | **`-22.9%`** cycles on `IMG 5` (`115,096 -> 88,710`, `26,386` cyc saved, bit-exact) |
| **ZERO7 Post-Route (`xc7s25csga225-1`)** | **`6,790` LUT (`46.51%`)**, `7,107` FF (`24.34%`), **`32` DSP48E1 (`40.0%`)**, **`22/45` BRAM (`48.89%`)**, **`WNS +0.338 ns`** (`Fmax 103.5 MHz`), **`0.347 W`** |
| **Zybo Z7-10 Post-Route (`xc7z010clg400-1`)** | **`6,776` LUT (`38.50%`)**, `7,090` FF (`20.14%`), **`32` DSP48E1 (`40.0%`)**, **`22/60` BRAM (`36.67%`)**, **`WNS +0.258 ns`** (`Fmax 102.6 MHz`), **`0.378 W`** |

## Quick Commands

```powershell
# 1. XSim 7-suite verification (10 golden images, zero-skip, SPI0, UART, THR, !busy, live ISA reload)
xvlog rtl/*.v sim/tb_early_exit_cnn.v
xelab tb_early_exit_cnn -s tb_sim
xsim tb_sim -R

# 2. Post-route Vivado 2026.1 builds & bitstreams (unified 100.0 MHz)
vivado -mode batch -source vivado/synth_spartan7.tcl
vivado -mode batch -source vivado/impl_zybo_z7.tcl

# 3. Flash Zybo Z7-10 over JTAG & launch live WebSerial X-Ray dashboard
.\scripts\start_demo.ps1 -Program
```

## Board Pinouts (`vivado/zero7_s7.xdc` & `vivado/zybo_z7_10.xdc`)

- **ZERO7 (`xc7s25csga225-1`)**: `B13` `20 MHz` crystal (-> `100 MHz` MMCM), RPi SPI0 `A8` `SCLK` / `D9` `CS_N` / `A6` `MOSI` / `A7` `MISO`, UART fallback `B6` `RX` / `C7` `TX`, `R4` `RST_N`, `B1` `EE_EN`, LEDs `R3/R2` (`pred`), `B10` (`exit`), `N1` (`busy`).
- **Zybo Z7-10 (`xc7z010clg400-1`)**: `K17` `125 MHz` (-> `100 MHz` MMCM), Pmod JE UART `W16` `TX` -> RXD / `J15` `RX` <- TXD / Pin 5 `GND`, `SW0` (`G15`) `EE_EN`, `SW1` (`P15`) `RST_N`, LEDs `M14/M15/G14/D18`.

## Submission & Key Docs

- **`submission/`**: Ready-to-email bundle for `support@LSI-contest.com` (31 Jan 2027) containing `LSI_Contest_30th_Final_Report.pdf` (B&W academic PDF), `LSI_Contest_EarlyExit_CNN.pptx` (10 slides), `zero7_top_xc7s25.bit`, `*_xc7s25csga225.rpt`, `*_xc7z010clg400.rpt`, XDCs, and `synth_spartan7.tcl`.
- **`HANDOFF.md`**: Complete technical specification (64-bit ISA, memory packing, byte protocol, reports).
- **`docs/ARCHITECTURE_GUIDE.md`**: Plain-English walkthrough, 3-minute presentation script, and Top-10 Judge Q&A.
- **`slides/index.html`**: 10-slide interactive HTML presentation deck matching the `.pptx`.
