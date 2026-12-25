# CNN Project Rules (30th LSI Design Contest)

## Layout
- `rtl/`: Pure-PL 64-bit Layer-ISA INT8 Early-Exit CNN Verilog sources.
- `sim/`: XSim testbenches (`tb_early_exit_cnn.v`) and golden hex fixtures (`sim/hex/`).
- `vivado/`: Target XDCs (`zero7_s7.xdc`, `zybo_z7_10.xdc`), batch TCL (`synth_spartan7.tcl`, `impl_zybo_z7.tcl`), and utilization/timing reports.
- `python/`, `dashboard/`, `scripts/`: Quantization/export scripts, WebSerial X-Ray UI, JTAG demo runner.
- `submission/`: Final contest bundle — do NOT overwrite verified bitstreams, PDFs, or reports unless explicitly requested.
- Ignore generated/temp files: `.venv/`, `.Xil/`, `xsim.dir/`, `xvlog.pb`.

## Targets & Constraints
- Contest board: AMD Spartan-7 ZERO7 (`xc7s25csga225-1`, 100.0 MHz, 0 Zynq PS7 compute dependencies).
- Prototype board: Digilent Zybo Z7-10 (`xc7z010clg400-1`, 100.0 MHz).
- Reference spec: `HANDOFF.md`.

## Verify Commands
- Fast RTL check (7/7 suites): `xvlog rtl/*.v sim/tb_early_exit_cnn.v; xelab tb_early_exit_cnn -s tb_sim; xsim tb_sim -R`
- Post-route builds: `vivado -mode batch -source vivado/synth_spartan7.tcl` and `vivado -mode batch -source vivado/impl_zybo_z7.tcl`
- Python lint: `ruff check python/ scripts/`
