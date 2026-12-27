## Digilent Zybo Z7-10 (xc7z010clg400-1) Board Constraints
## 100% PL-Only Early-Exit CNN Accelerator (Zero Zynq PS7 dependencies)
##
## Clock:  125 MHz PL oscillator on K17 (period = 8.000 ns) -> MMCM 140.0 MHz sys_clk
## UART:   115,200 bps 8N1 on Pmod JE (CLKS_PER_BIT = 1215 @ 140 MHz -> 0.02% error)
##         Pinout matches Digilent Pmod USBUART (Type 4):
##           JE Pin 2 (W16) = Pmod RXD <- FPGA uart_tx
##           JE Pin 3 (J15) = Pmod TXD -> FPGA uart_rx

## 125 MHz PL System Clock
set_property -dict { PACKAGE_PIN K17   IOSTANDARD LVCMOS33 } [get_ports { clk }];
create_clock -add -name sys_clk_pin -period 8.000 -waveform {0.000 4.000} [get_ports { clk }];

## Slide Switches (sw[0] = Early-Exit Enable, sw[1] = Active-Low Reset: UP=run, DOWN=reset)
set_property -dict { PACKAGE_PIN G15   IOSTANDARD LVCMOS33 } [get_ports { ee_enable }];
set_property -dict { PACKAGE_PIN P15   IOSTANDARD LVCMOS33 } [get_ports { rst_n }];

## Pmod Header JE -> Digilent Pmod USBUART (115,200 bps 8N1)
set_property -dict { PACKAGE_PIN W16   IOSTANDARD LVCMOS33 } [get_ports { uart_tx }];
set_property -dict { PACKAGE_PIN J15   IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { uart_rx }];

## Onboard User LEDs
set_property -dict { PACKAGE_PIN M14   IOSTANDARD LVCMOS33 } [get_ports { led_pred[0] }];
set_property -dict { PACKAGE_PIN M15   IOSTANDARD LVCMOS33 } [get_ports { led_pred[1] }];
set_property -dict { PACKAGE_PIN G14   IOSTANDARD LVCMOS33 } [get_ports { led_exit }];
set_property -dict { PACKAGE_PIN D18   IOSTANDARD LVCMOS33 } [get_ports { led_busy }];

## Asynchronous I/O False Paths (2-FF synchronized switches/UART and human-rate LEDs)
set_false_path -from [get_ports { rst_n ee_enable uart_rx }]
set_false_path -to   [get_ports { uart_tx led_pred[*] led_exit led_busy }]

## Configuration Voltage
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
