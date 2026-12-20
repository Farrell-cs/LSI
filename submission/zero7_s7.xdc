## AMD Spartan-7 ZERO7 Board (xc7s25csga225-1) Constraints
## 30th LSI Design Contest in Hokkaido — Mandatory Target FPGA
##
## Clock:  100 MHz system clock (period = 10.000 ns)
## UART:   115,200 bps 8N1 (override generic CLKS_PER_BIT = 868 -> 0.006% error)
##
## NOTE: Official Gigafirm ZERO7 package pin locations (Raspberry Pi 40-pin GPIO
## header UART + onboard oscillator/LEDs) are distributed via the contest portal's
## Zero7.xdc / ZERO7 FPGA Connection Table. The Bank 14/34 HR LVCMOS33 pins below
## are valid XC7S25CSGA225-1 locations for standalone synthesis/implementation;
## replace PACKAGE_PIN values with the official contest Zero7.xdc before bitstream
## generation on physical ZERO7 hardware.

## 100 MHz System Clock (Bank 14 MRCC pin M9 on XC7S25CSGA225)
set_property -dict { PACKAGE_PIN M9    IOSTANDARD LVCMOS33 } [get_ports { clk }];
create_clock -add -name sys_clk_pin -period 10.000 -waveform {0.000 5.000} [get_ports { clk }];

## Control Inputs (Active-Low Reset & Early-Exit Enable)
set_property -dict { PACKAGE_PIN B1    IOSTANDARD LVCMOS33 } [get_ports { rst_n }];
set_property -dict { PACKAGE_PIN B2    IOSTANDARD LVCMOS33 } [get_ports { ee_enable }];

## UART Interface (115,200 bps 8N1 — map to RPi GPIO14/15 per ZERO7 Connection Table)
set_property -dict { PACKAGE_PIN A2    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { uart_rx }];
set_property -dict { PACKAGE_PIN A3    IOSTANDARD LVCMOS33 } [get_ports { uart_tx }];

## Status LEDs
set_property -dict { PACKAGE_PIN C1    IOSTANDARD LVCMOS33 } [get_ports { led_pred[0] }];
set_property -dict { PACKAGE_PIN C2    IOSTANDARD LVCMOS33 } [get_ports { led_pred[1] }];
set_property -dict { PACKAGE_PIN D1    IOSTANDARD LVCMOS33 } [get_ports { led_exit }];
set_property -dict { PACKAGE_PIN D2    IOSTANDARD LVCMOS33 } [get_ports { led_busy }];

## Asynchronous I/O False Paths
set_false_path -from [get_ports { rst_n ee_enable uart_rx }]
set_false_path -to   [get_ports { uart_tx led_pred[*] led_exit led_busy }]

## Configuration Voltage
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
