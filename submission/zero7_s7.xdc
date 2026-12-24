## Gigafirm ZERO7 (AMD Spartan-7 XC7S25CSGA225-1) Official Constraints
## 30th LSI Design Contest in Hokkaido — Primary Target FPGA
## Pin locations verified verbatim from https://www.lsi-contest.com/using/Zero7.xdc
##
## Clock : 20 MHz crystal on B13 -> MMCME2_BASE -> 100 MHz / 125 MHz sys_clk
## SPI0  : RPi 40-pin header SPI0 (up to 20 MHz Mode 0) — primary fast interface
## UART  : RPi 40-pin header GPIO14/15 (115,200 bps 8N1) — debug fallback

## 20 MHz On-Board Crystal Oscillator (Pin B13)
set_property -dict { PACKAGE_PIN B13   IOSTANDARD LVCMOS33 } [get_ports { clk_20m }];
create_clock -add -name clk_20m_pin -period 50.000 -waveform {0.000 25.000} [get_ports { clk_20m }];

## Controls: R4 = ZERO7 on-board button (rst_btn_n), B1 = rp_gpio2 (ee_enable, pull-up default ON)
set_property -dict { PACKAGE_PIN R4    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { rst_btn_n }];
set_property -dict { PACKAGE_PIN B1    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { ee_enable }];

## RPi 40-pin Header SPI0 (Mode 0, 20 MHz): A6=MOSI(GPIO10), A7=MISO(GPIO9), A8=SCLK(GPIO11), D9=CE0(GPIO8)
set_property -dict { PACKAGE_PIN A8    IOSTANDARD LVCMOS33 } [get_ports { spi_sclk }];
set_property -dict { PACKAGE_PIN D9    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { spi_cs_n }];
set_property -dict { PACKAGE_PIN A6    IOSTANDARD LVCMOS33 } [get_ports { spi_mosi }];
set_property -dict { PACKAGE_PIN A7    IOSTANDARD LVCMOS33 } [get_ports { spi_miso }];

## RPi 40-pin Header UART Fallback: B6=GPIO14(RPi TXD -> FPGA RX), C7=GPIO15(RPi RXD <- FPGA TX)
set_property -dict { PACKAGE_PIN B6    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { uart_rx }];
set_property -dict { PACKAGE_PIN C7    IOSTANDARD LVCMOS33 } [get_ports { uart_tx }];

## Status LEDs: R3=led_left, R2=led_right, B10=rp_gpio13/LED, N1=led_rgb
set_property -dict { PACKAGE_PIN R3    IOSTANDARD LVCMOS33 } [get_ports { led_pred[0] }];
set_property -dict { PACKAGE_PIN R2    IOSTANDARD LVCMOS33 } [get_ports { led_pred[1] }];
set_property -dict { PACKAGE_PIN B10   IOSTANDARD LVCMOS33 } [get_ports { led_exit }];
set_property -dict { PACKAGE_PIN N1    IOSTANDARD LVCMOS33 } [get_ports { led_busy }];

## Asynchronous I/O False Paths (all inputs 2/3-FF synchronized inside RTL)
set_false_path -from [get_ports { rst_btn_n ee_enable spi_sclk spi_cs_n spi_mosi uart_rx }]
set_false_path -to   [get_ports { spi_miso uart_tx led_pred[*] led_exit led_busy }]

## Configuration Voltage
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
