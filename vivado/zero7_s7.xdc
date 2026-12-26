## Gigafirm ZERO7 (AMD Spartan-7 XC7S25CSGA225-1) Official Constraints
## 30th LSI Design Contest in Hokkaido — Primary Target FPGA
## Pin locations verified verbatim from https://www.lsi-contest.com/using/Zero7.xdc
##
## Clock : 20 MHz crystal on B13 -> MMCME2_BASE -> 140.0 MHz sys_clk (parameterized via -generic)
## SPI0  : RPi 40-pin header SPI0 (up to 20 MHz Mode 0) — primary fast interface
## UART  : RPi 40-pin header GPIO14/15 (115,200 bps 8N1) — debug fallback

## 20 MHz On-Board Crystal Oscillator (Pin B13)
set_property -dict { PACKAGE_PIN B13   IOSTANDARD LVCMOS33 } [get_ports { clk_20m }];
create_clock -add -name clk_20m_pin -period 50.000 -waveform {0.000 25.000} [get_ports { clk_20m }];

## Controls: R4 = ZERO7 on-board button (rst_btn_n, RST_ACTIVE_LOW=1 default; polarity pending ZERO7 board verification)
##           C9 = rp_gpio25 (RPi pin 22, ee_enable, pull-up default ON; moved off B1/I2C1_SDA)
set_property -dict { PACKAGE_PIN R4    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { rst_btn_n }];
set_property -dict { PACKAGE_PIN C9    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { ee_enable }];

## RPi 40-pin Header SPI0 (Mode 0, 20 MHz): A6=MOSI(GPIO10), A7=MISO(GPIO9), A8=SCLK(GPIO11), D9=CE0(GPIO8), D8=DATA_READY(GPIO24, pin 18)
set_property -dict { PACKAGE_PIN A8    IOSTANDARD LVCMOS33 } [get_ports { spi_sclk }];
set_property -dict { PACKAGE_PIN D9    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { spi_cs_n }];
set_property -dict { PACKAGE_PIN A6    IOSTANDARD LVCMOS33 } [get_ports { spi_mosi }];
set_property -dict { PACKAGE_PIN A7    IOSTANDARD LVCMOS33 SLEW FAST } [get_ports { spi_miso }];
set_property -dict { PACKAGE_PIN D8    IOSTANDARD LVCMOS33 } [get_ports { data_ready }];

## RPi 40-pin Header UART Fallback: B6=GPIO14(RPi TXD -> FPGA RX), C7=GPIO15(RPi RXD <- FPGA TX)
set_property -dict { PACKAGE_PIN B6    IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { uart_rx }];
set_property -dict { PACKAGE_PIN C7    IOSTANDARD LVCMOS33 } [get_ports { uart_tx }];

## Status LEDs: R3=led_left, R2=led_right, B10=rp_gpio13/LED, N1=led_rgb (3.3V LVCMOS vs 5V WS2812B V_IH pending board verification)
set_property -dict { PACKAGE_PIN R3    IOSTANDARD LVCMOS33 } [get_ports { led_pred[0] }];
set_property -dict { PACKAGE_PIN R2    IOSTANDARD LVCMOS33 } [get_ports { led_pred[1] }];
set_property -dict { PACKAGE_PIN B10   IOSTANDARD LVCMOS33 } [get_ports { led_exit }];
set_property -dict { PACKAGE_PIN N1    IOSTANDARD LVCMOS33 } [get_ports { led_rgb }];

## 20 MHz SPI0 Mode 0 Timing Constraints (no blanket false_path on SPI pins; clean UG949 CDC)
create_clock -name spi_sclk_virt -period 50.000 -waveform {0.000 25.000}
set_input_delay  -clock spi_sclk_virt -max 10.000 [get_ports { spi_sclk spi_cs_n spi_mosi }]
set_input_delay  -clock spi_sclk_virt -min  0.000 [get_ports { spi_sclk spi_cs_n spi_mosi }]
set_clock_groups -asynchronous -group [get_clocks spi_sclk_virt] -group [get_clocks -of_objects [get_pins u_mmcm/CLKOUT0]]

set_output_delay -clock [get_clocks -of_objects [get_pins u_mmcm/CLKOUT0]] -max  4.000 [get_ports { spi_miso }]
set_output_delay -clock [get_clocks -of_objects [get_pins u_mmcm/CLKOUT0]] -min -1.000 [get_ports { spi_miso }]
set_multicycle_path 2 -setup -to [get_ports { spi_miso }]
set_multicycle_path 1 -hold  -to [get_ports { spi_miso }]
set_max_delay 12.000 -from [get_ports { spi_cs_n }] -to [get_ports { spi_miso }]

## Asynchronous I/O False Paths (human-rate / async UART, status LEDs, handshake)
set_false_path -from [get_ports { rst_btn_n ee_enable uart_rx }]
set_false_path -to   [get_ports { uart_tx data_ready led_pred[*] led_exit led_rgb }]

## Configuration Voltage
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
