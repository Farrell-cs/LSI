create_clock -period 10.000 -name sys_clk [get_ports clk]
set_input_delay  -clock sys_clk 2.0 [get_ports {rst_n ee_enable uart_rx}]
set_output_delay -clock sys_clk 2.0 [get_ports {uart_tx led_pred[*] led_exit led_busy}]
