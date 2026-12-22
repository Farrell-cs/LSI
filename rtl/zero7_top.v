`timescale 1ns / 1ps

// Primary Contest Board Top-Level: Gigafirm ZERO7 (AMD Spartan-7 XC7S25CSGA225-1)
// Synthesizes 100 MHz (or 125 MHz) internal clock from ZERO7's 20 MHz crystal (pin B13)
// via MMCME2_BASE, with 20 MHz RPi SPI0 slave primary interface + 115,200 bps UART fallback.
module zero7_top #(
    parameter real    CLKOUT_DIV   = 10.0,  // 1000 MHz VCO / 10.0 = 100.0 MHz
    parameter integer CLKS_PER_BIT = 868    // 100 MHz / 115,200 = 868 (0.006% baud error)
) (
    input  wire       clk_20m,
    input  wire       rst_btn_n,
    input  wire       ee_enable,

    input  wire       spi_sclk,
    input  wire       spi_cs_n,
    input  wire       spi_mosi,
    output wire       spi_miso,

    input  wire       uart_rx,
    output wire       uart_tx,

    output wire [1:0] led_pred,
    output wire       led_exit,
    output wire       led_busy
);

    wire clk_fb;
    wire clk_mmcm_out;
    wire sys_clk;
    wire mmcm_locked;

    // 20 MHz crystal -> 1000 MHz VCO -> 100 MHz (or 125 MHz) system clock
    MMCME2_BASE #(
        .BANDWIDTH          ("OPTIMIZED"),
        .CLKFBOUT_MULT_F    (50.0),
        .CLKIN1_PERIOD      (50.0),
        .CLKOUT0_DIVIDE_F   (CLKOUT_DIV),
        .DIVCLK_DIVIDE      (1),
        .STARTUP_WAIT       ("FALSE")
    ) u_mmcm (
        .CLKIN1   (clk_20m),
        .CLKFBIN  (clk_fb),
        .CLKFBOUT (clk_fb),
        .CLKOUT0  (clk_mmcm_out),
        .LOCKED   (mmcm_locked),
        .PWRDWN   (1'b0),
        .RST      (1'b0),
        .CLKOUT0B (), .CLKOUT1 (), .CLKOUT1B (), .CLKOUT2 (), .CLKOUT2B (),
        .CLKOUT3  (), .CLKOUT3B (), .CLKOUT4 (), .CLKOUT5 (), .CLKOUT6 (),
        .CLKFBOUTB ()
    );

    BUFG u_clk_bufg (
        .I (clk_mmcm_out),
        .O (sys_clk)
    );

    wire raw_rst_n = rst_btn_n & mmcm_locked;

    (* ASYNC_REG = "TRUE" *) reg rst_sync1, rst_sync2;
    (* ASYNC_REG = "TRUE" *) reg ee_sync1,  ee_sync2;

    always @(posedge sys_clk or negedge raw_rst_n) begin
        if (!raw_rst_n) begin
            rst_sync1 <= 1'b0;
            rst_sync2 <= 1'b0;
        end else begin
            rst_sync1 <= 1'b1;
            rst_sync2 <= rst_sync1;
        end
    end

    always @(posedge sys_clk) begin
        ee_sync1 <= ee_enable;
        ee_sync2 <= ee_sync1;
    end

    wire        pkt_valid, pkt_last, done, zero_skip_active;
    wire [7:0]  pkt_byte;
    wire [31:0] cycle_count, skipped_cycles;
    wire signed [15:0] logit0, logit1, logit2, logit3, active_ee_thr;

    early_exit_cnn_top #(
        .CLKS_PER_BIT (CLKS_PER_BIT)
    ) u_cnn (
        .clk              (sys_clk),
        .rst_n            (rst_sync2),
        .start            (1'b0),
        .ee_enable        (ee_sync2),
        .ee_threshold     (16'sd0),
        .img_wr_en        (1'b0),
        .img_wr_addr      (12'd0),
        .img_wr_data      (8'd0),
        .uart_rx          (uart_rx),
        .uart_tx          (uart_tx),
        .spi_sclk         (spi_sclk),
        .spi_cs_n         (spi_cs_n),
        .spi_mosi         (spi_mosi),
        .spi_miso         (spi_miso),
        .pkt_valid        (pkt_valid),
        .pkt_byte         (pkt_byte),
        .pkt_last         (pkt_last),
        .busy             (led_busy),
        .done             (done),
        .pred_class       (led_pred),
        .exit_flag        (led_exit),
        .cycle_count      (cycle_count),
        .skipped_cycles   (skipped_cycles),
        .logit0           (logit0),
        .logit1           (logit1),
        .logit2           (logit2),
        .logit3           (logit3),
        .active_ee_thr    (active_ee_thr),
        .zero_skip_active (zero_skip_active)
    );

endmodule
