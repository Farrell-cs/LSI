`timescale 1ns / 1ps

// Secondary Prototype Top-Level: Digilent Zybo Z7-10 (xc7z010clg400-1, 100% PL-only).
// Derives 100.0 MHz system clock from K17 125 MHz PL oscillator via MMCME2_BASE
// (matching ZERO7 Spartan-7 clock) with Pmod JE UART (115,200 bps, CLKS_PER_BIT=868, 0.006% err).
module zybo_top #(
    parameter real    CLKOUT_DIV   = 10.0,  // 1000 MHz VCO / 10.0 = 100.0 MHz
    parameter integer CLKS_PER_BIT = 868    // 100.0 MHz / 115,200 = 868 (0.006% err)
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       ee_enable,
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

    // 125 MHz PL clock -> 1000 MHz VCO -> 83.333 MHz sys_clk
    MMCME2_BASE #(
        .BANDWIDTH          ("OPTIMIZED"),
        .CLKFBOUT_MULT_F    (8.0),
        .CLKIN1_PERIOD      (8.0),
        .CLKOUT0_DIVIDE_F   (CLKOUT_DIV),
        .DIVCLK_DIVIDE      (1),
        .STARTUP_WAIT       ("FALSE")
    ) u_mmcm (
        .CLKIN1   (clk),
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

    wire raw_rst_n = rst_n & mmcm_locked;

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

    wire        pkt_valid, pkt_last, done, zero_skip_active, spi_miso_unused;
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
        .spi_sclk         (1'b0),
        .spi_cs_n         (1'b1),
        .spi_mosi         (1'b0),
        .spi_miso         (spi_miso_unused),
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
