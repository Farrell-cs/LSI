`timescale 1ns / 1ps

// Secondary Prototype Top-Level: Digilent Zybo Z7-10 (xc7z010clg400-1, 100% PL-only).
// Derives 140.0 MHz (or -generic 130/150 MHz) system clock from K17 125 MHz PL oscillator via MMCME2_BASE
// (matching ZERO7 Spartan-7 clock) with Pmod JE UART (115,200 bps).
module zybo_top #(
    parameter integer CLK_FREQ_HZ      = 140_000_000,
    parameter integer DIVCLK_DIVIDE    = 5,                    // 125 MHz / 5 = 25 MHz PFD
    parameter real    CLKFBOUT_MULT_F  = 28.0,                 // 25 MHz * 28.0 = 700 MHz VCO
    parameter real    CLKOUT0_DIVIDE_F = 5.0,                  // 700 MHz / 5.0 = 140.0 MHz
    parameter integer CLKS_PER_BIT     = CLK_FREQ_HZ / 115200, // 1215 @ 140 MHz
    parameter integer CAM_SHIFT_DELTA  = 2,
    parameter signed [15:0] DEF_EE_THR  = 16'sd68,
    parameter signed [15:0] DEF_TTA_THR = 16'sd264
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

    // 125 MHz PL clock -> MMCME2_BASE VCO -> sys_clk (default 140.0 MHz)
    MMCME2_BASE #(
        .BANDWIDTH          ("OPTIMIZED"),
        .CLKFBOUT_MULT_F    (CLKFBOUT_MULT_F),
        .CLKIN1_PERIOD      (8.0),
        .CLKOUT0_DIVIDE_F   (CLKOUT0_DIVIDE_F),
        .DIVCLK_DIVIDE      (DIVCLK_DIVIDE),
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

    (* ASYNC_REG = "TRUE" *) reg rst_sync1 = 1'b0, rst_sync2 = 1'b0;
    (* ASYNC_REG = "TRUE" *) reg btn_sync1 = 1'b0, btn_sync2 = 1'b0;
    (* DONT_TOUCH = "TRUE" *) reg rst_sync3 = 1'b0;
    (* max_fanout = 64 *)   reg rst_n_sync = 1'b0;
    (* ASYNC_REG = "TRUE" *) reg ee_sync1  = 1'b1, ee_sync2  = 1'b1;

    // Pure mmcm_locked async clear (zero LUTAR-1 glitch hazard); button reset synchronized on sys_clk.
    always @(posedge sys_clk or negedge mmcm_locked) begin
        if (!mmcm_locked) begin
            rst_sync1 <= 1'b0;
            rst_sync2 <= 1'b0;
        end else begin
            rst_sync1 <= 1'b1;
            rst_sync2 <= rst_sync1;
        end
    end

    always @(posedge sys_clk) begin
        btn_sync1  <= rst_n;
        btn_sync2  <= btn_sync1;
        rst_sync3  <= rst_sync2 & btn_sync2;
        rst_n_sync <= rst_sync3;
        ee_sync1   <= ee_enable;
        ee_sync2   <= ee_sync1;
    end

    wire        pkt_valid, pkt_last, done, spi_miso_unused, data_ready_unused;
    wire        tta_used, low_conf, zero_skip_active, tta_active, compact_cam_active;
    wire [7:0]  pkt_byte, bbox_x0, bbox_y0, bbox_x1, bbox_y1;
    wire [31:0] cycle_count, skipped_cycles;
    wire signed [15:0] logit0, logit1, logit2, logit3, active_ee_thr;

    early_exit_cnn_top #(
        .CLKS_PER_BIT    (CLKS_PER_BIT),
        .CAM_SHIFT_DELTA (CAM_SHIFT_DELTA),
        .DEF_EE_THR      (DEF_EE_THR),
        .DEF_TTA_THR     (DEF_TTA_THR)
    ) u_cnn (
        .clk                (sys_clk),
        .rst_n              (rst_n_sync),
        .start              (1'b0),
        .ee_enable          (ee_sync2),
        .ee_threshold       (16'sd0),
        .img_wr_en          (1'b0),
        .img_wr_addr        (12'd0),
        .img_wr_data        (8'd0),
        .uart_rx            (uart_rx),
        .uart_tx            (uart_tx),
        .spi_sclk           (1'b0),
        .spi_cs_n           (1'b1),
        .spi_mosi           (1'b0),
        .spi_miso           (spi_miso_unused),
        .data_ready         (data_ready_unused),
        .pkt_valid          (pkt_valid),
        .pkt_byte           (pkt_byte),
        .pkt_last           (pkt_last),
        .busy               (led_busy),
        .done               (done),
        .pred_class         (led_pred),
        .exit_flag          (led_exit),
        .tta_used           (tta_used),
        .low_conf           (low_conf),
        .cycle_count        (cycle_count),
        .skipped_cycles     (skipped_cycles),
        .logit0             (logit0),
        .logit1             (logit1),
        .logit2             (logit2),
        .logit3             (logit3),
        .bbox_x0            (bbox_x0),
        .bbox_y0            (bbox_y0),
        .bbox_x1            (bbox_x1),
        .bbox_y1            (bbox_y1),
        .active_ee_thr      (active_ee_thr),
        .zero_skip_active   (zero_skip_active),
        .tta_active         (tta_active),
        .compact_cam_active (compact_cam_active)
    );

endmodule
