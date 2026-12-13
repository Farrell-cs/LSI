`timescale 1ns / 1ps

// 100% PL-only FPGA top-level wrapper (zero Zynq PS7 dependencies).
// Default CLKS_PER_BIT=1085 targets Zybo Z7-10 125 MHz PL clock @ 115,200 baud (0.006% err).
// Override CLKS_PER_BIT=868 for 100 MHz Spartan-7 ZERO7 board @ 115,200 baud.
module fpga_board_top #(
    parameter integer CLKS_PER_BIT = 1085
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

    // 2-FF synchronizers for asynchronous board switches
    (* ASYNC_REG = "TRUE" *) reg rst_sync1, rst_sync2;
    (* ASYNC_REG = "TRUE" *) reg ee_sync1,  ee_sync2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rst_sync1 <= 1'b0;
            rst_sync2 <= 1'b0;
        end else begin
            rst_sync1 <= 1'b1;
            rst_sync2 <= rst_sync1;
        end
    end

    always @(posedge clk) begin
        ee_sync1 <= ee_enable;
        ee_sync2 <= ee_sync1;
    end

    wire        pkt_valid;
    wire [7:0]  pkt_byte;
    wire        pkt_last;
    wire        done;
    wire [31:0] cycle_count;
    wire signed [15:0] logit0, logit1, logit2, logit3;
    wire signed [15:0] active_ee_thr;

    early_exit_cnn_top #(
        .CLKS_PER_BIT (CLKS_PER_BIT)
    ) u_cnn (
        .clk           (clk),
        .rst_n         (rst_sync2),
        .start         (1'b0),
        .ee_enable     (ee_sync2),
        .ee_threshold  (16'sd0), // Uses DEF_EE_THR until updated via UART 0x5A 0xB5 <lo> <hi>
        .img_wr_en     (1'b0),
        .img_wr_addr   (12'd0),
        .img_wr_data   (8'd0),
        .uart_rx       (uart_rx),
        .uart_tx       (uart_tx),
        .pkt_valid     (pkt_valid),
        .pkt_byte      (pkt_byte),
        .pkt_last      (pkt_last),
        .busy          (led_busy),
        .done          (done),
        .pred_class    (led_pred),
        .exit_flag     (led_exit),
        .cycle_count   (cycle_count),
        .logit0        (logit0),
        .logit1        (logit1),
        .logit2        (logit2),
        .logit3        (logit3),
        .active_ee_thr (active_ee_thr)
    );

endmodule
