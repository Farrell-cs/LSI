`timescale 1ns / 1ps

// Single-pixel WS2812B 800 kHz RGB LED driver for ZERO7 pin N1 (parameterized from CLK_FREQ_HZ).
// Encodes predicted class color (GRB byte order, eye-safe brightness):
//   0 (cat)   : Cyan   (G=0x18, R=0x00, B=0x18)
//   1 (dog)   : Blue   (G=0x00, R=0x00, B=0x20)
//   2 (deer)  : Red    (G=0x00, R=0x28, B=0x00)
//   3 (horse) : Amber  (G=0x14, R=0x24, B=0x00)
// Pattern: solid = Fast Exit (exit_flag=1), gentle pulse = Deep/TTA (exit_flag=0).
module ws2812b_driver #(
    parameter integer CLK_FREQ_HZ = 140_000_000,
    parameter integer T0H_CYC     = (CLK_FREQ_HZ * 3) / 10_000_000,  // 0.30 us (WS2812B-V5: 220-380 ns)
    parameter integer T1H_CYC     = (CLK_FREQ_HZ * 13) / 20_000_000, // 0.65 us (WS2812B-V5: 580-1000 ns)
    parameter integer BIT_CYC     = CLK_FREQ_HZ / 800_000,           // 1.25 us (800 kHz)
    parameter integer RST_CYC     = (CLK_FREQ_HZ * 3) / 10_000       // 300.0 us (>= 280 us WS2812B-V5 latch)
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       valid,
    input  wire [1:0] pred_class,
    input  wire       exit_flag,
    output reg        dout
);

    reg [24:0] pulse_cnt;
    reg [15:0] cyc_cnt;
    reg [4:0]  bit_idx;
    reg        in_reset;
    reg [23:0] shift_grb;

    // Gentle ~3-4 Hz breathing factor for Deep/TTA frames (dims to 1/4 during half-cycle)
    wire dim_phase = (!exit_flag) && pulse_cnt[24];

    reg [7:0] base_g, base_r, base_b;
    always @(*) begin
        if (!valid) begin
            base_g = 8'h04;
            base_r = 8'h04;
            base_b = 8'h04;
        end else begin
            case (pred_class)
                2'd0:    begin base_g = 8'h18; base_r = 8'h00; base_b = 8'h18; end // cat: cyan
                2'd1:    begin base_g = 8'h00; base_r = 8'h00; base_b = 8'h20; end // dog: blue
                2'd2:    begin base_g = 8'h00; base_r = 8'h28; base_b = 8'h00; end // deer: red
                default: begin base_g = 8'h14; base_r = 8'h24; base_b = 8'h00; end // horse: amber
            endcase
        end
    end

    wire [7:0] g_val = dim_phase ? {2'd0, base_g[7:2]} : base_g;
    wire [7:0] r_val = dim_phase ? {2'd0, base_r[7:2]} : base_r;
    wire [7:0] b_val = dim_phase ? {2'd0, base_b[7:2]} : base_b;
    wire [23:0] frame_grb = {g_val, r_val, b_val};

    wire [15:0] cur_th = shift_grb[23] ? T1H_CYC[15:0] : T0H_CYC[15:0];

    always @(posedge clk) begin
        if (!rst_n) begin
            pulse_cnt <= 25'd0;
            cyc_cnt   <= 16'd0;
            bit_idx   <= 5'd0;
            in_reset  <= 1'b1;
            shift_grb <= 24'd0;
            dout      <= 1'b0;
        end else begin
            pulse_cnt <= pulse_cnt + 25'd1;

            if (in_reset) begin
                dout <= 1'b0;
                if (cyc_cnt == RST_CYC[15:0] - 16'd1) begin
                    cyc_cnt   <= 16'd0;
                    bit_idx   <= 5'd0;
                    shift_grb <= frame_grb;
                    in_reset  <= 1'b0;
                end else begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                end
            end else begin
                dout <= (cyc_cnt < cur_th);
                if (cyc_cnt == BIT_CYC[15:0] - 16'd1) begin
                    cyc_cnt <= 16'd0;
                    if (bit_idx == 5'd23) begin
                        in_reset <= 1'b1;
                    end else begin
                        bit_idx   <= bit_idx + 5'd1;
                        shift_grb <= {shift_grb[22:0], 1'b0};
                    end
                end else begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                end
            end
        end
    end

endmodule
