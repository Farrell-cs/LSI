`timescale 1ns / 1ps

// 32-lane parallel INT8 MAC array using Xilinx WP486 Dual-INT8 DSP48E1 packing.
// Packs two signed INT8 weights (w_lo, w_hi) with a shared signed INT8 activation
// into a single 25x18 DSP48E1 pre-adder + multiplier:
//   packed_w = (w_hi << 16) + sign_ext(w_lo)   (fits strictly in signed 25-bit)
//   P        = packed_w * act_in               (signed 33-bit, registered in DSP48E1)
// Since act_in * w_lo lies in [-16256, +16384] (strictly inside signed 16-bit),
//   prod_lo  = $signed(P[15:0])
//   prod_hi  = $signed(P[31:16]) + P[15]       (exact borrow compensation)
// Achieves 32 INT8 MACs/cycle using only 16 DSP48E1 slices (2.0 MACs/DSP).
module mac_array_32 (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          clear_acc,
    input  wire          en_mac,
    input  wire signed [7:0]    act_in,
    input  wire [255:0]  weight_vec,
    input  wire [1023:0] bias_vec,
    input  wire [4:0]    shift,
    output reg  [255:0]  out_vec
);

    reg signed [31:0] acc [0:31];
    reg               en_mac_d1;
    reg               en_mac_d2;
    reg [4:0]         shift_r;
    reg [31:0]        round_off_r;

    always @(posedge clk) begin
        if (!rst_n) begin
            en_mac_d1   <= 1'b0;
            en_mac_d2   <= 1'b0;
            shift_r     <= 5'd0;
            round_off_r <= 32'd0;
        end else begin
            en_mac_d1   <= en_mac;
            en_mac_d2   <= en_mac_d1;
            shift_r     <= shift;
            round_off_r <= (shift == 5'd0) ? 32'd0 : (32'd1 << (shift - 5'd1));
        end
    end

    genvar p;
    generate
        for (p = 0; p < 16; p = p + 1) begin : gen_dsp_pair
            localparam integer L_LO = 2 * p;
            localparam integer L_HI = 2 * p + 1;

            wire signed [7:0]  w_lo = weight_vec[L_LO*8 +: 8];
            wire signed [7:0]  w_hi = weight_vec[L_HI*8 +: 8];
            wire signed [31:0] b_lo = bias_vec[L_LO*32 +: 32];
            wire signed [31:0] b_hi = bias_vec[L_HI*32 +: 32];

            // Pipeline Stage 1: absorbed into DSP48E1 internal DREG/AREG/BREG
            // Breaks BRAM-to-DSP48E1 path for clean 125 MHz timing closure
            reg signed [24:0] d_reg;
            reg signed [24:0] a_reg;
            reg signed [17:0] b_reg;

            always @(posedge clk) begin
                if (!rst_n) begin
                    d_reg <= 25'sd0;
                    a_reg <= 25'sd0;
                    b_reg <= 18'sd0;
                end else begin
                    d_reg <= $signed({w_hi[7], w_hi, 16'd0});
                    a_reg <= $signed({{17{w_lo[7]}}, w_lo});
                    b_reg <= $signed({{10{act_in[7]}}, act_in});
                end
            end

            // Pipeline Stage 2: DSP48E1 pre-adder (D + A) * B -> MREG/PREG
            wire signed [24:0] packed_w = d_reg + a_reg;

            (* use_dsp = "yes" *)
            reg  signed [32:0] prod_wide_reg;
            wire signed [42:0] prod_wide_comb = packed_w * b_reg;

            always @(posedge clk) begin
                if (!rst_n)
                    prod_wide_reg <= 33'sd0;
                else
                    prod_wide_reg <= prod_wide_comb[32:0];
            end

            // Exact Dual-INT8 unpack with borrow correction on upper lane
            wire signed [15:0] prod_lo = $signed(prod_wide_reg[15:0]);
            wire signed [15:0] prod_hi = $signed(prod_wide_reg[31:16]) + $signed({15'd0, prod_wide_reg[15]});

            always @(posedge clk) begin
                if (!rst_n) begin
                    acc[L_LO] <= 32'sd0;
                    acc[L_HI] <= 32'sd0;
                end else if (clear_acc) begin
                    acc[L_LO] <= b_lo;
                    acc[L_HI] <= b_hi;
                end else if (en_mac_d2) begin
                    acc[L_LO] <= acc[L_LO] + {{16{prod_lo[15]}}, prod_lo};
                    acc[L_HI] <= acc[L_HI] + {{16{prod_hi[15]}}, prod_hi};
                end
            end

            // ReLU -> power-of-two rounding right shift -> clamp [0, 127]
            wire [31:0] relu_lo    = acc[L_LO][31] ? 32'd0 : acc[L_LO];
            wire [31:0] relu_hi    = acc[L_HI][31] ? 32'd0 : acc[L_HI];
            wire [31:0] shifted_lo = (shift_r == 5'd0) ? relu_lo : ((relu_lo + round_off_r) >> shift_r);
            wire [31:0] shifted_hi = (shift_r == 5'd0) ? relu_hi : ((relu_hi + round_off_r) >> shift_r);
            wire [7:0]  clamped_lo = (shifted_lo > 32'd127) ? 8'd127 : shifted_lo[7:0];
            wire [7:0]  clamped_hi = (shifted_hi > 32'd127) ? 8'd127 : shifted_hi[7:0];

            always @(*) begin
                out_vec[L_LO*8 +: 8] = clamped_lo;
                out_vec[L_HI*8 +: 8] = clamped_hi;
            end
        end
    endgenerate

endmodule
