`timescale 1ns / 1ps

module mac_array_2px (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          clear_acc,
    input  wire          en_mac,
    input  wire          dw_mode,
    input  wire [1:0]    dw_grp,
    input  wire          snap_en,

    input  wire signed [7:0]  act0_scalar,
    input  wire signed [7:0]  act1_scalar,
    input  wire [63:0]        act0_vec,
    input  wire [63:0]        act1_vec,

    input  wire [255:0]  weight_vec,
    input  wire [63:0]   dw_weight_vec,
    input  wire [1023:0] bias_vec,

    output reg  [1023:0] sh_acc0,
    output reg  [1023:0] sh_acc1
);

    reg signed [31:0] acc0 [0:31];
    reg signed [31:0] acc1 [0:31];

    reg en_mac_d1, en_mac_d2;
    reg dw_mode_d1, dw_mode_d2;

    always @(posedge clk) begin
        if (!rst_n) begin
            en_mac_d1  <= 1'b0;
            en_mac_d2  <= 1'b0;
            dw_mode_d1 <= 1'b0;
            dw_mode_d2 <= 1'b0;
        end else begin
            en_mac_d1  <= en_mac;
            en_mac_d2  <= en_mac_d1;
            dw_mode_d1 <= dw_mode;
            dw_mode_d2 <= dw_mode_d1;
        end
    end

    wire signed [15:0] conv_prod0 [0:31];
    wire signed [15:0] conv_prod1 [0:31];
    wire signed [15:0] dw_prod0   [0:7];
    wire signed [15:0] dw_prod1   [0:7];

    // 32 DSP48E1 slices: 16 Dual-INT8 WP486 pairs for Pixel 0 + 16 for Pixel 1 (64 INT8 MACs/cyc).
    // In dw_mode, DSP pairs 0..7 execute 8 independent channels x 2 pixels = 16 DW MACs/cyc.
    genvar p;
    generate
        for (p = 0; p < 16; p = p + 1) begin : gen_dsp
            localparam integer L_LO = 2 * p;
            localparam integer L_HI = 2 * p + 1;

            wire signed [7:0] w_lo_conv = weight_vec[L_LO*8 +: 8];
            wire signed [7:0] w_hi_conv = weight_vec[L_HI*8 +: 8];

            wire signed [7:0] w_lo_in = (p < 8 && dw_mode) ? $signed(dw_weight_vec[p*8 +: 8]) : w_lo_conv;
            wire signed [7:0] w_hi_in = (p < 8 && dw_mode) ? 8'sd0 : w_hi_conv;
            wire signed [7:0] a0_in   = (p < 8 && dw_mode) ? $signed(act0_vec[p*8 +: 8]) : act0_scalar;
            wire signed [7:0] a1_in   = (p < 8 && dw_mode) ? $signed(act1_vec[p*8 +: 8]) : act1_scalar;

            // Pixel 0 DSP48E1: ((D + A) * B) registered
            reg signed [24:0] d0_reg, a0_reg;
            reg signed [17:0] b0_reg;
            always @(posedge clk) begin
                if (!rst_n) begin
                    d0_reg <= 25'sd0;
                    a0_reg <= 25'sd0;
                    b0_reg <= 18'sd0;
                end else begin
                    d0_reg <= $signed({w_hi_in[7], w_hi_in, 16'd0});
                    a0_reg <= $signed({{17{w_lo_in[7]}}, w_lo_in});
                    b0_reg <= $signed({{10{a0_in[7]}}, a0_in});
                end
            end

            wire signed [24:0] pw0_add  = d0_reg + a0_reg;
            wire signed [42:0] pw0_mult = pw0_add * b0_reg;
            (* use_dsp = "yes" *)
            reg  signed [32:0] prod0_reg;
            always @(posedge clk) begin
                if (!rst_n)
                    prod0_reg <= 33'sd0;
                else
                    prod0_reg <= pw0_mult[32:0];
            end

            assign conv_prod0[L_LO] = $signed(prod0_reg[15:0]);
            assign conv_prod0[L_HI] = $signed(prod0_reg[31:16]) + $signed({15'd0, prod0_reg[15]});

            // Pixel 1 DSP48E1: ((D + A) * B) registered
            reg signed [24:0] d1_reg, a1_reg;
            reg signed [17:0] b1_reg;
            always @(posedge clk) begin
                if (!rst_n) begin
                    d1_reg <= 25'sd0;
                    a1_reg <= 25'sd0;
                    b1_reg <= 18'sd0;
                end else begin
                    d1_reg <= $signed({w_hi_in[7], w_hi_in, 16'd0});
                    a1_reg <= $signed({{17{w_lo_in[7]}}, w_lo_in});
                    b1_reg <= $signed({{10{a1_in[7]}}, a1_in});
                end
            end

            wire signed [24:0] pw1_add  = d1_reg + a1_reg;
            wire signed [42:0] pw1_mult = pw1_add * b1_reg;
            (* use_dsp = "yes" *)
            reg  signed [32:0] prod1_reg;
            always @(posedge clk) begin
                if (!rst_n)
                    prod1_reg <= 33'sd0;
                else
                    prod1_reg <= pw1_mult[32:0];
            end

            assign conv_prod1[L_LO] = $signed(prod1_reg[15:0]);
            assign conv_prod1[L_HI] = $signed(prod1_reg[31:16]) + $signed({15'd0, prod1_reg[15]});

            if (p < 8) begin : gen_dw_tap
                assign dw_prod0[p] = $signed(prod0_reg[15:0]);
                assign dw_prod1[p] = $signed(prod1_reg[15:0]);
            end
        end
    endgenerate

    // 64 accumulators (32 lanes x 2 pixels) + shadow snapshot for overlapped writeback
    genvar k;
    generate
        for (k = 0; k < 32; k = k + 1) begin : gen_acc
            wire signed [15:0] inc0 = (k < 8 && dw_mode_d2) ? dw_prod0[k] : conv_prod0[k];
            wire signed [15:0] inc1 = (k < 8 && dw_mode_d2) ? dw_prod1[k] : conv_prod1[k];

            reg signed [31:0] bias_init;
            always @(*) begin
                if (k < 8 && dw_mode) begin
                    case (dw_grp)
                        2'd0:    bias_init = bias_vec[(0  + k)*32 +: 32];
                        2'd1:    bias_init = bias_vec[(8  + k)*32 +: 32];
                        2'd2:    bias_init = bias_vec[(16 + k)*32 +: 32];
                        default: bias_init = bias_vec[(24 + k)*32 +: 32];
                    endcase
                end else begin
                    bias_init = bias_vec[k*32 +: 32];
                end
            end

            always @(posedge clk) begin
                if (!rst_n) begin
                    acc0[k] <= 32'sd0;
                    acc1[k] <= 32'sd0;
                end else if (clear_acc) begin
                    acc0[k] <= bias_init;
                    acc1[k] <= bias_init;
                end else if (en_mac_d2) begin
                    acc0[k] <= acc0[k] + {{16{inc0[15]}}, inc0};
                    acc1[k] <= acc1[k] + {{16{inc1[15]}}, inc1};
                end
            end

            always @(posedge clk) begin
                if (!rst_n) begin
                    sh_acc0[k*32 +: 32] <= 32'sd0;
                    sh_acc1[k*32 +: 32] <= 32'sd0;
                end else if (snap_en) begin
                    sh_acc0[k*32 +: 32] <= acc0[k];
                    sh_acc1[k*32 +: 32] <= acc1[k];
                end
            end
        end
    endgenerate

endmodule
