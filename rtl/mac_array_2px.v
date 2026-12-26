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

    reg en_mac_d1, en_mac_d2, en_mac_d3, en_mac_d4;
    reg dw_mode_d1, dw_mode_d2, dw_mode_d3, dw_mode_d4;

    always @(posedge clk) begin
        if (!rst_n) begin
            en_mac_d1  <= 1'b0;
            en_mac_d2  <= 1'b0;
            en_mac_d3  <= 1'b0;
            en_mac_d4  <= 1'b0;
            dw_mode_d1 <= 1'b0;
            dw_mode_d2 <= 1'b0;
            dw_mode_d3 <= 1'b0;
            dw_mode_d4 <= 1'b0;
        end else begin
            en_mac_d1  <= en_mac;
            en_mac_d2  <= en_mac_d1;
            en_mac_d3  <= en_mac_d2;
            en_mac_d4  <= en_mac_d3;
            dw_mode_d1 <= dw_mode;
            dw_mode_d2 <= dw_mode_d1;
            dw_mode_d3 <= dw_mode_d2;
            dw_mode_d4 <= dw_mode_d3;
        end
    end

    wire dsp_rst = ~rst_n;

    wire signed [15:0] conv_prod0 [0:31];
    wire signed [15:0] conv_prod1 [0:31];
    wire signed [15:0] dw_prod0   [0:7];
    wire signed [15:0] dw_prod1   [0:7];

    // 32 DSP48E1 slices: 16 Dual-INT8 WP486 pairs for Pixel 0 + 16 for Pixel 1 (64 INT8 MACs/cyc).
    // Full 4-stage pipeline: A1/D1 -> ADREG -> MREG -> PREG matches 1 fabric B-reg + B1 -> MREG -> PREG
    // for exact 4-cycle latency (aligned to en_mac_d4 / dw_mode_d4) with 0 DPIP-1 warnings.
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

            (* DONT_TOUCH = "TRUE" *) reg signed [7:0] a0_b_reg;
            (* DONT_TOUCH = "TRUE" *) reg signed [7:0] a1_b_reg;
            always @(posedge clk) begin
                if (!rst_n) begin
                    a0_b_reg <= 8'sd0;
                    a1_b_reg <= 8'sd0;
                end else begin
                    a0_b_reg <= a0_in;
                    a1_b_reg <= a1_in;
                end
            end

            wire [24:0] dsp_d_in  = {w_hi_in[7], w_hi_in, 16'd0};
            wire [29:0] dsp_a_in  = {{22{w_lo_in[7]}}, w_lo_in};
            wire [17:0] dsp_b0_in = {{10{a0_b_reg[7]}}, a0_b_reg};
            wire [17:0] dsp_b1_in = {{10{a1_b_reg[7]}}, a1_b_reg};

            wire [47:0] p0_out;
            wire [47:0] p1_out;

            (* DONT_TOUCH = "TRUE" *)
            DSP48E1 #(
                .USE_DPORT          ("TRUE"),
                .USE_MULT           ("MULTIPLY"),
                .A_INPUT            ("DIRECT"),
                .B_INPUT            ("DIRECT"),
                .USE_SIMD           ("ONE48"),
                .DREG               (1),
                .AREG               (1),
                .ACASCREG           (1),
                .ADREG              (1),
                .BREG               (1),
                .BCASCREG           (1),
                .CREG               (0),
                .MREG               (1),
                .PREG               (1),
                .ALUMODEREG         (0),
                .INMODEREG          (0),
                .OPMODEREG          (0),
                .CARRYINREG         (0),
                .CARRYINSELREG      (0)
            ) u_dsp_px0 (
                .CLK            (clk),
                .A              (dsp_a_in),
                .B              (dsp_b0_in),
                .C              (48'd0),
                .D              (dsp_d_in),
                .ACIN           (30'd0),
                .BCIN           (18'd0),
                .PCIN           (48'd0),
                .CARRYIN        (1'b0),
                .CARRYCASCIN    (1'b0),
                .MULTSIGNIN     (1'b0),
                .CARRYINSEL     (3'b000),
                .INMODE         (5'b00100),
                .ALUMODE        (4'b0000),
                .OPMODE         (7'b0000101),
                .CEA1           (1'b1),
                .CEA2           (1'b1),
                .CEAD           (1'b1),
                .CEALUMODE      (1'b1),
                .CEB1           (1'b1),
                .CEB2           (1'b1),
                .CEC            (1'b0),
                .CECARRYIN      (1'b0),
                .CECTRL         (1'b1),
                .CED            (1'b1),
                .CEINMODE       (1'b1),
                .CEM            (1'b1),
                .CEP            (1'b1),
                .RSTA           (dsp_rst),
                .RSTALLCARRYIN  (1'b0),
                .RSTALUMODE     (1'b0),
                .RSTB           (dsp_rst),
                .RSTC           (1'b0),
                .RSTCTRL        (1'b0),
                .RSTD           (dsp_rst),
                .RSTINMODE      (1'b0),
                .RSTM           (dsp_rst),
                .RSTP           (dsp_rst),
                .P              (p0_out),
                .ACOUT          (),
                .BCOUT          (),
                .CARRYCASCOUT   (),
                .CARRYOUT       (),
                .MULTSIGNOUT    (),
                .OVERFLOW       (),
                .PATTERNBDETECT (),
                .PATTERNDETECT  (),
                .PCOUT          (),
                .UNDERFLOW      ()
            );

            assign conv_prod0[L_LO] = $signed(p0_out[15:0]);
            assign conv_prod0[L_HI] = $signed(p0_out[31:16]) + $signed({15'd0, p0_out[15]});

            (* DONT_TOUCH = "TRUE" *)
            DSP48E1 #(
                .USE_DPORT          ("TRUE"),
                .USE_MULT           ("MULTIPLY"),
                .A_INPUT            ("DIRECT"),
                .B_INPUT            ("DIRECT"),
                .USE_SIMD           ("ONE48"),
                .DREG               (1),
                .AREG               (1),
                .ACASCREG           (1),
                .ADREG              (1),
                .BREG               (1),
                .BCASCREG           (1),
                .CREG               (0),
                .MREG               (1),
                .PREG               (1),
                .ALUMODEREG         (0),
                .INMODEREG          (0),
                .OPMODEREG          (0),
                .CARRYINREG         (0),
                .CARRYINSELREG      (0)
            ) u_dsp_px1 (
                .CLK            (clk),
                .A              (dsp_a_in),
                .B              (dsp_b1_in),
                .C              (48'd0),
                .D              (dsp_d_in),
                .ACIN           (30'd0),
                .BCIN           (18'd0),
                .PCIN           (48'd0),
                .CARRYIN        (1'b0),
                .CARRYCASCIN    (1'b0),
                .MULTSIGNIN     (1'b0),
                .CARRYINSEL     (3'b000),
                .INMODE         (5'b00100),
                .ALUMODE        (4'b0000),
                .OPMODE         (7'b0000101),
                .CEA1           (1'b1),
                .CEA2           (1'b1),
                .CEAD           (1'b1),
                .CEALUMODE      (1'b1),
                .CEB1           (1'b1),
                .CEB2           (1'b1),
                .CEC            (1'b0),
                .CECARRYIN      (1'b0),
                .CECTRL         (1'b1),
                .CED            (1'b1),
                .CEINMODE       (1'b1),
                .CEM            (1'b1),
                .CEP            (1'b1),
                .RSTA           (dsp_rst),
                .RSTALLCARRYIN  (1'b0),
                .RSTALUMODE     (1'b0),
                .RSTB           (dsp_rst),
                .RSTC           (1'b0),
                .RSTCTRL        (1'b0),
                .RSTD           (dsp_rst),
                .RSTINMODE      (1'b0),
                .RSTM           (dsp_rst),
                .RSTP           (dsp_rst),
                .P              (p1_out),
                .ACOUT          (),
                .BCOUT          (),
                .CARRYCASCOUT   (),
                .CARRYOUT       (),
                .MULTSIGNOUT    (),
                .OVERFLOW       (),
                .PATTERNBDETECT (),
                .PATTERNDETECT  (),
                .PCOUT          (),
                .UNDERFLOW      ()
            );

            assign conv_prod1[L_LO] = $signed(p1_out[15:0]);
            assign conv_prod1[L_HI] = $signed(p1_out[31:16]) + $signed({15'd0, p1_out[15]});

            if (p < 8) begin : gen_dw_tap
                assign dw_prod0[p] = $signed(p0_out[15:0]);
                assign dw_prod1[p] = $signed(p1_out[15:0]);
            end
        end
    endgenerate

    // 64 accumulators (32 lanes x 2 pixels) + shadow snapshot for overlapped writeback
    genvar k;
    generate
        for (k = 0; k < 32; k = k + 1) begin : gen_acc
            wire signed [15:0] inc0 = (k < 8 && dw_mode_d4) ? dw_prod0[k] : conv_prod0[k];
            wire signed [15:0] inc1 = (k < 8 && dw_mode_d4) ? dw_prod1[k] : conv_prod1[k];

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
                end else if (en_mac_d4) begin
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
