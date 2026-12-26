`timescale 1ns / 1ps

// Overlapped 6-stage pipelined 4-lane post-processing and 64-bit writeback engine.
// Pipelined & fanout-replicated for 140-150+ MHz timing closure (< 4.0 ns per stage):
//   Stage 1a: Replicated-control 8:1+2:1 accumulator mux (128-bit) -> acc4_reg
//   Stage 1b: ReLU + rounding offset add -> rounded_reg
//   Stage 2 : 5-bit arithmetic right shift (0..31) -> shifted_reg
//   Stage 3 : [-128/0, 127] clamp -> quant_reg
//   Stage 4 : Horizontal 2x2 MaxPool (when pool_en) / pass-through -> hmax_reg
//   Stage 5 : Half-word pack / BRAM write / Stage 6 vertical MaxPool trigger
//   Stage 6 : Vertical 2x2 MaxPool (when pool_vert_odd) -> dst_wr_data
module wb_postproc_8 (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,

    input  wire          dw_mode,
    input  wire          pool_en,
    input  wire          pool_vert_odd,
    input  wire          relu_en,
    input  wire [4:0]    shift,
    input  wire [10:0]   dst_base_px0,
    input  wire [10:0]   dst_base_px1,

    input  wire [1023:0] sh_acc0,
    input  wire [1023:0] sh_acc1,

    output reg           dst_wr_en,
    output reg  [10:0]   dst_wr_addr,
    output reg  [63:0]   dst_wr_data,
    output reg  [10:0]   dst_rd_addr,
    input  wire [63:0]   dst_rd_data,

    output wire          busy
);

    localparam [1:0]
        W_IDLE  = 2'd0,
        W_RUN   = 2'd1,
        W_DRAIN = 2'd2;

    reg [1:0]  state;
    reg        cfg_pool;
    reg        cfg_vert_odd;
    reg        cfg_relu;
    reg [4:0]  cfg_shift;
    reg [31:0] cfg_round_off;
    reg [10:0] cfg_addr0;
    reg [10:0] cfg_addr1;
    reg [2:0]  sub_max;        // 1 for DW (8 ch), 7 for CONV/PW (32 ch)

    // Pipeline control tags + per-lane replicated select FFs (max fanout ~32)
    reg        s1_valid, s1b_valid, s2_valid, s3_valid, s4_valid, s5_valid, s6_vert_wr;
    reg        s1_px1,   s1b_px1,   s2_px1,   s3_px1,   s4_px1,   s5_px1;
    reg [2:0]  s1_sub,   s1b_sub,   s2_sub,   s3_sub,   s4_sub,   s5_sub;

    (* DONT_TOUCH = "TRUE" *) reg [3:0] s1_px1_dup;
    (* DONT_TOUCH = "TRUE" *) reg [2:0] s1_sub_dup0;
    (* DONT_TOUCH = "TRUE" *) reg [2:0] s1_sub_dup1;
    (* DONT_TOUCH = "TRUE" *) reg [2:0] s1_sub_dup2;
    (* DONT_TOUCH = "TRUE" *) reg [2:0] s1_sub_dup3;

    // Pipeline datapath registers
    reg [127:0] acc4_reg;      // Stage 1a: 4 x 32-bit selected accumulators
    reg [127:0] rounded_reg;   // Stage 1b: 4 x 32-bit
    reg [127:0] shifted_reg;   // Stage 2: 4 x 32-bit
    reg [31:0]  quant_reg;     // Stage 3: 4 x 8-bit
    reg [31:0]  hmax_reg;      // Stage 4: 4 x 8-bit
    reg [31:0]  lo_word_buf;   // Stage 5: lower 32 bits (sub[0]==0)
    reg [31:0]  p0_half_reg;   // Stage 4: pooled pixel 0 half-word
    reg [63:0]  q_merged_reg;  // Stage 5->6: horizontally pooled 64-bit word
    reg [10:0]  s6_wr_addr;

    assign busy = (state != W_IDLE);

    // 4 independent 32-bit lane muxes driven by per-lane replicated select FFs
    function [31:0] sel_lane32;
        input [1023:0] a0;
        input [1023:0] a1;
        input          px1;
        input [2:0]    sub_i;
        input integer  lane;
        begin
            case ({px1, sub_i})
                4'd0:    sel_lane32 = a0[(0*4 + lane)*32 +: 32];
                4'd1:    sel_lane32 = a0[(1*4 + lane)*32 +: 32];
                4'd2:    sel_lane32 = a0[(2*4 + lane)*32 +: 32];
                4'd3:    sel_lane32 = a0[(3*4 + lane)*32 +: 32];
                4'd4:    sel_lane32 = a0[(4*4 + lane)*32 +: 32];
                4'd5:    sel_lane32 = a0[(5*4 + lane)*32 +: 32];
                4'd6:    sel_lane32 = a0[(6*4 + lane)*32 +: 32];
                4'd7:    sel_lane32 = a0[(7*4 + lane)*32 +: 32];
                4'd8:    sel_lane32 = a1[(0*4 + lane)*32 +: 32];
                4'd9:    sel_lane32 = a1[(1*4 + lane)*32 +: 32];
                4'd10:   sel_lane32 = a1[(2*4 + lane)*32 +: 32];
                4'd11:   sel_lane32 = a1[(3*4 + lane)*32 +: 32];
                4'd12:   sel_lane32 = a1[(4*4 + lane)*32 +: 32];
                4'd13:   sel_lane32 = a1[(5*4 + lane)*32 +: 32];
                4'd14:   sel_lane32 = a1[(6*4 + lane)*32 +: 32];
                default: sel_lane32 = a1[(7*4 + lane)*32 +: 32];
            endcase
        end
    endfunction

    wire [127:0] active_acc4;
    assign active_acc4[31:0]   = sel_lane32(sh_acc0, sh_acc1, s1_px1_dup[0], s1_sub_dup0, 0);
    assign active_acc4[63:32]  = sel_lane32(sh_acc0, sh_acc1, s1_px1_dup[1], s1_sub_dup1, 1);
    assign active_acc4[95:64]  = sel_lane32(sh_acc0, sh_acc1, s1_px1_dup[2], s1_sub_dup2, 2);
    assign active_acc4[127:96] = sel_lane32(sh_acc0, sh_acc1, s1_px1_dup[3], s1_sub_dup3, 3);

    wire [127:0] rounded_comb;
    wire [127:0] shifted_comb;
    wire [31:0]  quant_comb;
    wire [31:0]  horiz_max_half;
    wire [63:0]  vert_max_word;

    genvar b;
    generate
        for (b = 0; b < 4; b = b + 1) begin : gen_q4
            // Stage 1b: ReLU + rounding offset
            wire signed [31:0] a_val    = acc4_reg[b*32 +: 32];
            wire [31:0]        relu_val = (cfg_relu && a_val[31]) ? 32'd0 : a_val;
            assign rounded_comb[b*32 +: 32] = relu_val + cfg_round_off;

            // Stage 2: Variable arithmetic right shift
            wire signed [31:0] r_val = rounded_reg[b*32 +: 32];
            assign shifted_comb[b*32 +: 32] = r_val >>> cfg_shift;

            // Stage 3: Clamp to [0, 127] or [-128, 127]
            wire signed [31:0] s_val = shifted_reg[b*32 +: 32];
            assign quant_comb[b*8 +: 8] = cfg_relu
                ? ((s_val > 32'sd127) ? 8'd127 : (s_val[31] ? 8'd0 : s_val[7:0]))
                : ((s_val > 32'sd127) ? 8'd127 : ((s_val < -32'sd128) ? 8'h80 : s_val[7:0]));

            // Stage 4: Horizontal MaxPool (single bias-128 unsigned comparator for signed/unsigned)
            wire [7:0] p1_b   = quant_reg[b*8 +: 8];
            wire [7:0] p0_b   = p0_half_reg[b*8 +: 8];
            wire [7:0] p1_cmp = {p1_b[7] ^ ~cfg_relu, p1_b[6:0]};
            wire [7:0] p0_cmp = {p0_b[7] ^ ~cfg_relu, p0_b[6:0]};
            assign horiz_max_half[b*8 +: 8] = (p1_cmp > p0_cmp) ? p1_b : p0_b;
        end

        for (b = 0; b < 8; b = b + 1) begin : gen_vmax8
            // Stage 6: Vertical MaxPool against BRAM readback
            wire [7:0] h_b   = q_merged_reg[b*8 +: 8];
            wire [7:0] d_b   = dst_rd_data[b*8 +: 8];
            wire [7:0] h_cmp = {h_b[7] ^ ~cfg_relu, h_b[6:0]};
            wire [7:0] d_cmp = {d_b[7] ^ ~cfg_relu, d_b[6:0]};
            assign vert_max_word[b*8 +: 8] = (h_cmp > d_cmp) ? h_b : d_b;
        end
    endgenerate

    wire [1:0]  s4_word_grp = s4_sub[2:1];
    wire [1:0]  s5_word_grp = s5_sub[2:1];
    wire [10:0] s5_wr_base  = cfg_pool ? cfg_addr0 : (s5_px1 ? cfg_addr1 : cfg_addr0);

    always @(posedge clk) begin
        if (!rst_n) begin
            state         <= W_IDLE;
            cfg_pool      <= 1'b0;
            cfg_vert_odd  <= 1'b0;
            cfg_relu      <= 1'b1;
            cfg_shift     <= 5'd0;
            cfg_round_off <= 32'd0;
            cfg_addr0     <= 11'd0;
            cfg_addr1     <= 11'd0;
            sub_max       <= 3'd7;
            s1_valid      <= 1'b0;
            s1b_valid     <= 1'b0;
            s2_valid      <= 1'b0;
            s3_valid      <= 1'b0;
            s4_valid      <= 1'b0;
            s5_valid      <= 1'b0;
            s6_vert_wr    <= 1'b0;
            s1_px1        <= 1'b0;
            s1b_px1       <= 1'b0;
            s2_px1        <= 1'b0;
            s3_px1        <= 1'b0;
            s4_px1        <= 1'b0;
            s5_px1        <= 1'b0;
            s1_sub        <= 3'd0;
            s1b_sub       <= 3'd0;
            s2_sub        <= 3'd0;
            s3_sub        <= 3'd0;
            s4_sub        <= 3'd0;
            s5_sub        <= 3'd0;
            s1_px1_dup    <= 4'd0;
            s1_sub_dup0   <= 3'd0;
            s1_sub_dup1   <= 3'd0;
            s1_sub_dup2   <= 3'd0;
            s1_sub_dup3   <= 3'd0;
            acc4_reg      <= 128'd0;
            rounded_reg   <= 128'd0;
            shifted_reg   <= 128'd0;
            quant_reg     <= 32'd0;
            hmax_reg      <= 32'd0;
            lo_word_buf   <= 32'd0;
            p0_half_reg   <= 32'd0;
            q_merged_reg  <= 64'd0;
            s6_wr_addr    <= 11'd0;
            dst_wr_en     <= 1'b0;
            dst_wr_addr   <= 11'd0;
            dst_wr_data   <= 64'd0;
            dst_rd_addr   <= 11'd0;
        end else begin
            dst_wr_en  <= 1'b0;
            s6_vert_wr <= 1'b0;

            // Stage 1a -> Stage 1b (unconditional datapath clocks eliminate high-fanout CE nets)
            s1b_valid   <= s1_valid;
            s1b_px1     <= s1_px1;
            s1b_sub     <= s1_sub;
            acc4_reg    <= active_acc4;

            // Stage 1b -> Stage 2
            s2_valid    <= s1b_valid;
            s2_px1      <= s1b_px1;
            s2_sub      <= s1b_sub;
            rounded_reg <= rounded_comb;

            // Stage 2 -> Stage 3
            s3_valid    <= s2_valid;
            s3_px1      <= s2_px1;
            s3_sub      <= s2_sub;
            shifted_reg <= shifted_comb;

            // Stage 3 -> Stage 4
            s4_valid    <= s3_valid;
            s4_px1      <= s3_px1;
            s4_sub      <= s3_sub;
            quant_reg   <= quant_comb;

            // Stage 4 -> Stage 5 (Horizontal MaxPool or pass-through)
            s5_valid <= 1'b0;
            if (s4_valid) begin
                if (!cfg_pool) begin
                    hmax_reg <= quant_reg;
                    s5_valid <= 1'b1;
                    s5_px1   <= s4_px1;
                    s5_sub   <= s4_sub;
                end else if (!s4_px1) begin
                    p0_half_reg <= quant_reg;
                    if (cfg_vert_odd && s4_sub[0])
                        dst_rd_addr <= cfg_addr0 + {9'd0, s4_word_grp};
                end else begin
                    hmax_reg <= horiz_max_half;
                    s5_valid <= 1'b1;
                    s5_px1   <= 1'b1;
                    s5_sub   <= s4_sub;
                end
            end

            // Stage 5: Pure FF-to-FF pack / BRAM write / Stage 6 vertical trigger
            if (s5_valid) begin
                if (!s5_sub[0]) begin
                    lo_word_buf <= hmax_reg;
                end else if (cfg_pool && cfg_vert_odd) begin
                    q_merged_reg <= {hmax_reg, lo_word_buf};
                    s6_wr_addr   <= cfg_addr0 + {9'd0, s5_word_grp};
                    s6_vert_wr   <= 1'b1;
                end else begin
                    dst_wr_en   <= 1'b1;
                    dst_wr_addr <= s5_wr_base + {9'd0, s5_word_grp};
                    dst_wr_data <= {hmax_reg, lo_word_buf};
                end
            end

            // Stage 6: Vertical MaxPool writeback
            if (s6_vert_wr) begin
                dst_wr_en   <= 1'b1;
                dst_wr_addr <= s6_wr_addr;
                dst_wr_data <= vert_max_word;
            end

            // Issue sequencer
            case (state)
                W_IDLE: begin
                    s1_valid <= 1'b0;
                    if (start) begin
                        cfg_pool      <= pool_en;
                        cfg_vert_odd  <= pool_vert_odd;
                        cfg_relu      <= relu_en;
                        cfg_shift     <= shift;
                        cfg_round_off <= (shift == 5'd0) ? 32'd0 : (32'd1 << (shift - 5'd1));
                        cfg_addr0     <= dst_base_px0;
                        cfg_addr1     <= dst_base_px1;
                        sub_max       <= dw_mode ? 3'd1 : 3'd7;
                        s1_valid      <= 1'b1;
                        s1_px1        <= 1'b0;
                        s1_sub        <= 3'd0;
                        s1_px1_dup    <= 4'd0;
                        s1_sub_dup0   <= 3'd0;
                        s1_sub_dup1   <= 3'd0;
                        s1_sub_dup2   <= 3'd0;
                        s1_sub_dup3   <= 3'd0;
                        state         <= W_RUN;
                    end
                end

                W_RUN: begin
                    if (cfg_pool) begin
                        if (!s1_px1) begin
                            s1_px1     <= 1'b1;
                            s1_px1_dup <= 4'b1111;
                        end else if (s1_sub != sub_max) begin
                            s1_px1      <= 1'b0;
                            s1_px1_dup  <= 4'b0000;
                            s1_sub      <= s1_sub + 3'd1;
                            s1_sub_dup0 <= s1_sub + 3'd1;
                            s1_sub_dup1 <= s1_sub + 3'd1;
                            s1_sub_dup2 <= s1_sub + 3'd1;
                            s1_sub_dup3 <= s1_sub + 3'd1;
                        end else begin
                            s1_valid <= 1'b0;
                            state    <= W_DRAIN;
                        end
                    end else begin
                        if (s1_sub != sub_max) begin
                            s1_sub      <= s1_sub + 3'd1;
                            s1_sub_dup0 <= s1_sub + 3'd1;
                            s1_sub_dup1 <= s1_sub + 3'd1;
                            s1_sub_dup2 <= s1_sub + 3'd1;
                            s1_sub_dup3 <= s1_sub + 3'd1;
                        end else if (!s1_px1) begin
                            s1_px1      <= 1'b1;
                            s1_px1_dup  <= 4'b1111;
                            s1_sub      <= 3'd0;
                            s1_sub_dup0 <= 3'd0;
                            s1_sub_dup1 <= 3'd0;
                            s1_sub_dup2 <= 3'd0;
                            s1_sub_dup3 <= 3'd0;
                        end else begin
                            s1_valid <= 1'b0;
                            state    <= W_DRAIN;
                        end
                    end
                end

                W_DRAIN: begin
                    if (!s1b_valid && !s2_valid && !s3_valid && !s4_valid && !s5_valid && !s6_vert_wr && !dst_wr_en)
                        state <= W_IDLE;
                end

                default: state <= W_IDLE;
            endcase
        end
    end

endmodule
