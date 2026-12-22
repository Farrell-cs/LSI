`timescale 1ns / 1ps

// Time-multiplexed 4-lane post-processing and 64-bit writeback engine.
// Pipelined into 2 stages to keep critical path short at 100-125 MHz:
//   Stage 1: 8:1 accumulator mux (128-bit) + ReLU + rounding offset add
//   Stage 2: 4-bit variable right shift (0..15) + [0, 127] clamp + 2x2 MaxPool
// Packs two 4-byte halves into each 64-bit BRAM word (half=0 low 32b, half=1 high 32b).
module wb_postproc_8 (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,

    input  wire          dw_mode,
    input  wire          pool_en,
    input  wire          pool_vert_odd,
    input  wire          relu_en,
    input  wire [4:0]    shift,
    input  wire [9:0]    dst_base_px0,
    input  wire [9:0]    dst_base_px1,

    input  wire [1023:0] sh_acc0,
    input  wire [1023:0] sh_acc1,

    output reg           dst_wr_en,
    output reg  [9:0]    dst_wr_addr,
    output reg  [63:0]   dst_wr_data,
    output reg  [9:0]    dst_rd_addr,
    input  wire [63:0]   dst_rd_data,

    output wire          busy
);

    localparam [3:0]
        W_IDLE    = 4'd0,
        W_Q0_ADD  = 4'd1,
        W_Q0_WR   = 4'd2,
        W_Q1_ADD  = 4'd3,
        W_Q1_WR   = 4'd4,
        W_P0_ADD  = 4'd5,
        W_P0_CAP  = 4'd6,
        W_P1_ADD  = 4'd7,
        W_P1_MAX  = 4'd8,
        W_POOL_WR = 4'd9;

    reg [3:0]  state;
    reg        cfg_pool;
    reg        cfg_vert_odd;
    reg        cfg_relu;
    reg [3:0]  cfg_shift;      // 0..15 covers all quantized CNN shifts cleanly
    reg [15:0] cfg_round_off;  // max 2^14 fits in 16 bits
    reg [9:0]  cfg_addr0;
    reg [9:0]  cfg_addr1;
    reg [2:0]  sub;            // 0..7 (8 x 4-lane chunks = 32 channels)
    reg [2:0]  sub_max;        // 1 for DW (8 ch), 7 for CONV/PW (32 ch)

    reg [127:0] rounded_reg;   // Stage 1: 4 x 32-bit
    reg [31:0]  lo_word_buf;   // holds lower 32 bits (sub[0]==0)
    reg [31:0]  p0_half_reg;   // holds pooled pixel 0 half-word
    reg [63:0]  q_merged_reg;  // holds horizontally pooled 64-bit word

    assign busy = (state != W_IDLE);

    wire sel_px1 = (state == W_Q1_ADD) || (state == W_P1_ADD);
    reg [127:0] active_acc4;
    always @(*) begin
        if (sel_px1) begin
            case (sub)
                3'd0:    active_acc4 = sh_acc1[127:0];
                3'd1:    active_acc4 = sh_acc1[255:128];
                3'd2:    active_acc4 = sh_acc1[383:256];
                3'd3:    active_acc4 = sh_acc1[511:384];
                3'd4:    active_acc4 = sh_acc1[639:512];
                3'd5:    active_acc4 = sh_acc1[767:640];
                3'd6:    active_acc4 = sh_acc1[895:768];
                default: active_acc4 = sh_acc1[1023:896];
            endcase
        end else begin
            case (sub)
                3'd0:    active_acc4 = sh_acc0[127:0];
                3'd1:    active_acc4 = sh_acc0[255:128];
                3'd2:    active_acc4 = sh_acc0[383:256];
                3'd3:    active_acc4 = sh_acc0[511:384];
                3'd4:    active_acc4 = sh_acc0[639:512];
                3'd5:    active_acc4 = sh_acc0[767:640];
                3'd6:    active_acc4 = sh_acc0[895:768];
                default: active_acc4 = sh_acc0[1023:896];
            endcase
        end
    end

    wire [127:0] rounded_comb;
    wire [31:0]  quant_half;
    wire [31:0]  horiz_max_half;
    wire [63:0]  vert_max_word;

    genvar b;
    generate
        for (b = 0; b < 4; b = b + 1) begin : gen_q4
            wire signed [31:0] a_val    = active_acc4[b*32 +: 32];
            wire [31:0]        relu_val = (cfg_relu && a_val[31]) ? 32'd0 : a_val;
            assign rounded_comb[b*32 +: 32] = relu_val + {16'd0, cfg_round_off};

            wire [31:0] r_val   = rounded_reg[b*32 +: 32];
            wire [31:0] shifted = r_val >> cfg_shift;
            wire [7:0]  clamped = (shifted > 32'd127) ? 8'd127 : shifted[7:0];
            assign quant_half[b*8 +: 8] = clamped;

            wire [7:0] p0_b = p0_half_reg[b*8 +: 8];
            assign horiz_max_half[b*8 +: 8] = (clamped > p0_b) ? clamped : p0_b;
        end

        for (b = 0; b < 8; b = b + 1) begin : gen_vmax8
            wire [7:0] h_b = q_merged_reg[b*8 +: 8];
            wire [7:0] d_b = dst_rd_data[b*8 +: 8];
            assign vert_max_word[b*8 +: 8] = (h_b > d_b) ? h_b : d_b;
        end
    endgenerate

    wire [1:0] word_grp = sub[2:1];

    always @(posedge clk) begin
        if (!rst_n) begin
            state         <= W_IDLE;
            cfg_pool      <= 1'b0;
            cfg_vert_odd  <= 1'b0;
            cfg_relu      <= 1'b1;
            cfg_shift     <= 4'd0;
            cfg_round_off <= 16'd0;
            cfg_addr0     <= 10'd0;
            cfg_addr1     <= 10'd0;
            sub           <= 3'd0;
            sub_max       <= 3'd7;
            rounded_reg   <= 128'd0;
            lo_word_buf   <= 32'd0;
            p0_half_reg   <= 32'd0;
            q_merged_reg  <= 64'd0;
            dst_wr_en     <= 1'b0;
            dst_wr_addr   <= 10'd0;
            dst_wr_data   <= 64'd0;
            dst_rd_addr   <= 10'd0;
        end else begin
            dst_wr_en <= 1'b0;

            case (state)
                W_IDLE: begin
                    if (start) begin
                        cfg_pool      <= pool_en;
                        cfg_vert_odd  <= pool_vert_odd;
                        cfg_relu      <= relu_en;
                        cfg_shift     <= shift[3:0];
                        cfg_round_off <= (shift[3:0] == 4'd0) ? 16'd0 : (16'd1 << (shift[3:0] - 4'd1));
                        cfg_addr0     <= dst_base_px0;
                        cfg_addr1     <= dst_base_px1;
                        sub           <= 3'd0;
                        sub_max       <= dw_mode ? 3'd1 : 3'd7;
                        state         <= pool_en ? W_P0_ADD : W_Q0_ADD;
                    end
                end

                // Non-pooled Pixel 0
                W_Q0_ADD: begin
                    rounded_reg <= rounded_comb;
                    state       <= W_Q0_WR;
                end

                W_Q0_WR: begin
                    if (!sub[0]) begin
                        lo_word_buf <= quant_half;
                    end else begin
                        dst_wr_en   <= 1'b1;
                        dst_wr_addr <= cfg_addr0 + {8'd0, word_grp};
                        dst_wr_data <= {quant_half, lo_word_buf};
                    end
                    if (sub == sub_max) begin
                        sub   <= 3'd0;
                        state <= W_Q1_ADD;
                    end else begin
                        sub   <= sub + 3'd1;
                        state <= W_Q0_ADD;
                    end
                end

                // Non-pooled Pixel 1
                W_Q1_ADD: begin
                    rounded_reg <= rounded_comb;
                    state       <= W_Q1_WR;
                end

                W_Q1_WR: begin
                    if (!sub[0]) begin
                        lo_word_buf <= quant_half;
                    end else begin
                        dst_wr_en   <= 1'b1;
                        dst_wr_addr <= cfg_addr1 + {8'd0, word_grp};
                        dst_wr_data <= {quant_half, lo_word_buf};
                    end
                    if (sub == sub_max)
                        state <= W_IDLE;
                    else begin
                        sub   <= sub + 3'd1;
                        state <= W_Q1_ADD;
                    end
                end

                // Pooled: Pixel 0 -> Stage 1 then Stage 2 capture
                W_P0_ADD: begin
                    rounded_reg <= rounded_comb;
                    state       <= W_P0_CAP;
                end

                W_P0_CAP: begin
                    p0_half_reg <= quant_half;
                    if (cfg_vert_odd && sub[0])
                        dst_rd_addr <= cfg_addr0 + {8'd0, word_grp};
                    state <= W_P1_ADD;
                end

                // Pooled: Pixel 1 -> Stage 1 then horizontal max
                W_P1_ADD: begin
                    rounded_reg <= rounded_comb;
                    state       <= W_P1_MAX;
                end

                W_P1_MAX: begin
                    if (!sub[0]) begin
                        lo_word_buf <= horiz_max_half;
                        sub         <= sub + 3'd1;
                        state       <= W_P0_ADD;
                    end else if (cfg_vert_odd) begin
                        q_merged_reg <= {horiz_max_half, lo_word_buf};
                        state        <= W_POOL_WR;
                    end else begin
                        dst_wr_en   <= 1'b1;
                        dst_wr_addr <= cfg_addr0 + {8'd0, word_grp};
                        dst_wr_data <= {horiz_max_half, lo_word_buf};
                        if (sub == sub_max)
                            state <= W_IDLE;
                        else begin
                            sub   <= sub + 3'd1;
                            state <= W_P0_ADD;
                        end
                    end
                end

                W_POOL_WR: begin
                    dst_wr_en   <= 1'b1;
                    dst_wr_addr <= cfg_addr0 + {8'd0, word_grp};
                    dst_wr_data <= vert_max_word;
                    if (sub == sub_max)
                        state <= W_IDLE;
                    else begin
                        sub   <= sub + 3'd1;
                        state <= W_P0_ADD;
                    end
                end

                default: state <= W_IDLE;
            endcase
        end
    end

endmodule
