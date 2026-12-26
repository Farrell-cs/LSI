`timescale 1ns / 1ps

// Fast 64-bit Global Average Pooling (8x8x64 in 512 cycles, 8 channels/cycle)
// + Pipelined INT8 FC (64 -> 4) + Integer Top-2 Margin Early-Exit Gate
// + Pipelined On-chip 8x8 Class Activation Map (CAM) and 4-byte Bounding Box (x0, y0, x1, y1),
//   reusing the single FC multiplier pipeline (0 extra DSPs, 0 extra BRAMs).
module early_exit_head #(
    parameter FC_EE_W_FILE   = "fc_ee_weights.hex",
    parameter FC_EE_B_FILE   = "fc_ee_biases.hex",
    parameter FC_DEEP_W_FILE = "fc_deep_weights.hex",
    parameter FC_DEEP_B_FILE = "fc_deep_biases.hex"
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire        cam_start,
    input  wire [1:0]  cam_pred_class,
    input  wire        cam_hflip,
    input  wire        use_deep_head,
    input  wire [4:0]  fc_shift,
    input  wire [4:0]  cam_shift,
    input  wire        ee_enable,
    input  wire signed [15:0] ee_threshold,

    output reg  [10:0] fm_rd_addr,
    input  wire [63:0] fm_rd_data,

    input  wire [5:0]  cam_rd_addr,
    output wire [7:0]  cam_rd_data,
    output reg  [7:0]  bbox_x0,
    output reg  [7:0]  bbox_y0,
    output reg  [7:0]  bbox_x1,
    output reg  [7:0]  bbox_y1,

    output reg         done,
    output reg  [1:0]  pred_class,
    output reg         early_exit_taken,
    output reg  signed [16:0] margin,
    output reg  signed [15:0] logit0,
    output reg  signed [15:0] logit1,
    output reg  signed [15:0] logit2,
    output reg  signed [15:0] logit3
);

    (* ram_style = "distributed" *) reg [7:0] fc_ee_w   [0:255];
    reg [31:0] fc_ee_b   [0:3];
    (* ram_style = "distributed" *) reg [7:0] fc_deep_w [0:255];
    reg [31:0] fc_deep_b [0:3];
    (* ram_style = "distributed" *) reg [7:0] cam_mem   [0:63];

    initial begin
        $readmemh(FC_EE_W_FILE,   fc_ee_w);
        $readmemh(FC_EE_B_FILE,   fc_ee_b);
        $readmemh(FC_DEEP_W_FILE, fc_deep_w);
        $readmemh(FC_DEEP_B_FILE, fc_deep_b);
    end

    localparam [4:0]
        S_IDLE      = 5'd0,
        S_GAP_REQ   = 5'd1,
        S_GAP_ACC   = 5'd2,
        S_FC_INIT   = 5'd3,
        S_FC_PRIME  = 5'd4,
        S_FC_RUN    = 5'd5,
        S_FC_DRAIN  = 5'd6,
        S_FC_SHF    = 5'd7,
        S_FC_STR    = 5'd8,
        S_CMP_RUN   = 5'd9,
        S_DECIDE    = 5'd10,
        S_DONE      = 5'd11,
        S_CAM_RD    = 5'd12,
        S_CAM_LOAD  = 5'd13,
        S_CAM_PRIME = 5'd14,
        S_CAM_RUN   = 5'd15,
        S_CAM_DRAIN = 5'd16,
        S_CAM_SHF   = 5'd17,
        S_CAM_STR   = 5'd18,
        S_BBOX      = 5'd19;

    reg [4:0]  state;
    reg [9:0]  word_idx;
    reg [13:0] gap_sum [0:63];
    reg [7:0]  gap_vec [0:63];

    reg [1:0]  cls_idx;
    reg [5:0]  ch_idx;
    reg [1:0]  cmp_idx;
    reg [4:0]  shift_r;
    reg signed [31:0] round_off_r;
    reg signed [8:0]  gap_s_reg;
    reg signed [7:0]  cur_w_reg;
    reg signed [16:0] fc_prod_reg;
    reg signed [31:0] fc_acc;
    reg signed [31:0] fc_shifted_reg;
    reg signed [15:0] logits [0:3];
    reg signed [15:0] top1_v, top2_v;
    reg [1:0]         top1_i;

    // On-chip CAM & BBox registers
    reg [1:0]  cam_cls_r;
    reg        cam_hflip_r;
    reg [5:0]  cam_pix;
    reg [5:0]  cam_ch;
    reg [63:0] cam_word_buf;
    reg [7:0]  cam_max;
    reg [7:0]  cam_u8_r;
    reg        cam_max_pend;
    reg [2:0]  bb_min_x, bb_min_y, bb_max_x, bb_max_y;

    reg        fc_add_round_r;
    reg [2:0]  gap_grp_r;
    reg [63:0] gap_word_r;
    reg        gap_acc_en_r;
    wire [5:0] ch_next  = ch_idx + 6'd1;
    wire [1:0]  cls_next = cls_idx + 2'd1;
    wire [5:0]  cam_ch_n = cam_ch + 6'd1;
    wire signed [31:0] cur_b   = use_deep_head ? fc_deep_b[cls_idx] : fc_ee_b[cls_idx];
    wire signed [16:0] fc_prod = gap_s_reg * cur_w_reg;

    wire signed [31:0] fc_shifted_comb = (shift_r == 5'd0) ? fc_acc : ($signed(fc_acc) >>> shift_r);
    wire signed [15:0] fc_clamped = (fc_shifted_reg > 32'sd32767)  ? 16'sd32767  :
                                    (fc_shifted_reg < -32'sd32768) ? -16'sd32768 :
                                    fc_shifted_reg[15:0];
    wire [7:0] cam_u8 = fc_shifted_reg[31] ? 8'd0 :
                        ((fc_shifted_reg > 32'sd255) ? 8'd255 : fc_shifted_reg[7:0]);

    wire signed [16:0] margin_w = $signed({top1_v[15], top1_v}) - $signed({top2_v[15], top2_v});
    wire signed [15:0] cmp_val  = logits[cmp_idx];

    wire [2:0] bx = cam_pix[2:0];
    wire [2:0] by = cam_pix[5:3];
    wire [5:0] cam_pix_next = cam_pix + 6'd1;
    wire [5:0] cam_fm_pix   = cam_hflip_r ? {cam_pix[5:3], ~cam_pix[2:0]} : cam_pix;
    wire [5:0] cam_fm_pix_n = cam_hflip_r ? {cam_pix_next[5:3], ~cam_pix_next[2:0]} : cam_pix_next;
    reg  [7:0] cam_rd_data_r;
    assign     cam_rd_data  = cam_rd_data_r;
    wire [7:0] cam_bbox_rd  = cam_mem[cam_pix];
    wire       bb_hit       = (cam_bbox_rd >= {1'b0, cam_max[7:1]});
    wire [2:0] n_min_x = (bb_hit && (bx < bb_min_x)) ? bx : bb_min_x;
    wire [2:0] n_min_y = (bb_hit && (by < bb_min_y)) ? by : bb_min_y;
    wire [2:0] n_max_x = (bb_hit && (bx > bb_max_x)) ? bx : bb_max_x;
    wire [2:0] n_max_y = (bb_hit && (by > bb_max_y)) ? by : bb_max_y;

    wire signed [31:0] fc_acc_inc = fc_add_round_r
        ? round_off_r
        : {{15{fc_prod_reg[16]}}, fc_prod_reg};

    integer i, b;

    always @(posedge clk) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            done             <= 1'b0;
            pred_class       <= 2'd0;
            early_exit_taken <= 1'b0;
            margin           <= 17'sd0;
            fm_rd_addr       <= 11'd0;
            word_idx         <= 10'd0;
            cls_idx          <= 2'd0;
            ch_idx           <= 6'd0;
            cmp_idx          <= 2'd0;
            shift_r          <= 5'd5;
            round_off_r      <= 32'sd16;
            gap_s_reg        <= 9'sd0;
            cur_w_reg        <= 8'sd0;
            fc_prod_reg      <= 17'sd0;
            fc_acc           <= 32'sd0;
            fc_shifted_reg   <= 32'sd0;
            fc_add_round_r   <= 1'b0;
            gap_grp_r        <= 3'd0;
            gap_word_r       <= 64'd0;
            gap_acc_en_r     <= 1'b0;
            top1_v           <= -16'sd32768;
            top2_v           <= -16'sd32768;
            top1_i           <= 2'd0;
            logit0           <= 16'sd0;
            logit1           <= 16'sd0;
            logit2           <= 16'sd0;
            logit3           <= 16'sd0;
            cam_cls_r        <= 2'd0;
            cam_hflip_r      <= 1'b0;
            cam_pix          <= 6'd0;
            cam_ch           <= 6'd0;
            cam_word_buf     <= 64'd0;
            cam_max          <= 8'd0;
            cam_u8_r         <= 8'd0;
            cam_max_pend     <= 1'b0;
            cam_rd_data_r    <= 8'd0;
            bb_min_x         <= 3'd0;
            bb_min_y         <= 3'd0;
            bb_max_x         <= 3'd0;
            bb_max_y         <= 3'd0;
            bbox_x0          <= 8'd0;
            bbox_y0          <= 8'd0;
            bbox_x1          <= 8'd0;
            bbox_y1          <= 8'd0;
            for (i = 0; i < 64; i = i + 1) begin
                gap_sum[i] <= 14'd0;
                gap_vec[i] <= 8'd0;
            end
            for (i = 0; i < 4; i = i + 1)
                logits[i] <= 16'sd0;
        end else begin
            done           <= 1'b0;
            fc_add_round_r <= 1'b0;
            cam_rd_data_r  <= cam_mem[cam_rd_addr];
            if (cam_max_pend) begin
                cam_max_pend <= 1'b0;
                if (cam_u8_r > cam_max)
                    cam_max <= cam_u8_r;
            end
            case (state)
                S_IDLE: begin
                    if (start) begin
                        for (i = 0; i < 64; i = i + 1)
                            gap_sum[i] <= 14'd0;
                        shift_r     <= fc_shift;
                        round_off_r <= (fc_shift == 5'd0) ? 32'sd0 : (32'sd1 <<< (fc_shift - 5'd1));
                        word_idx     <= 10'd0;
                        gap_acc_en_r <= 1'b0;
                        fm_rd_addr   <= 11'd0;
                        state        <= S_GAP_REQ;
                    end else if (cam_start) begin
                        shift_r     <= cam_shift;
                        round_off_r <= (cam_shift == 5'd0) ? 32'sd0 : (32'sd1 <<< (cam_shift - 5'd1));
                        cam_cls_r   <= cam_pred_class;
                        cam_hflip_r <= cam_hflip;
                        cam_pix     <= 6'd0;
                        cam_ch      <= 6'd0;
                        cam_max     <= 8'd0;
                        fm_rd_addr  <= cam_hflip ? 11'd56 : 11'd0;
                        state       <= S_CAM_RD;
                    end
                end

                S_GAP_REQ: begin
                    word_idx     <= 10'd1;
                    gap_grp_r    <= 3'd0;
                    gap_acc_en_r <= 1'b0;
                    fm_rd_addr   <= 11'd1;
                    state        <= S_GAP_ACC;
                end

                // Accumulate 8 channels per cycle across 512 words (8x8x64 = 4,096 B) via gap_word_r
                S_GAP_ACC: begin
                    gap_word_r <= fm_rd_data;
                    if (gap_acc_en_r) begin
                        for (b = 0; b < 8; b = b + 1) begin
                            case (gap_grp_r)
                                3'd0:    gap_sum[0  + b] <= gap_sum[0  + b] + {6'd0, gap_word_r[b*8 +: 8]};
                                3'd1:    gap_sum[8  + b] <= gap_sum[8  + b] + {6'd0, gap_word_r[b*8 +: 8]};
                                3'd2:    gap_sum[16 + b] <= gap_sum[16 + b] + {6'd0, gap_word_r[b*8 +: 8]};
                                3'd3:    gap_sum[24 + b] <= gap_sum[24 + b] + {6'd0, gap_word_r[b*8 +: 8]};
                                3'd4:    gap_sum[32 + b] <= gap_sum[32 + b] + {6'd0, gap_word_r[b*8 +: 8]};
                                3'd5:    gap_sum[40 + b] <= gap_sum[40 + b] + {6'd0, gap_word_r[b*8 +: 8]};
                                3'd6:    gap_sum[48 + b] <= gap_sum[48 + b] + {6'd0, gap_word_r[b*8 +: 8]};
                                default: gap_sum[56 + b] <= gap_sum[56 + b] + {6'd0, gap_word_r[b*8 +: 8]};
                            endcase
                        end
                        gap_grp_r <= gap_grp_r + 3'd1;
                    end

                    if (word_idx == 10'd513) begin
                        cls_idx      <= 2'd0;
                        gap_acc_en_r <= 1'b0;
                        state        <= S_FC_INIT;
                    end else begin
                        gap_acc_en_r <= 1'b1;
                        if (word_idx < 10'd511)
                            fm_rd_addr <= {1'b0, word_idx} + 11'd1;
                        word_idx <= word_idx + 10'd1;
                    end
                end

                S_FC_INIT: begin
                    for (i = 0; i < 64; i = i + 1)
                        gap_vec[i] <= gap_sum[i][13:6];
                    gap_s_reg      <= {1'b0, gap_sum[0][13:6]};
                    cur_w_reg      <= use_deep_head ? fc_deep_w[8'd0] : fc_ee_w[8'd0];
                    fc_acc         <= cur_b;
                    fc_add_round_r <= 1'b1;
                    ch_idx         <= 6'd0;
                    state          <= S_FC_PRIME;
                end

                S_FC_PRIME: begin
                    fc_acc      <= fc_acc + fc_acc_inc;
                    fc_prod_reg <= fc_prod;
                    ch_idx      <= 6'd1;
                    gap_s_reg   <= {1'b0, gap_vec[1]};
                    cur_w_reg   <= use_deep_head ? fc_deep_w[{cls_idx, 6'd1}]
                                                 : fc_ee_w[{cls_idx, 6'd1}];
                    state       <= S_FC_RUN;
                end

                S_FC_RUN: begin
                    fc_acc      <= fc_acc + fc_acc_inc;
                    fc_prod_reg <= fc_prod;
                    if (ch_idx == 6'd63) begin
                        state <= S_FC_DRAIN;
                    end else begin
                        ch_idx    <= ch_next;
                        gap_s_reg <= {1'b0, gap_vec[ch_next]};
                        cur_w_reg <= use_deep_head ? fc_deep_w[{cls_idx, ch_next}]
                                                   : fc_ee_w[{cls_idx, ch_next}];
                    end
                end

                S_FC_DRAIN: begin
                    fc_acc <= fc_acc + fc_acc_inc;
                    state  <= S_FC_SHF;
                end

                S_FC_SHF: begin
                    fc_shifted_reg <= fc_shifted_comb;
                    state          <= S_FC_STR;
                end

                S_FC_STR: begin
                    logits[cls_idx] <= fc_clamped;
                    if (cls_idx == 2'd3) begin
                        top1_v  <= -16'sd32768;
                        top2_v  <= -16'sd32768;
                        top1_i  <= 2'd0;
                        cmp_idx <= 2'd0;
                        state   <= S_CMP_RUN;
                    end else begin
                        cls_idx        <= cls_next;
                        fc_acc         <= use_deep_head ? fc_deep_b[cls_next] : fc_ee_b[cls_next];
                        fc_add_round_r <= 1'b1;
                        ch_idx         <= 6'd0;
                        gap_s_reg      <= {1'b0, gap_vec[0]};
                        cur_w_reg      <= use_deep_head ? fc_deep_w[{cls_next, 6'd0}]
                                                        : fc_ee_w[{cls_next, 6'd0}];
                        state          <= S_FC_PRIME;
                    end
                end

                S_CMP_RUN: begin
                    if (cmp_idx == 2'd0) begin
                        top1_v <= cmp_val;
                        top1_i <= 2'd0;
                        top2_v <= -16'sd32768;
                    end else if (cmp_val > top1_v) begin
                        top2_v <= top1_v;
                        top1_v <= cmp_val;
                        top1_i <= cmp_idx;
                    end else if (cmp_val > top2_v) begin
                        top2_v <= cmp_val;
                    end

                    if (cmp_idx == 2'd3)
                        state <= S_DECIDE;
                    else
                        cmp_idx <= cmp_idx + 2'd1;
                end

                S_DECIDE: begin
                    pred_class       <= top1_i;
                    logit0           <= logits[0];
                    logit1           <= logits[1];
                    logit2           <= logits[2];
                    logit3           <= logits[3];
                    margin           <= margin_w;
                    early_exit_taken <= (!use_deep_head) && ee_enable &&
                                        (margin_w >= $signed({ee_threshold[15], ee_threshold}));
                    state            <= S_DONE;
                end

                // On-chip 8x8 CAM: dot(fm[y][x], fc_w[pred_class]) >>> cam_shift, ReLU clamp [0..255]
                // Pipelined at 1 ch/cycle with pixel p+1 word-0 prefetch during drain.
                S_CAM_RD: begin
                    state <= S_CAM_LOAD;
                end

                S_CAM_LOAD: begin
                    cam_word_buf <= fm_rd_data;
                    gap_s_reg    <= {1'b0, fm_rd_data[7:0]};
                    cur_w_reg    <= use_deep_head ? fc_deep_w[{cam_cls_r, 6'd0}]
                                                  : fc_ee_w[{cam_cls_r, 6'd0}];
                    fc_acc       <= round_off_r;
                    cam_ch       <= 6'd0;
                    if (cam_ch_n[5:3] < 3'd7)
                        fm_rd_addr <= {2'd0, cam_fm_pix, cam_ch_n[5:3] + 3'd1};
                    state        <= S_CAM_PRIME;
                end

                S_CAM_PRIME: begin
                    fc_prod_reg <= fc_prod;
                    cam_ch      <= 6'd1;
                    gap_s_reg   <= {1'b0, cam_word_buf[15:8]};
                    cur_w_reg   <= use_deep_head ? fc_deep_w[{cam_cls_r, 6'd1}]
                                                 : fc_ee_w[{cam_cls_r, 6'd1}];
                    state       <= S_CAM_RUN;
                end

                S_CAM_RUN: begin
                    fc_acc      <= fc_acc + fc_acc_inc;
                    fc_prod_reg <= fc_prod;
                    if (cam_ch == 6'd63) begin
                        if (cam_pix < 6'd63)
                            fm_rd_addr <= {2'd0, cam_fm_pix_n, 3'd0};
                        state <= S_CAM_DRAIN;
                    end else begin
                        if (cam_ch[2:0] == 3'd7) begin
                            cam_word_buf <= fm_rd_data;
                            gap_s_reg    <= {1'b0, fm_rd_data[7:0]};
                            if (cam_ch_n[5:3] < 3'd7)
                                fm_rd_addr <= {2'd0, cam_fm_pix, cam_ch_n[5:3] + 3'd1};
                        end else begin
                            gap_s_reg <= {1'b0, cam_word_buf[cam_ch_n[2:0]*8 +: 8]};
                        end
                        cur_w_reg <= use_deep_head ? fc_deep_w[{cam_cls_r, cam_ch_n}]
                                                   : fc_ee_w[{cam_cls_r, cam_ch_n}];
                        cam_ch <= cam_ch_n;
                    end
                end

                S_CAM_DRAIN: begin
                    fc_acc <= fc_acc + fc_acc_inc;
                    state  <= S_CAM_SHF;
                end

                S_CAM_SHF: begin
                    fc_shifted_reg <= fc_shifted_comb;
                    state          <= S_CAM_STR;
                end

                S_CAM_STR: begin
                    cam_mem[cam_pix] <= cam_u8;
                    cam_u8_r         <= cam_u8;
                    cam_max_pend     <= 1'b1;
                    if (cam_pix == 6'd63) begin
                        cam_pix  <= 6'd0;
                        bb_min_x <= 3'd7;
                        bb_min_y <= 3'd7;
                        bb_max_x <= 3'd0;
                        bb_max_y <= 3'd0;
                        state    <= S_BBOX;
                    end else begin
                        cam_pix <= cam_pix_next;
                        cam_ch  <= 6'd0;
                        state   <= S_CAM_LOAD;
                    end
                end

                S_BBOX: begin
                    if (cam_max_pend) begin
                        // Wait 1 cycle for pixel 63 cam_max_pend update
                    end else if (cam_max == 8'd0) begin
                        bbox_x0 <= 8'd0;
                        bbox_y0 <= 8'd0;
                        bbox_x1 <= 8'd0;
                        bbox_y1 <= 8'd0;
                        state   <= S_DONE;
                    end else begin
                        bb_min_x <= n_min_x;
                        bb_min_y <= n_min_y;
                        bb_max_x <= n_max_x;
                        bb_max_y <= n_max_y;
                        if (cam_pix == 6'd63) begin
                            bbox_x0 <= {5'd0, n_min_x};
                            bbox_y0 <= {5'd0, n_min_y};
                            bbox_x1 <= {5'd0, n_max_x};
                            bbox_y1 <= {5'd0, n_max_y};
                            state   <= S_DONE;
                        end else begin
                            cam_pix <= cam_pix + 6'd1;
                        end
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
