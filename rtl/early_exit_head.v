`timescale 1ns / 1ps

// Global Average Pooling (8x8x32 -> 32 via sum >> 6) + INT8 FC (32 -> 4)
// + Integer Top-2 Margin Early-Exit Gate.
module early_exit_head #(
    parameter FC_EE_W_FILE   = "fc_ee_weights.hex",
    parameter FC_EE_B_FILE   = "fc_ee_biases.hex",
    parameter FC_DEEP_W_FILE = "fc_deep_weights.hex",
    parameter FC_DEEP_B_FILE = "fc_deep_biases.hex",
    parameter FC_SHIFT       = 5
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire        use_deep_head,
    input  wire        ee_enable,
    input  wire signed [15:0] ee_threshold,

    output reg  [10:0] fm_rd_addr,
    input  wire [7:0]  fm_rd_data,

    output reg         done,
    output reg  [1:0]  pred_class,
    output reg         early_exit_taken,
    output reg  signed [15:0] logit0,
    output reg  signed [15:0] logit1,
    output reg  signed [15:0] logit2,
    output reg  signed [15:0] logit3
);

    reg [7:0]  fc_ee_w   [0:127];
    reg [31:0] fc_ee_b   [0:3];
    reg [7:0]  fc_deep_w [0:127];
    reg [31:0] fc_deep_b [0:3];

    initial begin
        $readmemh(FC_EE_W_FILE,   fc_ee_w);
        $readmemh(FC_EE_B_FILE,   fc_ee_b);
        $readmemh(FC_DEEP_W_FILE, fc_deep_w);
        $readmemh(FC_DEEP_B_FILE, fc_deep_b);
    end

    localparam [3:0]
        S_IDLE    = 4'd0,
        S_GAP_REQ = 4'd1,
        S_GAP_ACC = 4'd2,
        S_FC_INIT = 4'd3,
        S_FC_MUL  = 4'd4,
        S_FC_ACC  = 4'd5,
        S_FC_STR  = 4'd6,
        S_CMP_RUN = 4'd7,
        S_DECIDE  = 4'd8,
        S_DONE    = 4'd9;

    reg [3:0]  state;
    reg [11:0] idx;
    reg [13:0] gap_sum [0:31];
    reg [7:0]  gap_vec [0:31];

    reg [1:0]  cls_idx;
    reg [4:0]  ch_idx;
    reg [1:0]  cmp_idx;
    reg signed [8:0]  gap_s_reg;
    reg signed [7:0]  cur_w_reg;
    reg signed [16:0] fc_prod_reg;
    reg signed [31:0] fc_acc;
    reg signed [15:0] logits [0:3];
    reg signed [15:0] top1_v, top2_v;
    reg [1:0]         top1_i;

    wire [4:0]  gap_ch  = idx[4:0] - 5'd1;
    wire [4:0]  ch_next = ch_idx + 5'd1;
    wire [1:0]  cls_next = cls_idx + 2'd1;
    wire signed [31:0] cur_b   = use_deep_head ? fc_deep_b[cls_idx] : fc_ee_b[cls_idx];
    wire signed [16:0] fc_prod = gap_s_reg * cur_w_reg;

    wire signed [31:0] fc_rounded = (FC_SHIFT == 0)
        ? fc_acc
        : ($signed(fc_acc + (32'sd1 <<< (FC_SHIFT - 1))) >>> FC_SHIFT);
    wire signed [15:0] fc_clamped = (fc_rounded > 32'sd32767)  ? 16'sd32767  :
                                    (fc_rounded < -32'sd32768) ? -16'sd32768 :
                                    fc_rounded[15:0];

    integer i;
    wire signed [16:0] margin_w = $signed({top1_v[15], top1_v}) - $signed({top2_v[15], top2_v});
    wire signed [15:0] cmp_val  = logits[cmp_idx];

    always @(posedge clk) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            done             <= 1'b0;
            pred_class       <= 2'd0;
            early_exit_taken <= 1'b0;
            fm_rd_addr       <= 11'd0;
            idx              <= 12'd0;
            cls_idx          <= 2'd0;
            ch_idx           <= 5'd0;
            cmp_idx          <= 2'd0;
            gap_s_reg        <= 9'sd0;
            cur_w_reg        <= 8'sd0;
            fc_prod_reg      <= 17'sd0;
            fc_acc           <= 32'sd0;
            top1_v           <= -16'sd32768;
            top2_v           <= -16'sd32768;
            top1_i           <= 2'd0;
            logit0           <= 16'sd0;
            logit1           <= 16'sd0;
            logit2           <= 16'sd0;
            logit3           <= 16'sd0;
            for (i = 0; i < 32; i = i + 1) begin
                gap_sum[i] <= 14'd0;
                gap_vec[i] <= 8'd0;
            end
            for (i = 0; i < 4; i = i + 1) begin
                logits[i] <= 16'sd0;
            end
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        for (i = 0; i < 32; i = i + 1)
                            gap_sum[i] <= 14'd0;
                        idx        <= 12'd0;
                        fm_rd_addr <= 11'd0;
                        state      <= S_GAP_REQ;
                    end
                end

                S_GAP_REQ: begin
                    idx        <= 12'd1;
                    fm_rd_addr <= 11'd1;
                    state      <= S_GAP_ACC;
                end

                S_GAP_ACC: begin
                    gap_sum[gap_ch] <= gap_sum[gap_ch] + {6'd0, fm_rd_data};
                    if (idx == 12'd2048) begin
                        cls_idx <= 2'd0;
                        state   <= S_FC_INIT;
                    end else begin
                        if (idx < 12'd2047)
                            fm_rd_addr <= idx[10:0] + 11'd1;
                        idx <= idx + 12'd1;
                    end
                end

                S_FC_INIT: begin
                    for (i = 0; i < 32; i = i + 1)
                        gap_vec[i] <= gap_sum[i][13:6];
                    gap_s_reg <= {1'b0, gap_sum[0][13:6]};
                    cur_w_reg <= use_deep_head ? fc_deep_w[7'd0] : fc_ee_w[7'd0];
                    fc_acc    <= cur_b;
                    ch_idx    <= 5'd0;
                    state     <= S_FC_MUL;
                end

                S_FC_MUL: begin
                    fc_prod_reg <= fc_prod;
                    state       <= S_FC_ACC;
                end

                S_FC_ACC: begin
                    fc_acc <= fc_acc + {{15{fc_prod_reg[16]}}, fc_prod_reg};
                    if (ch_idx == 5'd31) begin
                        state <= S_FC_STR;
                    end else begin
                        ch_idx    <= ch_next;
                        gap_s_reg <= {1'b0, gap_vec[ch_next]};
                        cur_w_reg <= use_deep_head ? fc_deep_w[{cls_idx, ch_next}]
                                                   : fc_ee_w[{cls_idx, ch_next}];
                        state     <= S_FC_MUL;
                    end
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
                        cls_idx   <= cls_next;
                        fc_acc    <= use_deep_head ? fc_deep_b[cls_next] : fc_ee_b[cls_next];
                        ch_idx    <= 5'd0;
                        gap_s_reg <= {1'b0, gap_vec[0]};
                        cur_w_reg <= use_deep_head ? fc_deep_w[{cls_next, 5'd0}]
                                                   : fc_ee_w[{cls_next, 5'd0}];
                        state     <= S_FC_MUL;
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
                    early_exit_taken <= (!use_deep_head) && ee_enable &&
                                        (margin_w >= $signed({ee_threshold[15], ee_threshold}));
                    state            <= S_DONE;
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
