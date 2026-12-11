`timescale 1ns / 1ps

module conv_layer_ctrl (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,

    input  wire [5:0]  in_w,
    input  wire [5:0]  in_h,
    input  wire [6:0]  in_ch,
    input  wire [6:0]  out_ch,
    input  wire [1:0]  stride,
    input  wire        pool_en,
    input  wire [11:0] w_base,
    input  wire [7:0]  b_base,
    input  wire [4:0]  shift,

    output reg  [12:0] src_rd_addr,
    input  wire [7:0]  src_rd_data,

    output reg         dst_wr_en,
    output reg  [12:0] dst_wr_addr,
    output reg  [7:0]  dst_wr_data,
    output reg  [12:0] dst_rd_addr,
    input  wire [7:0]  dst_rd_data,

    output reg  [11:0] w_rd_addr,
    input  wire [255:0] w_rd_data,

    output reg  [7:0]  b_rd_addr,
    input  wire [31:0] b_rd_data,

    output reg         done
);

    localparam [3:0]
        S_IDLE       = 4'd0,
        S_LB_CHECK   = 4'd1,
        S_LB_LOAD    = 4'd2,
        S_LB_MAP     = 4'd3,
        S_BIAS_REQ   = 4'd4,
        S_BIAS_CAP   = 4'd5,
        S_MAC_RUN    = 4'd6,
        S_MAC_DRAIN1 = 4'd7,
        S_MAC_DRAIN2 = 4'd8,
        S_MAC_DRAIN3 = 4'd9,
        S_MAC_DRAIN4 = 4'd10,
        S_WB_CAP     = 4'd11,
        S_WB_POOL_R  = 4'd12,
        S_WB_WRITE   = 4'd13,
        S_NEXT_STEP  = 4'd14,
        S_DONE       = 4'd15;

    reg [3:0] state;

    wire [5:0] out_w     = (stride == 2'd2) ? {1'b0, in_w[5:1]} : in_w;
    wire [5:0] out_h     = (stride == 2'd2) ? {1'b0, in_h[5:1]} : in_h;
    wire [1:0] num_tiles = out_ch[6:5]; // 32 -> 1 tile, 64 -> 2 tiles
    wire [9:0] row_bytes = (in_ch == 7'd3)  ? 10'd96  :
                           (in_ch == 7'd64) ? 10'd512 :
                           (in_w  == 6'd16) ? 10'd512 : 10'd256;

    reg [5:0] oy, ox;
    reg [1:0] oc_tile;
    reg       bias_loaded;
    reg [1:0] bias_loaded_tile;

    // 3-row line buffer state
    reg signed [6:0] bank_row [0:2];
    reg [1:0]        next_wr_bank;
    reg [1:0]        chk_k;
    reg [1:0]        ky_bank [0:2];
    reg              ky_oob  [0:2];

    reg              lb_wr_en;
    reg [1:0]        lb_wr_bank;
    reg [8:0]        lb_wr_addr;
    reg [7:0]        lb_wr_data;
    reg [1:0]        lb_rd_bank;
    reg [8:0]        lb_rd_addr;
    wire [7:0]       lb_rd_data;

    reg [9:0]        lb_cnt;
    reg [12:0]       lb_src_base;
    reg signed [6:0] lb_target_y;

    line_buffer_3row u_lb (
        .clk     (clk),
        .wr_en   (lb_wr_en),
        .wr_bank (lb_wr_bank),
        .wr_addr (lb_wr_addr),
        .wr_data (lb_wr_data),
        .rd_bank (lb_rd_bank),
        .rd_addr (lb_rd_addr),
        .rd_data (lb_rd_data)
    );

    // MAC array signals (32 parallel lanes)
    reg          clear_acc;
    reg          en_mac;
    reg          pipe_valid_d1;
    reg          pipe_pad_d1;
    reg          pipe_pad_d2;
    reg [1023:0] bias_vec;
    reg [5:0]    bias_idx;
    wire [255:0] mac_out_vec;
    reg [255:0]  wb_buf;

    wire signed [7:0] mac_act_in = pipe_pad_d2 ? 8'sd0 : lb_rd_data;

    mac_array_32 u_mac (
        .clk        (clk),
        .rst_n      (rst_n),
        .clear_acc  (clear_acc),
        .en_mac     (en_mac),
        .act_in     (mac_act_in),
        .weight_vec (w_rd_data),
        .bias_vec   (bias_vec),
        .shift      (shift),
        .out_vec    (mac_out_vec)
    );

    // Kernel loop counters
    reg [1:0]  ky, kx;
    reg [6:0]  ic;
    reg [11:0] w_cur_addr;
    reg [4:0]  wb_lane;

    wire signed [6:0] iy_base = (stride == 2'd2) ? $signed({oy[5:0], 1'b0}) : $signed({1'b0, oy});
    wire signed [6:0] ix_base = (stride == 2'd2) ? $signed({ox[5:0], 1'b0}) : $signed({1'b0, ox});
    wire signed [6:0] cur_x   = ix_base + $signed({5'd0, kx}) - 7'sd1;
    wire              x_oob   = (cur_x < 7'sd0) || (cur_x >= $signed({1'b0, in_w}));
    wire              cur_pad = ky_oob[ky] || x_oob;

    wire signed [6:0] chk_y         = iy_base + $signed({5'd0, chk_k}) - 7'sd1;
    wire              chk_in_bounds = (chk_y >= 7'sd0) && (chk_y < $signed({1'b0, in_h}));
    wire              chk_hit       = (bank_row[0] == chk_y) || (bank_row[1] == chk_y) || (bank_row[2] == chk_y);

    wire [11:0] tile_w_stride = {2'd0, in_ch, 3'd0} + {5'd0, in_ch}; // 9 * in_ch
    wire [11:0] oc_tile_w_off = oc_tile[0] ? tile_w_stride : 12'd0;
    wire [7:0]  b_tile_base   = b_base + {2'd0, oc_tile[0], 5'd0};

    wire [5:0]  oy_eff        = pool_en ? {1'b0, oy[5:1]} : oy;
    wire [5:0]  ox_eff        = pool_en ? {1'b0, ox[5:1]} : ox;
    wire [5:0]  out_w_eff     = pool_en ? {1'b0, out_w[5:1]} : out_w;
    wire [7:0]  dst_pixel_idx = (out_w_eff == 6'd16) ? {oy_eff[3:0], ox_eff[3:0]}
                                                     : {2'd0, oy_eff[2:0], ox_eff[2:0]};
    wire [12:0] dst_pixel_base = (out_ch == 7'd32) ? {dst_pixel_idx, 5'd0}
                                                   : {1'b0, dst_pixel_idx[5:0], 6'd0};

    reg  [12:0] dst_base_reg;
    wire [12:0] dst_lane_addr     = dst_base_reg + {8'd0, wb_lane};
    wire        pool_first_corner = (!oy[0]) && (!ox[0]);

    wire [8:0]  lb_x_off = (in_ch == 7'd3)  ? ({2'd0, cur_x[5:0], 1'b0} + {3'd0, cur_x[5:0]}) :
                           (in_ch == 7'd32) ? {cur_x[3:0], 5'd0} :
                                              {cur_x[2:0], 6'd0};

    wire [12:0] chk_src_base = (row_bytes == 10'd96)  ? ({1'b0, chk_y[5:0], 6'd0} + {2'd0, chk_y[5:0], 5'd0}) :
                               (row_bytes == 10'd256) ? {2'd0, chk_y[2:0], 8'd0} :
                                                        {chk_y[3:0], 9'd0};

    wire [9:0]  lb_cnt_m1  = lb_cnt - 10'd1;
    wire [7:0]  wb_cur_val = wb_buf[wb_lane*8 +: 8];

    integer m;

    always @(posedge clk) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            done             <= 1'b0;
            oy               <= 6'd0;
            ox               <= 6'd0;
            oc_tile          <= 2'd0;
            bias_loaded      <= 1'b0;
            bias_loaded_tile <= 2'd0;
            next_wr_bank     <= 2'd0;
            chk_k            <= 2'd0;
            lb_wr_en         <= 1'b0;
            lb_wr_bank       <= 2'd0;
            lb_wr_addr       <= 9'd0;
            lb_wr_data       <= 8'd0;
            lb_rd_bank       <= 2'd0;
            lb_rd_addr       <= 9'd0;
            lb_cnt           <= 10'd0;
            lb_src_base      <= 13'd0;
            lb_target_y      <= -7'sd2;
            src_rd_addr      <= 13'd0;
            dst_wr_en        <= 1'b0;
            dst_wr_addr      <= 13'd0;
            dst_wr_data      <= 8'd0;
            dst_rd_addr      <= 13'd0;
            w_rd_addr        <= 12'd0;
            b_rd_addr        <= 8'd0;
            clear_acc        <= 1'b0;
            en_mac           <= 1'b0;
            pipe_valid_d1    <= 1'b0;
            pipe_pad_d1      <= 1'b0;
            pipe_pad_d2      <= 1'b0;
            bias_vec         <= 1024'd0;
            bias_idx         <= 6'd0;
            wb_buf           <= 256'd0;
            ky               <= 2'd0;
            kx               <= 2'd0;
            ic               <= 7'd0;
            w_cur_addr       <= 12'd0;
            wb_lane          <= 5'd0;
            dst_base_reg     <= 13'd0;
            for (m = 0; m < 3; m = m + 1) begin
                bank_row[m] <= -7'sd2;
                ky_bank[m]  <= 2'd0;
                ky_oob[m]   <= 1'b1;
            end
        end else begin
            done        <= 1'b0;
            lb_wr_en    <= 1'b0;
            dst_wr_en   <= 1'b0;
            clear_acc   <= 1'b0;
            en_mac      <= pipe_valid_d1;
            pipe_pad_d2 <= pipe_pad_d1;

            case (state)
                S_IDLE: begin
                    pipe_valid_d1 <= 1'b0;
                    if (start) begin
                        oy               <= 6'd0;
                        ox               <= 6'd0;
                        oc_tile          <= 2'd0;
                        bias_loaded      <= 1'b0;
                        bias_loaded_tile <= 2'd0;
                        next_wr_bank     <= 2'd0;
                        chk_k            <= 2'd0;
                        for (m = 0; m < 3; m = m + 1)
                            bank_row[m] <= -7'sd2;
                        state <= S_LB_CHECK;
                    end
                end

                S_LB_CHECK: begin
                    if (chk_in_bounds && !chk_hit) begin
                        lb_target_y <= chk_y;
                        lb_src_base <= chk_src_base;
                        src_rd_addr <= chk_src_base;
                        lb_cnt      <= 10'd0;
                        state       <= S_LB_LOAD;
                    end else begin
                        if (chk_k == 2'd2) begin
                            state <= S_LB_MAP;
                        end else begin
                            chk_k <= chk_k + 2'd1;
                        end
                    end
                end

                S_LB_LOAD: begin
                    if (lb_cnt > 10'd0) begin
                        lb_wr_en   <= 1'b1;
                        lb_wr_bank <= next_wr_bank;
                        lb_wr_addr <= lb_cnt_m1[8:0];
                        lb_wr_data <= src_rd_data;
                    end

                    if (lb_cnt == row_bytes) begin
                        bank_row[next_wr_bank] <= lb_target_y;
                        next_wr_bank <= (next_wr_bank == 2'd2) ? 2'd0 : (next_wr_bank + 2'd1);
                        if (chk_k == 2'd2) begin
                            state <= S_LB_MAP;
                        end else begin
                            chk_k <= chk_k + 2'd1;
                            state <= S_LB_CHECK;
                        end
                    end else begin
                        if (lb_cnt + 10'd1 < row_bytes)
                            src_rd_addr <= lb_src_base + {3'd0, lb_cnt} + 13'd1;
                        lb_cnt <= lb_cnt + 10'd1;
                    end
                end

                S_LB_MAP: begin
                    for (m = 0; m < 3; m = m + 1) begin
                        if ((iy_base + m - 1 < 0) || (iy_base + m - 1 >= $signed({1'b0, in_h}))) begin
                            ky_oob[m]  <= 1'b1;
                            ky_bank[m] <= 2'd0;
                        end else begin
                            ky_oob[m] <= 1'b0;
                            if (bank_row[0] == (iy_base + m - 1))      ky_bank[m] <= 2'd0;
                            else if (bank_row[1] == (iy_base + m - 1)) ky_bank[m] <= 2'd1;
                            else                                        ky_bank[m] <= 2'd2;
                        end
                    end
                    ox      <= 6'd0;
                    oc_tile <= 2'd0;
                    // Reuse cached biases when single-tile layer already loaded them
                    if (bias_loaded && (bias_loaded_tile == 2'd0)) begin
                        clear_acc     <= 1'b1;
                        pipe_valid_d1 <= 1'b0;
                        ky            <= 2'd0;
                        kx            <= 2'd0;
                        ic            <= 7'd0;
                        w_cur_addr    <= w_base;
                        state         <= S_MAC_RUN;
                    end else begin
                        bias_idx  <= 6'd0;
                        b_rd_addr <= b_base;
                        state     <= S_BIAS_REQ;
                    end
                end

                S_BIAS_REQ: begin
                    b_rd_addr <= b_tile_base + 8'd1;
                    bias_idx  <= 6'd1;
                    state     <= S_BIAS_CAP;
                end

                S_BIAS_CAP: begin
                    bias_vec[(bias_idx - 6'd1)*32 +: 32] <= b_rd_data;
                    if (bias_idx == 6'd32) begin
                        bias_loaded      <= 1'b1;
                        bias_loaded_tile <= oc_tile;
                        clear_acc        <= 1'b1;
                        pipe_valid_d1    <= 1'b0;
                        ky               <= 2'd0;
                        kx               <= 2'd0;
                        ic               <= 7'd0;
                        w_cur_addr       <= w_base + oc_tile_w_off;
                        state            <= S_MAC_RUN;
                    end else begin
                        if (bias_idx < 6'd31)
                            b_rd_addr <= b_tile_base + {2'd0, bias_idx} + 8'd1;
                        bias_idx <= bias_idx + 6'd1;
                    end
                end

                S_MAC_RUN: begin
                    lb_rd_bank    <= ky_bank[ky];
                    lb_rd_addr    <= cur_pad ? 9'd0 : (lb_x_off + {2'd0, ic});
                    w_rd_addr     <= w_cur_addr;
                    pipe_valid_d1 <= 1'b1;
                    pipe_pad_d1   <= cur_pad;
                    w_cur_addr    <= w_cur_addr + 12'd1;

                    if (ic == in_ch - 7'd1) begin
                        ic <= 7'd0;
                        if (kx == 2'd2) begin
                            kx <= 2'd0;
                            if (ky == 2'd2) begin
                                state <= S_MAC_DRAIN1;
                            end else begin
                                ky <= ky + 2'd1;
                            end
                        end else begin
                            kx <= kx + 2'd1;
                        end
                    end else begin
                        ic <= ic + 7'd1;
                    end
                end

                // 4-cycle pipeline drain: BRAM read -> DSP48E1 A/B/D reg -> DSP48E1 mult reg -> acc add
                S_MAC_DRAIN1: begin
                    pipe_valid_d1 <= 1'b0;
                    state         <= S_MAC_DRAIN2;
                end

                S_MAC_DRAIN2: begin
                    pipe_valid_d1 <= 1'b0;
                    state         <= S_MAC_DRAIN3;
                end

                S_MAC_DRAIN3: begin
                    pipe_valid_d1 <= 1'b0;
                    state         <= S_MAC_DRAIN4;
                end

                S_MAC_DRAIN4: begin
                    pipe_valid_d1 <= 1'b0;
                    state         <= S_WB_CAP;
                end

                S_WB_CAP: begin
                    wb_buf       <= mac_out_vec;
                    wb_lane      <= 5'd0;
                    dst_base_reg <= dst_pixel_base + {6'd0, oc_tile, 5'd0};
                    if (pool_en && !pool_first_corner) begin
                        dst_rd_addr <= dst_pixel_base + {6'd0, oc_tile, 5'd0};
                        state       <= S_WB_POOL_R;
                    end else begin
                        state <= S_WB_WRITE;
                    end
                end

                // Prime pipelined pooling read: BRAM latches lane 0, prefetch lane 1
                S_WB_POOL_R: begin
                    dst_rd_addr <= dst_base_reg + 13'd1;
                    state       <= S_WB_WRITE;
                end

                // 1-lane-per-cycle writeback (pipelined read-modify-write for 2x2 MaxPool)
                S_WB_WRITE: begin
                    dst_wr_en   <= 1'b1;
                    dst_wr_addr <= dst_lane_addr;
                    if (pool_en && !pool_first_corner)
                        dst_wr_data <= (wb_cur_val > dst_rd_data) ? wb_cur_val : dst_rd_data;
                    else
                        dst_wr_data <= wb_cur_val;

                    if (wb_lane == 5'd31) begin
                        state <= S_NEXT_STEP;
                    end else begin
                        wb_lane <= wb_lane + 5'd1;
                        if (pool_en && !pool_first_corner && (wb_lane < 5'd30))
                            dst_rd_addr <= dst_lane_addr + 13'd2;
                    end
                end

                // Loop order: oy (rows) -> oc_tile (32-ch output tiles) -> ox (cols)
                // Minimizes bias ROM reloads to once per layer (1-tile) or once per row/tile (2-tile).
                S_NEXT_STEP: begin
                    if (ox + 6'd1 < out_w) begin
                        ox            <= ox + 6'd1;
                        clear_acc     <= 1'b1;
                        pipe_valid_d1 <= 1'b0;
                        ky            <= 2'd0;
                        kx            <= 2'd0;
                        ic            <= 7'd0;
                        w_cur_addr    <= w_base + oc_tile_w_off;
                        state         <= S_MAC_RUN;
                    end else if (oc_tile + 2'd1 < num_tiles) begin
                        oc_tile   <= oc_tile + 2'd1;
                        ox        <= 6'd0;
                        bias_idx  <= 6'd0;
                        b_rd_addr <= b_base + {2'd0, (oc_tile[0] ^ 1'b1), 5'd0};
                        state     <= S_BIAS_REQ;
                    end else if (oy + 6'd1 < out_h) begin
                        oy    <= oy + 6'd1;
                        chk_k <= 2'd0;
                        state <= S_LB_CHECK;
                    end else begin
                        state <= S_DONE;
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
