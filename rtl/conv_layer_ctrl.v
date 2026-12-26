`timescale 1ns / 1ps

// Unified 2-pixel SIMD convolution controller supporting:
//   OP_CONV3X3 (4'd1): standard 3x3 conv (pad=1, stride=1, optional fused 2x2 MaxPool)
//   OP_DW3X3   (4'd2): depthwise 3x3 conv (groups=C, pad=1, stride=1, optional 2x2 MaxPool)
//   OP_PW1X1   (4'd3): pointwise 1x1 conv (pad=0, stride=1, optional 2x2 MaxPool)
// Features 4-bank 64-bit Even/Odd line buffer with background row prefetch,
// overlapped shadow 8-lane writeback, vertical border clamping, and broadcast zero-skipping.
module conv_layer_ctrl (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire         zero_skip_en,
    input  wire         hflip,

    input  wire [3:0]   opcode,
    input  wire         src_is_img,
    input  wire         pool_en,
    input  wire         relu_en,
    input  wire [5:0]   in_w,
    input  wire [5:0]   in_h,
    input  wire [7:0]   in_ch,
    input  wire [7:0]   out_ch,
    input  wire [4:0]   shift,
    input  wire [11:0]  w_base,
    input  wire [9:0]   b_base,

    // Source read ports: 8-bit img_bram or 64-bit fm_a/fm_b
    output reg  [11:0]  img_rd_addr,
    input  wire [7:0]   img_rd_data,
    output reg  [10:0]  src_fm_rd_addr,
    input  wire [63:0]  src_fm_rd_data,

    // Destination 64-bit FM BRAM read/write ports
    output wire         dst_wr_en,
    output wire [10:0]  dst_wr_addr,
    output wire [63:0]  dst_wr_data,
    output wire [10:0]  dst_rd_addr,
    input  wire [63:0]  dst_rd_data,

    // Weight and bias ROM ports
    (* max_fanout = 8 *) output reg  [11:0]  w_rd_addr,
    input  wire [255:0] w_rd_data,
    output reg  [10:0]  b_rd_addr,
    input  wire [31:0]  b_rd_data,

    output reg  [31:0]  skipped_cycles,
    output reg          done
);

    localparam [3:0]
        OP_CONV3X3 = 4'd1,
        OP_DW3X3   = 4'd2,
        OP_PW1X1   = 4'd3;

    localparam [3:0]
        S_IDLE        = 4'd0,
        S_LB_CHECK    = 4'd1,
        S_LB_WAIT_PF  = 4'd2,
        S_LB_MAP      = 4'd3,
        S_BIAS_REQ    = 4'd4,
        S_BIAS_CAP    = 4'd5,
        S_MAC_RUN     = 4'd6,
        S_MAC_DRAIN1  = 4'd7,
        S_MAC_DRAIN2  = 4'd8,
        S_MAC_DRAIN3  = 4'd9,
        S_MAC_DRAIN4  = 4'd10,
        S_MAC_DRAIN5  = 4'd11,
        S_MAC_DRAIN6  = 4'd12,
        S_SNAP_LAUNCH = 4'd13,
        S_WAIT_END    = 4'd14,
        S_DONE        = 4'd15;

    reg [3:0] state;

    wire is_conv = (opcode == OP_CONV3X3);
    wire is_dw   = (opcode == OP_DW3X3);
    wire is_pw   = (opcode == OP_PW1X1);

    // 8'd0 in ISA encodes 256 channels
    wire [8:0] in_ch_eff    = (in_ch  == 8'd0) ? 9'd256 : {1'b0, in_ch};
    wire [8:0] out_ch_eff   = (out_ch == 8'd0) ? 9'd256 : {1'b0, out_ch};
    wire [3:0] num_tiles    = out_ch_eff[8:5]; // 32->1, 64->2, 192->6, 256->8
    wire [5:0] ch_words     = src_is_img ? 6'd1 : in_ch_eff[8:3];
    wire [5:0] out_ch_words = out_ch_eff[8:3];
    wire [4:0] ox_pairs     = in_w[5:1];   // 32->16, 16->8, 8->4

    // Row length in 64-bit words (for FM BRAMs)
    wire [8:0] fm_row_words = (in_w == 6'd16) ? {ch_words[4:0], 4'd0} : {ch_words, 3'd0};

    (* max_fanout = 16 *) reg [5:0] oy;
    reg [4:0] ox_pair;
    reg [2:0] oc_tile;
    reg [1:0] dw_grp;
    reg       bias_loaded;
    reg [2:0] bias_loaded_tile;

    // 4-bank line buffer tracking
    reg signed [6:0] bank_row [0:3];
    reg [1:0]        next_wr_bank;
    reg [1:0]        chk_k;
    reg [1:0]        ky_bank [0:2];
    reg              ky_oob  [0:2];

    // Background row loader / prefetch FSM
    reg              pf_active;
    reg [1:0]        pf_bank;
    reg signed [6:0] pf_target_y;
    reg [8:0]        pf_cnt;
    reg [11:0]       pf_img_base;
    reg [10:0]       pf_fm_base;
    reg [5:0]        pf_x;
    reg [5:0]        pf_g;
    reg [1:0]        pf_rgb_c;
    reg [15:0]       pf_rgb_buf;
    reg [6:0]        pf_even_ptr;
    reg [6:0]        pf_odd_ptr;

    reg              lb_wr_even_en;
    reg              lb_wr_odd_en;
    reg [8:0]        lb_wr_addr;
    reg [63:0]       lb_wr_data;

    reg [8:0]        lb_rd_even_addr;
    reg [8:0]        lb_rd_odd_addr;
    wire [63:0]      lb_rd_even_data;
    wire [63:0]      lb_rd_odd_data;

    wire [8:0]       nz_even_addr;
    wire [8:0]       nz_odd_addr;
    wire [7:0]       nz_even_mask;
    wire [7:0]       nz_odd_mask;

    line_buffer_4bank u_lb (
        .clk          (clk),
        .wr_even_en   (lb_wr_even_en),
        .wr_odd_en    (lb_wr_odd_en),
        .wr_addr      (lb_wr_addr),
        .wr_data      (lb_wr_data),
        .rd_even_addr (lb_rd_even_addr),
        .rd_odd_addr  (lb_rd_odd_addr),
        .rd_even_data (lb_rd_even_data),
        .rd_odd_data  (lb_rd_odd_data),
        .nz_even_addr (nz_even_addr),
        .nz_odd_addr  (nz_odd_addr),
        .nz_even_mask (nz_even_mask),
        .nz_odd_mask  (nz_odd_mask)
    );

    // MAC & Shadow Writeback interconnect
    (* max_fanout = 64 *) reg clear_acc;
    (* max_fanout = 64 *) reg en_mac;
    reg          snap_en;
    reg          wb_start;
    reg [1023:0] bias_vec;
    reg [5:0]    bias_idx;
    wire [1023:0] sh_acc0, sh_acc1;
    wire          wb_busy;

    reg          pipe_valid_d1;
    reg          pipe_swap_d1,   pipe_swap_d2;
    reg          pipe_oob0_d1,   pipe_oob0_d2;
    reg          pipe_oob1_d1,   pipe_oob1_d2;
    reg [2:0]    pipe_bsel_d1,   pipe_bsel_d2;
    reg [1:0]    pipe_dwgrp_d1,  pipe_dwgrp_d2;

    wire [63:0] raw_vec0 = pipe_swap_d2 ? lb_rd_odd_data  : lb_rd_even_data;
    wire [63:0] raw_vec1 = pipe_swap_d2 ? lb_rd_even_data : lb_rd_odd_data;
    wire [63:0] act0_vec = pipe_oob0_d2 ? 64'd0 : raw_vec0;
    wire [63:0] act1_vec = pipe_oob1_d2 ? 64'd0 : raw_vec1;

    wire signed [7:0] act0_scalar = act0_vec[pipe_bsel_d2*8 +: 8];
    wire signed [7:0] act1_scalar = act1_vec[pipe_bsel_d2*8 +: 8];

    reg [63:0] dw_weight_vec;
    always @(*) begin
        case (pipe_dwgrp_d2)
            2'd0:    dw_weight_vec = w_rd_data[63:0];
            2'd1:    dw_weight_vec = w_rd_data[127:64];
            2'd2:    dw_weight_vec = w_rd_data[191:128];
            default: dw_weight_vec = w_rd_data[255:192];
        endcase
    end

    (* max_fanout = 16 *) reg is_dw_mac_r;

    mac_array_2px u_mac (
        .clk           (clk),
        .rst_n         (rst_n),
        .clear_acc     (clear_acc),
        .en_mac        (en_mac),
        .dw_mode       (is_dw_mac_r),
        .dw_grp        (dw_grp),
        .snap_en       (snap_en),
        .act0_scalar   (act0_scalar),
        .act1_scalar   (act1_scalar),
        .act0_vec      (act0_vec),
        .act1_vec      (act1_vec),
        .weight_vec    (w_rd_data),
        .dw_weight_vec (dw_weight_vec),
        .bias_vec      (bias_vec),
        .sh_acc0       (sh_acc0),
        .sh_acc1       (sh_acc1)
    );

    reg [10:0] wb_dst_px0;
    reg [10:0] wb_dst_px1;
    reg        wb_pool_odd;

    wb_postproc_8 u_wb (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (wb_start),
        .dw_mode       (is_dw),
        .pool_en       (pool_en),
        .pool_vert_odd (wb_pool_odd),
        .relu_en       (relu_en),
        .shift         (shift),
        .dst_base_px0  (wb_dst_px0),
        .dst_base_px1  (wb_dst_px1),
        .sh_acc0       (sh_acc0),
        .sh_acc1       (sh_acc1),
        .dst_wr_en     (dst_wr_en),
        .dst_wr_addr   (dst_wr_addr),
        .dst_wr_data   (dst_wr_data),
        .dst_rd_addr   (dst_rd_addr),
        .dst_rd_data   (dst_rd_data),
        .busy          (wb_busy)
    );

    // Kernel loop & zero-skipping state
    reg [1:0]  ky, kx;
    reg [4:0]  ic_grp;
    reg [11:0] w_tap_base;
    reg        sub_active;
    reg [7:0]  sub_mask_rem;

    reg [1:0] ky_min_r, ky_max_r;
    wire [1:0] kx_min = is_pw ? 2'd1 : 2'd0;
    wire [1:0] kx_max = is_pw ? 2'd1 : 2'd2;

    // Combinational row-to-bank map (valid prior to S_LB_MAP fast path)
    integer m;
    reg [1:0] ky_bank_w [0:2];
    reg       ky_oob_w  [0:2];
    always @(*) begin
        for (m = 0; m < 3; m = m + 1) begin : blk_ky_map
            if (($signed({1'b0, oy}) + m - 1 < 0) ||
                ($signed({1'b0, oy}) + m - 1 >= $signed({1'b0, in_h}))) begin
                ky_oob_w[m]  = 1'b1;
                ky_bank_w[m] = 2'd0;
            end else begin
                ky_oob_w[m] = 1'b0;
                if      (bank_row[0] == ($signed({1'b0, oy}) + m - 1)) ky_bank_w[m] = 2'd0;
                else if (bank_row[1] == ($signed({1'b0, oy}) + m - 1)) ky_bank_w[m] = 2'd1;
                else if (bank_row[2] == ($signed({1'b0, oy}) + m - 1)) ky_bank_w[m] = 2'd2;
                else                                                    ky_bank_w[m] = 2'd3;
            end
        end
    end

    // Even/Odd X column indices for current (ox_pair, kx)
    wire       tap_swap = (kx != 2'd1);
    wire [3:0] x_even_idx = (kx == 2'd2) ? (ox_pair[3:0] + 4'd1) : ox_pair[3:0];
    wire [3:0] x_odd_idx  = (kx == 2'd0) ? (ox_pair[3:0] - 4'd1) : ox_pair[3:0];

    function [6:0] mul_xhalf_cw;
        input [3:0] xh;
        input [5:0] cw;
        begin
            case (cw)
                6'd1:    mul_xhalf_cw = {3'd0, xh};
                6'd4:    mul_xhalf_cw = {1'b0, xh, 2'd0};
                6'd8:    mul_xhalf_cw = {1'b0, xh[2:0], 3'd0};
                6'd12:   mul_xhalf_cw = {1'b0, xh[2:0], 3'd0} + {2'd0, xh[2:0], 2'd0};
                6'd16:   mul_xhalf_cw = {xh[2:0], 4'd0};
                6'd24:   mul_xhalf_cw = {xh[1:0], 4'd0} + {1'b0, xh[1:0], 3'd0};
                default: mul_xhalf_cw = {xh[1:0], 5'd0}; // 32
            endcase
        end
    endfunction

    wire [6:0] cur_x_even_off = mul_xhalf_cw(x_even_idx, ch_words);
    wire [6:0] cur_x_odd_off  = mul_xhalf_cw(x_odd_idx,  ch_words);
    wire [4:0] active_grp     = is_dw ? {oc_tile, dw_grp} : ic_grp;

    wire [8:0] cur_lb_even_addr = {ky_bank[ky], cur_x_even_off + {2'd0, active_grp}};
    wire [8:0] cur_lb_odd_addr  = {ky_bank[ky], cur_x_odd_off  + {2'd0, active_grp}};

    // Lookahead non-zero mask address registers (1-cycle pre-registered for RAMD64E timing < 2.5 ns)
    reg [1:0] la_ky_r;
    reg [1:0] la_kx_r;
    reg [4:0] la_ic_grp_r;
    reg [4:0] ox_pair_next_r;
    reg [8:0] nz_even_addr_r;
    reg [8:0] nz_odd_addr_r;
    reg       px0_oob_r;
    reg       px1_oob_r;
    reg       tap_swap_r;

    wire       last_ic_grp      = ({1'b0, ic_grp} + 6'd1 == ch_words);
    wire       init_last_ic_grp = (ch_words == 6'd1);
    wire [4:0] init_next_ic_grp = init_last_ic_grp ? 5'd0 : 5'd1;
    wire [1:0] init_next_kx     = !init_last_ic_grp ? kx_min : ((kx_min == kx_max) ? kx_min : (kx_min + 2'd1));
    wire [1:0] init_next_ky     = (!init_last_ic_grp || (kx_min != kx_max)) ? ky_min_r : ((ky_min_r == ky_max_r) ? ky_max_r : (ky_min_r + 2'd1));

    wire       la_last_ic_grp   = ({1'b0, la_ic_grp_r} + 6'd1 == ch_words);
    wire [4:0] la_next_ic_grp   = la_last_ic_grp ? 5'd0 : (la_ic_grp_r + 5'd1);
    wire [1:0] la_next_kx       = !la_last_ic_grp ? la_kx_r : ((la_kx_r == kx_max) ? kx_min : (la_kx_r + 2'd1));
    wire [1:0] la_next_ky       = (!la_last_ic_grp || (la_kx_r != kx_max)) ? la_ky_r : ((la_ky_r == ky_max_r) ? ky_max_r : (la_ky_r + 2'd1));

    wire [1:0] next_kx          = !last_ic_grp ? kx : ((kx == kx_max) ? kx_min : (kx + 2'd1));
    wire [1:0] next_ky          = (!last_ic_grp || (kx != kx_max)) ? ky : ((ky == ky_max_r) ? ky_max_r : (ky + 2'd1));
    wire [1:0] dw_next_kx       = (kx == kx_max) ? kx_min : (kx + 2'd1);
    wire [1:0] dw_next_ky       = (kx != kx_max) ? ky : ((ky == ky_max_r) ? ky_max_r : (ky + 2'd1));

    reg [1:0] la_bank;
    reg [3:0] la_ox;
    reg [1:0] la_kx;
    reg [4:0] la_grp;
    always @(*) begin
        case (state)
            S_LB_CHECK: begin
                la_bank = ky_bank_w[ky_min_r];
                la_ox   = 4'd0;
                la_kx   = kx_min;
                la_grp  = 5'd0;
            end
            S_LB_MAP: begin
                la_bank = ky_bank_w[la_ky_r];
                la_ox   = 4'd0;
                la_kx   = la_kx_r;
                la_grp  = la_ic_grp_r;
            end
            S_BIAS_CAP: begin
                if (bias_idx == 6'd31) begin
                    la_bank = ky_bank[ky_min_r];
                    la_ox   = 4'd0;
                    la_kx   = kx_min;
                    la_grp  = 5'd0;
                end else begin
                    la_bank = ky_bank[la_ky_r];
                    la_ox   = 4'd0;
                    la_kx   = la_kx_r;
                    la_grp  = la_ic_grp_r;
                end
            end
            S_MAC_DRAIN6: begin
                la_bank = ky_bank[ky_min_r];
                la_ox   = ox_pair_next_r[3:0];
                la_kx   = kx_min;
                la_grp  = 5'd0;
            end
            S_SNAP_LAUNCH: begin
                la_bank = ky_bank[la_ky_r];
                la_ox   = ox_pair_next_r[3:0];
                la_kx   = la_kx_r;
                la_grp  = la_ic_grp_r;
            end
            default: begin // S_MAC_RUN
                la_bank = ky_bank[la_ky_r];
                la_ox   = ox_pair[3:0];
                la_kx   = la_kx_r;
                la_grp  = la_ic_grp_r;
            end
        endcase
    end

    wire [3:0] la_x_even_idx  = (la_kx == 2'd2) ? (la_ox + 4'd1) : la_ox;
    wire [3:0] la_x_odd_idx   = (la_kx == 2'd0) ? (la_ox - 4'd1) : la_ox;
    wire [6:0] la_x_even_off  = mul_xhalf_cw(la_x_even_idx, ch_words);
    wire [6:0] la_x_odd_off   = mul_xhalf_cw(la_x_odd_idx,  ch_words);
    wire [8:0] la_even_addr_w = {la_bank, la_x_even_off + {2'd0, la_grp}};
    wire [8:0] la_odd_addr_w  = {la_bank, la_x_odd_off  + {2'd0, la_grp}};

    assign nz_even_addr = nz_even_addr_r;
    assign nz_odd_addr  = nz_odd_addr_r;

    reg [7:0]  nz_even_mask_r;
    reg [7:0]  nz_odd_mask_r;
    reg [3:0]  zero_cnt_grp_r;
    reg        skipped_add_en_r;

    wire [7:0] nz_px0 = px0_oob_r ? 8'd0 : (tap_swap_r ? nz_odd_mask_r  : nz_even_mask_r);
    wire [7:0] nz_px1 = px1_oob_r ? 8'd0 : (tap_swap_r ? nz_even_mask_r : nz_odd_mask_r);
    wire [7:0] raw_m8 = nz_px0 | nz_px1;

    wire [7:0] grp_m8 = src_is_img ? (zero_skip_en ? (raw_m8 & 8'h07) : 8'h07)
                                   : (zero_skip_en ? raw_m8 : 8'hFF);
    wire [7:0] eff_mask = sub_active ? sub_mask_rem : grp_m8;

    // 8-bit priority encoder (find lowest set bit)
    reg [2:0] first_bit;
    always @(*) begin
        if      (eff_mask[0]) first_bit = 3'd0;
        else if (eff_mask[1]) first_bit = 3'd1;
        else if (eff_mask[2]) first_bit = 3'd2;
        else if (eff_mask[3]) first_bit = 3'd3;
        else if (eff_mask[4]) first_bit = 3'd4;
        else if (eff_mask[5]) first_bit = 3'd5;
        else if (eff_mask[6]) first_bit = 3'd6;
        else                  first_bit = 3'd7;
    end

    wire       has_any_bit    = (eff_mask != 8'd0);
    wire       has_multi_bits = |(eff_mask & (eff_mask - 8'd1));
    wire [7:0] next_mask      = eff_mask & ~(8'd1 << first_bit);

    wire [3:0] zero_cnt_grp =
        src_is_img ? ({3'd0, ~grp_m8[0]} + {3'd0, ~grp_m8[1]} + {3'd0, ~grp_m8[2]}) :
                     ({3'd0, ~grp_m8[0]} + {3'd0, ~grp_m8[1]} + {3'd0, ~grp_m8[2]} + {3'd0, ~grp_m8[3]} +
                      {3'd0, ~grp_m8[4]} + {3'd0, ~grp_m8[5]} + {3'd0, ~grp_m8[6]} + {3'd0, ~grp_m8[7]});

    // Weight & bias tile offsets (layer-constant strides registered in S_IDLE)
    wire [11:0] conv_tile_stride = {in_ch_eff, 3'd0} + {3'd0, in_ch_eff}; // 9 * in_ch_eff
    wire [11:0] tile_w_stride    = is_conv ? conv_tile_stride :
                                   is_dw   ? 12'd9 :
                                             {3'd0, in_ch_eff};
    wire [11:0] w_ky1_offset     = {2'd0, in_ch_eff, 1'b0} + {3'd0, in_ch_eff}; // 3 * in_ch_eff
    reg  [11:0] tile_w_stride_r;
    reg  [11:0] w_ky1_offset_r;

    wire [11:0] oc_tile_w_off = (oc_tile[0] ? tile_w_stride_r : 12'd0) +
                                (oc_tile[1] ? {tile_w_stride_r[10:0], 1'b0} : 12'd0) +
                                (oc_tile[2] ? {tile_w_stride_r[9:0],  2'd0} : 12'd0);
    reg  [11:0] w_tile_base_r;
    reg  [11:0] w_init_tap_r;
    // b_base in ISA encodes actual_b_base >> 1 to support up to 2,048 biases
    wire [10:0] b_tile_base   = {b_base, 1'b0} + {3'd0, oc_tile, 5'd0};

    // Destination 64-bit word address calculation for current (oy, ox_pair, oc_tile, dw_grp)
    wire [5:0] oy_eff    = pool_en ? {1'b0, oy[5:1]} : oy;
    wire [4:0] ox0_eff   = pool_en ? ox_pair : {ox_pair[3:0], 1'b0};
    wire [4:0] ox1_eff   = {ox_pair[3:0], 1'b1};
    wire [5:0] out_w_eff = pool_en ? {1'b0, in_w[5:1]} : in_w;

    wire [7:0] dst_pidx0 = (out_w_eff == 6'd16) ? {oy_eff[3:0], ox0_eff[3:0]}
                                                : {2'd0, oy_eff[2:0], ox0_eff[2:0]};
    wire [7:0] dst_pidx1 = (out_w_eff == 6'd16) ? {oy_eff[3:0], ox1_eff[3:0]}
                                                : {2'd0, oy_eff[2:0], ox1_eff[2:0]};

    function [10:0] mul_pidx_ocw;
        input [7:0] pidx;
        input [5:0] ocw;
        begin
            case (ocw)
                6'd4:    mul_pidx_ocw = {1'b0, pidx, 2'd0};
                6'd8:    mul_pidx_ocw = {pidx, 3'd0};
                6'd12:   mul_pidx_ocw = {pidx, 3'd0} + {1'b0, pidx, 2'd0};
                6'd16:   mul_pidx_ocw = {pidx[6:0], 4'd0};
                6'd24:   mul_pidx_ocw = {pidx[5:0], 4'd0} + {1'b0, pidx[5:0], 3'd0};
                default: mul_pidx_ocw = {pidx[5:0], 5'd0}; // 32
            endcase
        end
    endfunction

    wire [10:0] dst_ch_off   = is_dw ? {6'd0, oc_tile, dw_grp} : {6'd0, oc_tile, 2'd0};
    wire [10:0] cur_dst_px0  = mul_pidx_ocw(dst_pidx0, out_ch_words) + dst_ch_off;
    wire [10:0] cur_dst_px1  = mul_pidx_ocw(dst_pidx1, out_ch_words) + dst_ch_off;

    // Line-buffer check & prefetch helpers (chk_y_r pre-registered for S_LB_CHECK timing)
    reg  signed [6:0] chk_y_r;
    wire              chk_in_bounds = (chk_y_r >= 7'sd0) && (chk_y_r < $signed({1'b0, in_h}));
    wire              chk_hit       = (bank_row[0] == chk_y_r) || (bank_row[1] == chk_y_r) ||
                                      (bank_row[2] == chk_y_r) || (bank_row[3] == chk_y_r);

    wire signed [6:0] pf_next_y     = is_pw ? ($signed({1'b0, oy}) + 7'sd1)
                                            : ($signed({1'b0, oy}) + 7'sd2);
    wire              pf_next_valid = (pf_next_y < $signed({1'b0, in_h})) &&
                                      (bank_row[0] != pf_next_y) && (bank_row[1] != pf_next_y) &&
                                      (bank_row[2] != pf_next_y) && (bank_row[3] != pf_next_y);

    reg               pf_next_valid_r;
    reg signed [6:0]  pf_next_y_r;
    reg [11:0]        pf_img_base_next_r;
    reg [10:0]        pf_fm_base_next_r;

    function [10:0] calc_fm_row_base;
        input signed [6:0] ry;
        input [8:0] rw;
        begin
            case (rw)
                9'd32:   calc_fm_row_base = {3'd0, ry[2:0], 5'd0};
                9'd64:   calc_fm_row_base = {1'b0, ry[3:0], 6'd0};
                9'd96:   calc_fm_row_base = {2'd0, ry[2:0], 6'd0} + {3'd0, ry[2:0], 5'd0};
                9'd128:  calc_fm_row_base = {1'b0, ry[2:0], 7'd0};
                9'd192:  calc_fm_row_base = {1'b0, ry[2:0], 7'd0} + {2'd0, ry[2:0], 6'd0};
                default: calc_fm_row_base = {ry[2:0], 8'd0}; // 256
            endcase
        end
    endfunction

    function [11:0] calc_img_row_base;
        input signed [6:0] ry;
        begin
            calc_img_row_base = {ry[5:0], 6'd0} + {1'b0, ry[5:0], 5'd0}; // ry * 96
        end
    endfunction

    always @(posedge clk) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            done             <= 1'b0;
            oy               <= 6'd0;
            ox_pair          <= 5'd0;
            oc_tile          <= 3'd0;
            dw_grp           <= 2'd0;
            bias_loaded      <= 1'b0;
            bias_loaded_tile <= 3'd0;
            next_wr_bank       <= 2'd0;
            chk_k              <= 2'd0;
            chk_y_r            <= -7'sd1;
            ky_min_r           <= 2'd1;
            ky_max_r           <= 2'd2;
            w_tile_base_r      <= 12'd0;
            w_init_tap_r       <= 12'd0;

            pf_active        <= 1'b0;
            pf_bank          <= 2'd0;
            pf_target_y      <= -7'sd2;
            pf_cnt           <= 9'd0;
            pf_img_base      <= 12'd0;
            pf_fm_base       <= 11'd0;
            pf_x             <= 6'd0;
            pf_g             <= 6'd0;
            pf_rgb_c         <= 2'd0;
            pf_rgb_buf       <= 16'd0;
            pf_even_ptr        <= 7'd0;
            pf_odd_ptr         <= 7'd0;
            pf_next_valid_r    <= 1'b0;
            pf_next_y_r        <= 7'sd0;
            pf_img_base_next_r <= 12'd0;
            pf_fm_base_next_r  <= 11'd0;

            lb_wr_even_en    <= 1'b0;
            lb_wr_odd_en     <= 1'b0;
            lb_wr_addr       <= 9'd0;
            lb_wr_data       <= 64'd0;
            lb_rd_even_addr  <= 9'd0;
            lb_rd_odd_addr   <= 9'd0;

            img_rd_addr      <= 12'd0;
            src_fm_rd_addr   <= 11'd0;
            w_rd_addr        <= 12'd0;
            b_rd_addr        <= 11'd0;

            clear_acc        <= 1'b0;
            en_mac           <= 1'b0;
            snap_en          <= 1'b0;
            wb_start         <= 1'b0;
            wb_dst_px0       <= 11'd0;
            wb_dst_px1       <= 11'd0;
            wb_pool_odd      <= 1'b0;
            bias_vec         <= 1024'd0;
            bias_idx         <= 6'd0;

            pipe_valid_d1    <= 1'b0;
            pipe_swap_d1     <= 1'b0; pipe_swap_d2  <= 1'b0;
            pipe_oob0_d1     <= 1'b0; pipe_oob0_d2  <= 1'b0;
            pipe_oob1_d1     <= 1'b0; pipe_oob1_d2  <= 1'b0;
            pipe_bsel_d1     <= 3'd0; pipe_bsel_d2  <= 3'd0;
            pipe_dwgrp_d1    <= 2'd0; pipe_dwgrp_d2 <= 2'd0;

            ky               <= 2'd0;
            kx               <= 2'd0;
            ic_grp           <= 5'd0;
            w_tap_base       <= 12'd0;
            tile_w_stride_r  <= 12'd0;
            w_ky1_offset_r   <= 12'd0;
            is_dw_mac_r      <= 1'b0;
            sub_active       <= 1'b0;
            sub_mask_rem     <= 8'd0;
            la_ky_r          <= 2'd0;
            la_kx_r          <= 2'd0;
            la_ic_grp_r      <= 5'd0;
            ox_pair_next_r   <= 5'd1;
            nz_even_addr_r   <= 9'd0;
            nz_odd_addr_r    <= 9'd0;
            px0_oob_r        <= 1'b1;
            px1_oob_r        <= 1'b1;
            tap_swap_r       <= 1'b0;
            nz_even_mask_r   <= 8'd0;
            nz_odd_mask_r    <= 8'd0;
            zero_cnt_grp_r   <= 4'd0;
            skipped_add_en_r <= 1'b0;
            skipped_cycles   <= 32'd0;

            for (m = 0; m < 4; m = m + 1)
                bank_row[m] <= -7'sd2;
            for (m = 0; m < 3; m = m + 1) begin
                ky_bank[m] <= 2'd0;
                ky_oob[m]  <= 1'b1;
            end
        end else begin
            done             <= 1'b0;
            lb_wr_even_en    <= 1'b0;
            lb_wr_odd_en     <= 1'b0;
            clear_acc        <= 1'b0;
            snap_en          <= 1'b0;
            wb_start         <= 1'b0;
            skipped_add_en_r <= 1'b0;

            if (skipped_add_en_r)
                skipped_cycles <= skipped_cycles + {28'd0, zero_cnt_grp_r};

            en_mac        <= pipe_valid_d1;
            pipe_swap_d2  <= pipe_swap_d1;
            pipe_oob0_d2  <= pipe_oob0_d1;
            pipe_oob1_d2  <= pipe_oob1_d1;
            pipe_bsel_d2  <= pipe_bsel_d1;
            pipe_dwgrp_d2 <= pipe_dwgrp_d1;

            // Independent background row loader (runs concurrently with S_MAC_RUN)
            if (pf_active) begin
                if (src_is_img) begin
                    // Stream 96 bytes from 8-bit img_bram, packing 3 bytes/pixel into 64-bit words
                    if (pf_cnt > 9'd0) begin
                        if (pf_rgb_c == 2'd0) begin
                            pf_rgb_buf[7:0] <= img_rd_data;
                            pf_rgb_c        <= 2'd1;
                        end else if (pf_rgb_c == 2'd1) begin
                            pf_rgb_buf[15:8] <= img_rd_data;
                            pf_rgb_c         <= 2'd2;
                        end else begin
                            lb_wr_data <= {40'd0, img_rd_data, pf_rgb_buf};
                            if (hflip ? pf_x[0] : !pf_x[0]) begin
                                lb_wr_even_en <= 1'b1;
                                lb_wr_addr    <= {pf_bank, 3'd0, (hflip ? ~pf_x[4:1] : pf_x[4:1])};
                            end else begin
                                lb_wr_odd_en <= 1'b1;
                                lb_wr_addr   <= {pf_bank, 3'd0, (hflip ? ~pf_x[4:1] : pf_x[4:1])};
                            end
                            pf_x     <= pf_x + 6'd1;
                            pf_rgb_c <= 2'd0;
                        end
                    end

                    if (pf_cnt == 9'd96) begin
                        bank_row[pf_bank] <= pf_target_y;
                        pf_active         <= 1'b0;
                    end else begin
                        if (pf_cnt + 9'd1 < 9'd96)
                            img_rd_addr <= pf_img_base + {3'd0, pf_cnt} + 12'd1;
                        pf_cnt <= pf_cnt + 9'd1;
                    end
                end else begin
                    // Stream 64-bit words from fm_a/fm_b (8 channels/cycle)
                    if (pf_cnt > 9'd0) begin
                        lb_wr_data <= src_fm_rd_data;
                        if (!pf_x[0]) begin
                            lb_wr_even_en <= 1'b1;
                            lb_wr_addr    <= {pf_bank, pf_even_ptr};
                            pf_even_ptr   <= pf_even_ptr + 7'd1;
                        end else begin
                            lb_wr_odd_en <= 1'b1;
                            lb_wr_addr   <= {pf_bank, pf_odd_ptr};
                            pf_odd_ptr   <= pf_odd_ptr + 7'd1;
                        end

                        if (pf_g + 6'd1 == ch_words) begin
                            pf_g <= 6'd0;
                            pf_x <= pf_x + 6'd1;
                        end else begin
                            pf_g <= pf_g + 6'd1;
                        end
                    end

                    if (pf_cnt == fm_row_words) begin
                        bank_row[pf_bank] <= pf_target_y;
                        pf_active         <= 1'b0;
                    end else begin
                        if (pf_cnt + 9'd1 < fm_row_words)
                            src_fm_rd_addr <= pf_fm_base + {2'd0, pf_cnt} + 11'd1;
                        pf_cnt <= pf_cnt + 9'd1;
                    end
                end
            end

            // Main convolution sequencer FSM
            case (state)
                S_IDLE: begin
                    pipe_valid_d1 <= 1'b0;
                    if (start) begin
                        oy               <= 6'd0;
                        ox_pair          <= 5'd0;
                        oc_tile          <= 3'd0;
                        dw_grp           <= 2'd0;
                        bias_loaded      <= 1'b0;
                        bias_loaded_tile <= 3'd0;
                        next_wr_bank     <= 2'd0;
                        chk_k            <= is_pw ? 2'd1 : 2'd0;
                        chk_y_r          <= is_pw ? 7'sd0 : -7'sd1;
                        ky_min_r         <= 2'd1;
                        ky_max_r         <= is_pw ? 2'd1 : ((in_h == 6'd1) ? 2'd1 : 2'd2);
                        pf_active        <= 1'b0;
                        skipped_cycles   <= 32'd0;
                        tile_w_stride_r  <= tile_w_stride;
                        w_ky1_offset_r   <= w_ky1_offset;
                        w_tile_base_r    <= w_base;
                        w_init_tap_r     <= is_conv ? (w_base + w_ky1_offset) :
                                            is_dw   ? (w_base + 12'd3) : w_base;
                        is_dw_mac_r      <= is_dw;
                        for (m = 0; m < 4; m = m + 1)
                            bank_row[m] <= -7'sd2;
                        state <= S_LB_CHECK;
                    end
                end

                S_LB_CHECK: begin
                    if (pf_active) begin
                        state <= S_LB_WAIT_PF;
                    end else if (chk_in_bounds && !chk_hit) begin
                        pf_active      <= 1'b1;
                        pf_bank        <= next_wr_bank;
                        next_wr_bank   <= next_wr_bank + 2'd1;
                        pf_target_y    <= chk_y_r;
                        pf_cnt         <= 9'd0;
                        pf_x           <= 6'd0;
                        pf_g           <= 6'd0;
                        pf_rgb_c       <= 2'd0;
                        pf_even_ptr    <= 7'd0;
                        pf_odd_ptr     <= 7'd0;
                        pf_img_base    <= calc_img_row_base(chk_y_r);
                        img_rd_addr    <= calc_img_row_base(chk_y_r);
                        pf_fm_base     <= calc_fm_row_base(chk_y_r, fm_row_words);
                        src_fm_rd_addr <= calc_fm_row_base(chk_y_r, fm_row_words);
                        state          <= S_LB_WAIT_PF;
                    end else begin
                        if ((is_pw && chk_k == 2'd1) || (!is_pw && chk_k == 2'd2)) begin
                            nz_even_addr_r     <= la_even_addr_w;
                            nz_odd_addr_r      <= la_odd_addr_w;
                            la_ky_r            <= init_next_ky;
                            la_kx_r            <= init_next_kx;
                            la_ic_grp_r        <= init_next_ic_grp;
                            pf_next_valid_r    <= pf_next_valid;
                            pf_next_y_r        <= pf_next_y;
                            pf_img_base_next_r <= calc_img_row_base(pf_next_y);
                            pf_fm_base_next_r  <= calc_fm_row_base(pf_next_y, fm_row_words);
                            w_tile_base_r      <= w_base;
                            w_init_tap_r       <= (is_conv && (ky_min_r == 2'd1)) ? (w_base + w_ky1_offset_r) :
                                                  (is_dw   && (ky_min_r == 2'd1)) ? (w_base + 12'd3) : w_base;
                            state              <= S_LB_MAP;
                        end else begin
                            chk_k   <= chk_k + 2'd1;
                            chk_y_r <= chk_y_r + 7'sd1;
                        end
                    end
                end

                S_LB_WAIT_PF: begin
                    if (!pf_active)
                        state <= S_LB_CHECK;
                end

                S_LB_MAP: begin
                    for (m = 0; m < 3; m = m + 1) begin
                        ky_oob[m]  <= ky_oob_w[m];
                        ky_bank[m] <= ky_bank_w[m];
                    end

                    // Launch background prefetch of next needed row into the 4th bank (pre-registered in S_LB_CHECK)
                    if (!pf_active && pf_next_valid_r) begin
                        pf_active      <= 1'b1;
                        pf_bank        <= next_wr_bank;
                        next_wr_bank   <= next_wr_bank + 2'd1;
                        pf_target_y    <= pf_next_y_r;
                        pf_cnt         <= 9'd0;
                        pf_x           <= 6'd0;
                        pf_g           <= 6'd0;
                        pf_rgb_c       <= 2'd0;
                        pf_even_ptr    <= 7'd0;
                        pf_odd_ptr     <= 7'd0;
                        pf_img_base    <= pf_img_base_next_r;
                        img_rd_addr    <= pf_img_base_next_r;
                        pf_fm_base     <= pf_fm_base_next_r;
                        src_fm_rd_addr <= pf_fm_base_next_r;
                    end

                    ox_pair <= 5'd0;
                    oc_tile <= 3'd0;
                    dw_grp  <= 2'd0;

                    if (bias_loaded && (bias_loaded_tile == 3'd0)) begin
                        clear_acc      <= 1'b1;
                        pipe_valid_d1  <= 1'b0;
                        ky             <= ky_min_r;
                        kx             <= kx_min;
                        ic_grp         <= 5'd0;
                        ox_pair_next_r <= 5'd1;
                        sub_active     <= 1'b0;
                        px0_oob_r      <= ky_oob_w[ky_min_r] || (kx_min == 2'd0);
                        px1_oob_r      <= ky_oob_w[ky_min_r];
                        tap_swap_r     <= (kx_min != 2'd1);
                        nz_even_mask_r <= nz_even_mask;
                        nz_odd_mask_r  <= nz_odd_mask;
                        nz_even_addr_r <= la_even_addr_w;
                        nz_odd_addr_r  <= la_odd_addr_w;
                        la_ky_r        <= la_next_ky;
                        la_kx_r        <= la_next_kx;
                        la_ic_grp_r    <= la_next_ic_grp;
                        w_tap_base     <= w_init_tap_r;
                        state          <= S_MAC_RUN;
                    end else begin
                        bias_idx  <= 6'd0;
                        b_rd_addr <= {b_base, 1'b0};
                        state     <= S_BIAS_REQ;
                    end
                end

                S_BIAS_REQ: begin
                    b_rd_addr     <= b_tile_base + 11'd1;
                    bias_idx      <= 6'd1;
                    w_tile_base_r <= w_base + oc_tile_w_off;
                    state         <= S_BIAS_CAP;
                end

                S_BIAS_CAP: begin
                    bias_vec[(bias_idx - 6'd1)*32 +: 32] <= b_rd_data;
                    if (bias_idx == 6'd1) begin
                        w_init_tap_r <= (is_conv && (ky_min_r == 2'd1)) ? (w_tile_base_r + w_ky1_offset_r) :
                                        (is_dw   && (ky_min_r == 2'd1)) ? (w_tile_base_r + 12'd3) : w_tile_base_r;
                    end
                    if (bias_idx == 6'd32) begin
                        bias_loaded      <= 1'b1;
                        bias_loaded_tile <= oc_tile;
                        clear_acc        <= 1'b1;
                        pipe_valid_d1    <= 1'b0;
                        ky               <= ky_min_r;
                        kx               <= kx_min;
                        ic_grp           <= 5'd0;
                        ox_pair_next_r   <= 5'd1;
                        sub_active       <= 1'b0;
                        px0_oob_r        <= ky_oob[ky_min_r] || (kx_min == 2'd0);
                        px1_oob_r        <= ky_oob[ky_min_r];
                        tap_swap_r       <= (kx_min != 2'd1);
                        nz_even_mask_r   <= nz_even_mask;
                        nz_odd_mask_r    <= nz_odd_mask;
                        nz_even_addr_r   <= la_even_addr_w;
                        nz_odd_addr_r    <= la_odd_addr_w;
                        la_ky_r          <= la_next_ky;
                        la_kx_r          <= la_next_kx;
                        la_ic_grp_r      <= la_next_ic_grp;
                        w_tap_base       <= w_init_tap_r;
                        state            <= S_MAC_RUN;
                    end else begin
                        if (bias_idx == 6'd31) begin
                            nz_even_addr_r <= la_even_addr_w;
                            nz_odd_addr_r  <= la_odd_addr_w;
                            la_ky_r        <= init_next_ky;
                            la_kx_r        <= init_next_kx;
                            la_ic_grp_r    <= init_next_ic_grp;
                        end else begin
                            b_rd_addr <= b_tile_base + {5'd0, bias_idx} + 11'd1;
                        end
                        bias_idx <= bias_idx + 6'd1;
                    end
                end

                S_MAC_RUN: begin
                    if (is_dw) begin
                        // Depthwise 3x3: 8 channels x 2 pixels = 16 MACs/cycle
                        lb_rd_even_addr <= cur_lb_even_addr;
                        lb_rd_odd_addr  <= cur_lb_odd_addr;
                        w_rd_addr       <= w_tap_base;
                        pipe_valid_d1   <= 1'b1;
                        pipe_swap_d1    <= tap_swap_r;
                        pipe_oob0_d1    <= px0_oob_r;
                        pipe_oob1_d1    <= px1_oob_r;
                        pipe_dwgrp_d1   <= dw_grp;
                        w_tap_base      <= w_tap_base + 12'd1;
                        px0_oob_r       <= ky_oob[dw_next_ky] || ((dw_next_kx == 2'd0) && (ox_pair == 5'd0));
                        px1_oob_r       <= ky_oob[dw_next_ky] || ((dw_next_kx == 2'd2) && (ox_pair_next_r == ox_pairs));
                        tap_swap_r      <= (dw_next_kx != 2'd1);

                        if (kx == kx_max) begin
                            kx <= kx_min;
                            if (ky == ky_max_r)
                                state <= S_MAC_DRAIN1;
                            else
                                ky <= ky + 2'd1;
                        end else begin
                            kx <= kx + 2'd1;
                        end
                    end else begin
                        // CONV3X3 / PW1X1: 64 MACs/cycle with 0-bubble lookahead zero-skipping
                        if (!sub_active && zero_skip_en) begin
                            zero_cnt_grp_r   <= zero_cnt_grp;
                            skipped_add_en_r <= 1'b1;
                        end

                        if (has_any_bit) begin
                            lb_rd_even_addr <= cur_lb_even_addr;
                            lb_rd_odd_addr  <= cur_lb_odd_addr;
                            w_rd_addr       <= w_tap_base + {4'd0, ic_grp, first_bit};
                            pipe_valid_d1   <= 1'b1;
                            pipe_swap_d1    <= tap_swap_r;
                            pipe_oob0_d1    <= px0_oob_r;
                            pipe_oob1_d1    <= px1_oob_r;
                            pipe_bsel_d1    <= first_bit;
                        end else begin
                            pipe_valid_d1   <= 1'b0;
                        end

                        if (has_multi_bits) begin
                            sub_active   <= 1'b1;
                            sub_mask_rem <= next_mask;
                        end else begin
                            sub_active     <= 1'b0;
                            px0_oob_r      <= ky_oob[next_ky] || ((next_kx == 2'd0) && (ox_pair == 5'd0));
                            px1_oob_r      <= ky_oob[next_ky] || ((next_kx == 2'd2) && (ox_pair_next_r == ox_pairs));
                            tap_swap_r     <= (next_kx != 2'd1);
                            nz_even_mask_r <= nz_even_mask;
                            nz_odd_mask_r  <= nz_odd_mask;
                            nz_even_addr_r <= la_even_addr_w;
                            nz_odd_addr_r  <= la_odd_addr_w;
                            la_ky_r        <= la_next_ky;
                            la_kx_r        <= la_next_kx;
                            la_ic_grp_r    <= la_next_ic_grp;
                            if (last_ic_grp) begin
                                ic_grp <= 5'd0;
                                if (kx == kx_max) begin
                                    kx <= kx_min;
                                    if (ky == ky_max_r) begin
                                        state <= S_MAC_DRAIN1;
                                    end else begin
                                        ky         <= ky + 2'd1;
                                        w_tap_base <= w_tap_base + {3'd0, in_ch_eff};
                                    end
                                end else begin
                                    kx         <= kx + 2'd1;
                                    w_tap_base <= w_tap_base + {3'd0, in_ch_eff};
                                end
                            end else begin
                                ic_grp <= ic_grp + 5'd1;
                            end
                        end
                    end
                end

                // 6-cycle pipeline drain: LB/ROM -> DSP48E1 A/D/B1 -> AD/B2 -> M -> P -> acc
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
                    state         <= S_MAC_DRAIN5;
                end
                S_MAC_DRAIN5: begin
                    pipe_valid_d1  <= 1'b0;
                    ox_pair_next_r <= ox_pair + 5'd1;
                    state          <= S_MAC_DRAIN6;
                end
                S_MAC_DRAIN6: begin
                    pipe_valid_d1  <= 1'b0;
                    nz_even_addr_r <= la_even_addr_w;
                    nz_odd_addr_r  <= la_odd_addr_w;
                    la_ky_r        <= init_next_ky;
                    la_kx_r        <= init_next_kx;
                    la_ic_grp_r    <= init_next_ic_grp;
                    state          <= S_SNAP_LAUNCH;
                end

                // Snapshot accumulators into shadow WB & immediately launch next pixel-pair
                S_SNAP_LAUNCH: begin
                    if (!wb_busy) begin
                        snap_en     <= 1'b1;
                        wb_start    <= 1'b1;
                        wb_dst_px0  <= cur_dst_px0;
                        wb_dst_px1  <= cur_dst_px1;
                        wb_pool_odd <= oy[0];

                        if (is_dw && (dw_grp != 2'd3)) begin
                            dw_grp        <= dw_grp + 2'd1;
                            clear_acc     <= 1'b1;
                            pipe_valid_d1 <= 1'b0;
                            ky            <= ky_min_r;
                            kx            <= kx_min;
                            px0_oob_r     <= ky_oob[ky_min_r] || ((kx_min == 2'd0) && (ox_pair == 5'd0));
                            px1_oob_r     <= ky_oob[ky_min_r];
                            tap_swap_r    <= (kx_min != 2'd1);
                            w_tap_base    <= w_init_tap_r;
                            state         <= S_MAC_RUN;
                        end else if (ox_pair + 5'd1 < ox_pairs) begin
                            ox_pair        <= ox_pair_next_r;
                            ox_pair_next_r <= ox_pair_next_r + 5'd1;
                            dw_grp         <= 2'd0;
                            clear_acc      <= 1'b1;
                            pipe_valid_d1  <= 1'b0;
                            ky             <= ky_min_r;
                            kx             <= kx_min;
                            ic_grp         <= 5'd0;
                            sub_active     <= 1'b0;
                            px0_oob_r      <= ky_oob[ky_min_r];
                            px1_oob_r      <= ky_oob[ky_min_r];
                            tap_swap_r     <= (kx_min != 2'd1);
                            nz_even_mask_r <= nz_even_mask;
                            nz_odd_mask_r  <= nz_odd_mask;
                            nz_even_addr_r <= la_even_addr_w;
                            nz_odd_addr_r  <= la_odd_addr_w;
                            la_ky_r        <= la_next_ky;
                            la_kx_r        <= la_next_kx;
                            la_ic_grp_r    <= la_next_ic_grp;
                            w_tap_base     <= w_init_tap_r;
                            state          <= S_MAC_RUN;
                        end else if ({1'b0, oc_tile} + 4'd1 < num_tiles) begin
                            oc_tile   <= oc_tile + 3'd1;
                            ox_pair   <= 5'd0;
                            dw_grp    <= 2'd0;
                            bias_idx  <= 6'd0;
                            b_rd_addr <= {b_base, 1'b0} + {3'd0, (oc_tile + 3'd1), 5'd0};
                            state     <= S_BIAS_REQ;
                        end else if (oy + 6'd1 < in_h) begin
                            oy       <= oy + 6'd1;
                            ky_min_r <= is_pw ? 2'd1 : 2'd0;
                            ky_max_r <= is_pw ? 2'd1 : ((oy + 6'd2 == in_h) ? 2'd1 : 2'd2);
                            chk_k    <= is_pw ? 2'd1 : 2'd0;
                            chk_y_r  <= is_pw ? ($signed({1'b0, oy}) + 7'sd1) : $signed({1'b0, oy});
                            state    <= S_LB_CHECK;
                        end else begin
                            state <= S_WAIT_END;
                        end
                    end
                end

                S_WAIT_END: begin
                    if (!wb_busy && !wb_start && !pf_active)
                        state <= S_DONE;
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
