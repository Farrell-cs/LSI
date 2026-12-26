`timescale 1ns / 1ps

// Streams v4 telemetry packet over UART TX or 20 MHz SPI0 MISO:
//   [0..1]   : 0xAA, 0x55
//   [2]      : pred_class (uint8)
//   [3]      : flags {4'd0, compact_mode, low_conf, tta_used, exit_flag}
//   [4..7]   : cycle_count (uint32 LE)
//   [8..11]  : skipped_cycles (uint32 LE)
//   [12..19] : logit0..logit3 (4x int16 LE)
//   [20..23] : bbox[x0, y0, x1, y1] (4x uint8, 0..7 grid coords)
//   Compact (compact_mode=1, 89 B total): [24..87] 64B on-chip CAM, [88] sum8
//   Full    (compact_mode=0, 4,121 B)   : [24..4119] 4,096B 8x8x64 HWC FM, [4120] sum8
module result_streamer #(
    parameter integer CLKS_PER_BIT         = 1215,
    parameter integer SPI_WAIT_TIMEOUT_CYC = 10_000_000
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire        use_spi_tx,
    input  wire        compact_mode,
    input  wire [1:0]  pred_class,
    input  wire        exit_flag,
    input  wire        tta_used,
    input  wire        low_conf,
    input  wire [31:0] cycle_count,
    input  wire [31:0] skipped_cycles,
    input  wire [15:0] logit0,
    input  wire [15:0] logit1,
    input  wire [15:0] logit2,
    input  wire [15:0] logit3,
    input  wire [7:0]  bbox_x0,
    input  wire [7:0]  bbox_y0,
    input  wire [7:0]  bbox_x1,
    input  wire [7:0]  bbox_y1,

    output reg  [10:0] fm_rd_addr,
    input  wire [63:0] fm_rd_data,
    output wire [5:0]  cam_rd_addr,
    input  wire [7:0]  cam_rd_data,

    output wire        uart_tx,
    output reg  [7:0]  spi_tx_data,
    input  wire        spi_tx_next,
    input  wire        spi_cs_active,
    input  wire        spi_cs_rise,

    output reg         pkt_valid,
    output reg  [7:0]  pkt_byte,
    output reg         pkt_last,
    output reg         done
);

    localparam [2:0]
        S_IDLE     = 3'd0,
        S_PREP     = 3'd1,
        S_WAIT     = 3'd2,
        S_SEND     = 3'd3,
        S_TXW      = 3'd4,
        S_SPI_INIT = 3'd5,
        S_SPI_RUN  = 3'd6,
        S_DONE     = 3'd7;

    reg [2:0]  state;
    reg [12:0] byte_idx;
    reg [12:0] next_idx_r;
    reg [7:0]  checksum;
    reg [7:0]  checksum_add_val;
    reg        checksum_add_en;
    reg        cfg_compact;
    reg        tx_start;
    reg [7:0]  tx_data;
    wire       tx_busy;
    reg        spi_seen_cs;
    reg [31:0] spi_wait_cnt;

    wire [12:0] last_idx    = cfg_compact ? 13'd88 : 13'd4120;
    wire [12:0] pay_end_idx = cfg_compact ? 13'd87 : 13'd4119;
    wire [7:0]  flags_byte  = {4'd0, cfg_compact, low_conf, tta_used, exit_flag};

    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_uart_tx (
        .clk       (clk),
        .rst_n     (rst_n),
        .tx_start  (tx_start),
        .tx_data   (tx_data),
        .tx_serial (uart_tx),
        .tx_busy   (tx_busy)
    );

    function [7:0] sel_pkt_byte;
        input [12:0] idx;
        input [12:0] l_idx;
        input        c_mode;
        input [1:0]  p_cls;
        input [7:0]  p_flg;
        input [31:0] p_cyc;
        input [31:0] p_skip;
        input [15:0] p_l0, p_l1, p_l2, p_l3;
        input [7:0]  p_bx0, p_by0, p_bx1, p_by1;
        input [63:0] p_fm;
        input [7:0]  p_cam;
        input [7:0]  p_chk;
        begin
            if (idx == l_idx) begin
                sel_pkt_byte = p_chk;
            end else begin
                case (idx)
                    13'd0:   sel_pkt_byte = 8'hAA;
                    13'd1:   sel_pkt_byte = 8'h55;
                    13'd2:   sel_pkt_byte = {6'd0, p_cls};
                    13'd3:   sel_pkt_byte = p_flg;
                    13'd4:   sel_pkt_byte = p_cyc[7:0];
                    13'd5:   sel_pkt_byte = p_cyc[15:8];
                    13'd6:   sel_pkt_byte = p_cyc[23:16];
                    13'd7:   sel_pkt_byte = p_cyc[31:24];
                    13'd8:   sel_pkt_byte = p_skip[7:0];
                    13'd9:   sel_pkt_byte = p_skip[15:8];
                    13'd10:  sel_pkt_byte = p_skip[23:16];
                    13'd11:  sel_pkt_byte = p_skip[31:24];
                    13'd12:  sel_pkt_byte = p_l0[7:0];
                    13'd13:  sel_pkt_byte = p_l0[15:8];
                    13'd14:  sel_pkt_byte = p_l1[7:0];
                    13'd15:  sel_pkt_byte = p_l1[15:8];
                    13'd16:  sel_pkt_byte = p_l2[7:0];
                    13'd17:  sel_pkt_byte = p_l2[15:8];
                    13'd18:  sel_pkt_byte = p_l3[7:0];
                    13'd19:  sel_pkt_byte = p_l3[15:8];
                    13'd20:  sel_pkt_byte = p_bx0;
                    13'd21:  sel_pkt_byte = p_by0;
                    13'd22:  sel_pkt_byte = p_bx1;
                    13'd23:  sel_pkt_byte = p_by1;
                    default: sel_pkt_byte = c_mode ? p_cam : p_fm[idx[2:0]*8 +: 8];
                endcase
            end
        end
    endfunction

    wire [11:0] fm_cur_off = byte_idx[11:0] - 12'd24;
    wire [11:0] fm_p2_off  = byte_idx[11:0] - 12'd22; // prefetch for byte_idx + 2

    function [10:0] unflip_fm_addr;
        input [8:0] waddr;
        input       flip;
        begin
            unflip_fm_addr = flip ? {2'd0, waddr[8:6], ~waddr[5:3], waddr[2:0]} : {2'd0, waddr};
        end
    endfunction

    // Single shared packet byte mux (active index in UART mode, registered next_idx_r in SPI mode)
    wire [12:0] active_idx = (state == S_SPI_RUN) ? next_idx_r : byte_idx;
    assign cam_rd_addr = active_idx[5:0] - 6'd24;

    wire [7:0] sel_byte = sel_pkt_byte(active_idx, last_idx, cfg_compact, pred_class, flags_byte,
                                       cycle_count, skipped_cycles, logit0, logit1, logit2, logit3,
                                       bbox_x0, bbox_y0, bbox_x1, bbox_y1, fm_rd_data, cam_rd_data, checksum);

    always @(posedge clk) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            byte_idx         <= 13'd0;
            next_idx_r       <= 13'd1;
            checksum         <= 8'd0;
            checksum_add_val <= 8'd0;
            checksum_add_en  <= 1'b0;
            cfg_compact      <= 1'b0;
            fm_rd_addr       <= 11'd0;
            tx_start         <= 1'b0;
            tx_data          <= 8'd0;
            spi_tx_data      <= 8'h00;
            spi_seen_cs      <= 1'b0;
            spi_wait_cnt     <= 32'd0;
            pkt_valid        <= 1'b0;
            pkt_byte         <= 8'd0;
            pkt_last         <= 1'b0;
            done             <= 1'b0;
        end else begin
            tx_start        <= 1'b0;
            pkt_valid       <= 1'b0;
            pkt_last        <= 1'b0;
            done            <= 1'b0;
            checksum_add_en <= 1'b0;

            if (checksum_add_en)
                checksum <= checksum + checksum_add_val;

            case (state)
                S_IDLE: begin
                    spi_tx_data <= 8'h00;
                    if (start) begin
                        byte_idx         <= 13'd0;
                        next_idx_r       <= 13'd1;
                        checksum         <= 8'd0;
                        checksum_add_val <= 8'd0;
                        checksum_add_en  <= 1'b0;
                        cfg_compact      <= compact_mode;
                        fm_rd_addr       <= 11'd0;
                        state            <= use_spi_tx ? S_SPI_INIT : S_PREP;
                    end
                end

                // UART path
                S_PREP: begin
                    if (!cfg_compact && byte_idx >= 13'd24 && byte_idx <= 13'd4119) begin
                        fm_rd_addr <= unflip_fm_addr(fm_cur_off[11:3], tta_used);
                        state      <= S_WAIT;
                    end else begin
                        state <= S_SEND;
                    end
                end

                S_WAIT: begin
                    state <= S_SEND;
                end

                S_SEND: begin
                    if (!tx_busy) begin
                        tx_data   <= sel_byte;
                        tx_start  <= 1'b1;
                        pkt_valid <= 1'b1;
                        pkt_byte  <= sel_byte;
                        pkt_last  <= (byte_idx == last_idx);
                        if (byte_idx >= 13'd2 && byte_idx <= pay_end_idx) begin
                            checksum_add_val <= sel_byte;
                            checksum_add_en  <= 1'b1;
                        end
                        state <= S_TXW;
                    end
                end

                S_TXW: begin
                    if (!tx_busy && !tx_start) begin
                        if (byte_idx == last_idx) begin
                            state <= S_DONE;
                        end else begin
                            byte_idx   <= next_idx_r;
                            next_idx_r <= next_idx_r + 13'd1;
                            state      <= S_PREP;
                        end
                    end
                end

                // Zero-stall 1-cycle SPI0 path
                S_SPI_INIT: begin
                    spi_tx_data  <= 8'hAA;
                    spi_seen_cs  <= 1'b0;
                    spi_wait_cnt <= 32'd0;
                    pkt_valid    <= 1'b1;
                    pkt_byte     <= 8'hAA;
                    fm_rd_addr   <= unflip_fm_addr(9'd0, tta_used);
                    state        <= S_SPI_RUN;
                end

                S_SPI_RUN: begin
                    if (spi_cs_active)
                        spi_seen_cs <= 1'b1;
                    else if (!spi_seen_cs)
                        spi_wait_cnt <= spi_wait_cnt + 32'd1;

                    if (spi_seen_cs && spi_cs_rise) begin
                        spi_tx_data <= 8'h00;
                        state       <= S_DONE;
                    end else if ((SPI_WAIT_TIMEOUT_CYC > 0) && !spi_seen_cs &&
                                 (spi_wait_cnt == SPI_WAIT_TIMEOUT_CYC - 1)) begin
                        spi_tx_data <= 8'h00;
                        state       <= S_DONE;
                    end else if (spi_tx_next) begin
                        if (byte_idx == last_idx) begin
                            spi_tx_data <= 8'h00;
                            state       <= S_DONE;
                        end else begin
                            byte_idx    <= next_idx_r;
                            next_idx_r  <= next_idx_r + 13'd1;
                            spi_tx_data <= sel_byte;
                            pkt_valid   <= 1'b1;
                            pkt_byte    <= sel_byte;
                            pkt_last    <= (next_idx_r == last_idx);
                            if (next_idx_r >= 13'd2 && next_idx_r <= pay_end_idx) begin
                                checksum_add_val <= sel_byte;
                                checksum_add_en  <= 1'b1;
                            end
                            if (!cfg_compact && byte_idx >= 13'd22 && byte_idx <= 13'd4117)
                                fm_rd_addr <= unflip_fm_addr(fm_p2_off[11:3], tta_used);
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
