`timescale 1ns / 1ps

// Streams 2,065-byte telemetry packet over UART TX or 20 MHz SPI0 MISO:
//   [0..1]     : 0xAA, 0x55
//   [2]        : pred_class (uint8)
//   [3]        : exit_flag  (uint8: 1 = Fast Exit, 0 = Deep Path)
//   [4..7]     : cycle_count (uint32 LE)
//   [8..15]    : logit0..logit3 (4x int16 LE)
//   [16..2063] : 2,048-byte final 8x8x32 HWC INT8 feature map (64-bit BRAM)
//   [2064]     : sum8 checksum over bytes [2..2063]
// In SPI mode, prefetches next byte in 1 sys_clk cycle (supports >30 MHz SCLK).
module result_streamer #(
    parameter integer CLKS_PER_BIT = 1085
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire        use_spi_tx,
    input  wire [1:0]  pred_class,
    input  wire        exit_flag,
    input  wire [31:0] cycle_count,
    input  wire [15:0] logit0,
    input  wire [15:0] logit1,
    input  wire [15:0] logit2,
    input  wire [15:0] logit3,

    output reg  [9:0]  fm_rd_addr,
    input  wire [63:0] fm_rd_data,

    output wire        uart_tx,
    output reg  [7:0]  spi_tx_data,
    input  wire        spi_tx_next,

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
    reg [11:0] byte_idx;
    reg [7:0]  checksum;
    reg        tx_start;
    reg [7:0]  tx_data;
    wire       tx_busy;

    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_uart_tx (
        .clk       (clk),
        .rst_n     (rst_n),
        .tx_start  (tx_start),
        .tx_data   (tx_data),
        .tx_serial (uart_tx),
        .tx_busy   (tx_busy)
    );

    function [7:0] sel_pkt_byte;
        input [11:0] idx;
        input [1:0]  p_cls;
        input        p_ex;
        input [31:0] p_cyc;
        input [15:0] p_l0, p_l1, p_l2, p_l3;
        input [63:0] p_fm;
        input [7:0]  p_chk;
        reg [10:0]   fbi;
        begin
            fbi = idx[10:0] - 11'd16;
            case (idx)
                12'd0:    sel_pkt_byte = 8'hAA;
                12'd1:    sel_pkt_byte = 8'h55;
                12'd2:    sel_pkt_byte = {6'd0, p_cls};
                12'd3:    sel_pkt_byte = {7'd0, p_ex};
                12'd4:    sel_pkt_byte = p_cyc[7:0];
                12'd5:    sel_pkt_byte = p_cyc[15:8];
                12'd6:    sel_pkt_byte = p_cyc[23:16];
                12'd7:    sel_pkt_byte = p_cyc[31:24];
                12'd8:    sel_pkt_byte = p_l0[7:0];
                12'd9:    sel_pkt_byte = p_l0[15:8];
                12'd10:   sel_pkt_byte = p_l1[7:0];
                12'd11:   sel_pkt_byte = p_l1[15:8];
                12'd12:   sel_pkt_byte = p_l2[7:0];
                12'd13:   sel_pkt_byte = p_l2[15:8];
                12'd14:   sel_pkt_byte = p_l3[7:0];
                12'd15:   sel_pkt_byte = p_l3[15:8];
                12'd2064: sel_pkt_byte = p_chk;
                default:  sel_pkt_byte = p_fm[fbi[2:0]*8 +: 8];
            endcase
        end
    endfunction

    wire [7:0]  cur_byte  = sel_pkt_byte(byte_idx, pred_class, exit_flag, cycle_count,
                                         logit0, logit1, logit2, logit3, fm_rd_data, checksum);
    wire [11:0] next_idx  = byte_idx + 12'd1;
    wire [7:0]  next_byte = sel_pkt_byte(next_idx, pred_class, exit_flag, cycle_count,
                                         logit0, logit1, logit2, logit3, fm_rd_data, checksum);
    wire [10:0] fm_cur_off = byte_idx[10:0] - 11'd16;
    wire [10:0] fm_p2_off  = byte_idx[10:0] - 11'd14; // prefetch address for byte_idx + 2

    always @(posedge clk) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            byte_idx    <= 12'd0;
            checksum    <= 8'd0;
            fm_rd_addr  <= 10'd0;
            tx_start    <= 1'b0;
            tx_data     <= 8'd0;
            spi_tx_data <= 8'h00;
            pkt_valid   <= 1'b0;
            pkt_byte    <= 8'd0;
            pkt_last    <= 1'b0;
            done        <= 1'b0;
        end else begin
            tx_start  <= 1'b0;
            pkt_valid <= 1'b0;
            pkt_last  <= 1'b0;
            done      <= 1'b0;

            case (state)
                S_IDLE: begin
                    spi_tx_data <= 8'h00;
                    if (start) begin
                        byte_idx   <= 12'd0;
                        checksum   <= 8'd0;
                        fm_rd_addr <= 10'd0;
                        state      <= use_spi_tx ? S_SPI_INIT : S_PREP;
                    end
                end

                // UART path
                S_PREP: begin
                    if (byte_idx >= 12'd16 && byte_idx <= 12'd2063) begin
                        fm_rd_addr <= {2'd0, fm_cur_off[10:3]};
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
                        tx_data   <= cur_byte;
                        tx_start  <= 1'b1;
                        pkt_valid <= 1'b1;
                        pkt_byte  <= cur_byte;
                        pkt_last  <= (byte_idx == 12'd2064);
                        if (byte_idx >= 12'd2 && byte_idx <= 12'd2063)
                            checksum <= checksum + cur_byte;
                        state <= S_TXW;
                    end
                end

                S_TXW: begin
                    if (!tx_busy && !tx_start) begin
                        if (byte_idx == 12'd2064) begin
                            state <= S_DONE;
                        end else begin
                            byte_idx <= byte_idx + 12'd1;
                            state    <= S_PREP;
                        end
                    end
                end

                // Zero-stall 1-cycle SPI0 path: preload byte 0 (0xAA), then advance on every spi_tx_next
                S_SPI_INIT: begin
                    spi_tx_data <= 8'hAA;
                    pkt_valid   <= 1'b1;
                    pkt_byte    <= 8'hAA;
                    fm_rd_addr  <= 10'd0;
                    state       <= S_SPI_RUN;
                end

                S_SPI_RUN: begin
                    if (spi_tx_next) begin
                        if (byte_idx == 12'd2064) begin
                            spi_tx_data <= 8'h00;
                            state       <= S_DONE;
                        end else begin
                            byte_idx    <= next_idx;
                            spi_tx_data <= next_byte;
                            pkt_valid   <= 1'b1;
                            pkt_byte    <= next_byte;
                            pkt_last    <= (next_idx == 12'd2064);
                            if (next_idx >= 12'd2 && next_idx <= 12'd2063)
                                checksum <= checksum + next_byte;
                            // Prefetch next 64-bit FM word ahead of byte_idx + 2
                            if (byte_idx >= 12'd14 && byte_idx <= 12'd2061)
                                fm_rd_addr <= {2'd0, fm_p2_off[10:3]};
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
