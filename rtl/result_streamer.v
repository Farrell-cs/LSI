`timescale 1ns / 1ps

// Streams 2,065-byte UART telemetry packet:
//   [0..1]     : 0xAA, 0x55 sync header
//   [2]        : pred_class (uint8)
//   [3]        : exit_flag  (uint8: 1 = Fast Exit, 0 = Deep Path)
//   [4..7]     : cycle_count (uint32 LE)
//   [8..15]    : logit0..logit3 (4x int16 LE)
//   [16..2063] : 2,048-byte final 8x8x32 HWC INT8 feature map for live CAM
//   [2064]     : sum8 checksum over bytes [2..2063]
module result_streamer #(
    parameter integer CLKS_PER_BIT = 868
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [1:0]  pred_class,
    input  wire        exit_flag,
    input  wire [31:0] cycle_count,
    input  wire [15:0] logit0,
    input  wire [15:0] logit1,
    input  wire [15:0] logit2,
    input  wire [15:0] logit3,

    output reg  [10:0] fm_rd_addr,
    input  wire [7:0]  fm_rd_data,

    output wire        uart_tx,
    output reg         pkt_valid,
    output reg  [7:0]  pkt_byte,
    output reg         pkt_last,
    output reg         done
);

    localparam [2:0]
        S_IDLE = 3'd0,
        S_PREP = 3'd1,
        S_WAIT = 3'd2,
        S_SEND = 3'd3,
        S_TXW  = 3'd4,
        S_DONE = 3'd5;

    reg [2:0]  state;
    reg [11:0] byte_idx;
    reg [7:0]  checksum;
    reg        tx_start;
    reg [7:0]  tx_data;
    wire       tx_busy;

    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_uart_tx (
        .clk      (clk),
        .rst_n    (rst_n),
        .tx_start (tx_start),
        .tx_data  (tx_data),
        .tx_serial(uart_tx),
        .tx_busy  (tx_busy)
    );

    reg [7:0] cur_byte;
    always @(*) begin
        case (byte_idx)
            12'd0:    cur_byte = 8'hAA;
            12'd1:    cur_byte = 8'h55;
            12'd2:    cur_byte = {6'd0, pred_class};
            12'd3:    cur_byte = {7'd0, exit_flag};
            12'd4:    cur_byte = cycle_count[7:0];
            12'd5:    cur_byte = cycle_count[15:8];
            12'd6:    cur_byte = cycle_count[23:16];
            12'd7:    cur_byte = cycle_count[31:24];
            12'd8:    cur_byte = logit0[7:0];
            12'd9:    cur_byte = logit0[15:8];
            12'd10:   cur_byte = logit1[7:0];
            12'd11:   cur_byte = logit1[15:8];
            12'd12:   cur_byte = logit2[7:0];
            12'd13:   cur_byte = logit2[15:8];
            12'd14:   cur_byte = logit3[7:0];
            12'd15:   cur_byte = logit3[15:8];
            12'd2064: cur_byte = checksum;
            default:  cur_byte = fm_rd_data;
        endcase
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            byte_idx   <= 12'd0;
            checksum   <= 8'd0;
            fm_rd_addr <= 11'd0;
            tx_start   <= 1'b0;
            tx_data    <= 8'd0;
            pkt_valid  <= 1'b0;
            pkt_byte   <= 8'd0;
            pkt_last   <= 1'b0;
            done       <= 1'b0;
        end else begin
            tx_start  <= 1'b0;
            pkt_valid <= 1'b0;
            pkt_last  <= 1'b0;
            done      <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        byte_idx   <= 12'd0;
                        checksum   <= 8'd0;
                        fm_rd_addr <= 11'd0;
                        state      <= S_PREP;
                    end
                end

                S_PREP: begin
                    if (byte_idx >= 12'd16 && byte_idx <= 12'd2063) begin
                        fm_rd_addr <= byte_idx - 12'd16;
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

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
