`timescale 1ns / 1ps

module early_exit_cnn_top #(
    parameter integer CLKS_PER_BIT   = 868,
    parameter CONV_W_FILE            = "conv_weights.hex",
    parameter CONV_B_FILE            = "conv_biases.hex",
    parameter FC_EE_W_FILE           = "fc_ee_weights.hex",
    parameter FC_EE_B_FILE           = "fc_ee_biases.hex",
    parameter FC_DEEP_W_FILE         = "fc_deep_weights.hex",
    parameter FC_DEEP_B_FILE         = "fc_deep_biases.hex",
    parameter [4:0] SHIFT_CONV1      = 5'd7,
    parameter [4:0] SHIFT_CONV2      = 5'd6,
    parameter [4:0] SHIFT_CONV3      = 5'd8,
    parameter [4:0] SHIFT_CONV4      = 5'd6,
    parameter [4:0] SHIFT_CONV5      = 5'd8,
    parameter [4:0] SHIFT_CONV6      = 5'd9,
    parameter integer FC_SHIFT       = 5,
    parameter signed [15:0] DEF_EE_THR = 16'sd34
) (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        start,
    input  wire        ee_enable,
    input  wire signed [15:0] ee_threshold,

    input  wire        img_wr_en,
    input  wire [11:0] img_wr_addr,
    input  wire [7:0]  img_wr_data,

    input  wire        uart_rx,
    output wire        uart_tx,

    output wire        pkt_valid,
    output wire [7:0]  pkt_byte,
    output wire        pkt_last,

    output reg         busy,
    output reg         done,
    output reg  [1:0]  pred_class,
    output reg         exit_flag,
    output reg  [31:0] cycle_count,
    output reg  signed [15:0] logit0,
    output reg  signed [15:0] logit1,
    output reg  signed [15:0] logit2,
    output reg  signed [15:0] logit3,
    output wire signed [15:0] active_ee_thr
);

    // Weight and bias ROMs (synthesized to BRAM: 2,907 x 256-bit weights, 256 x 32-bit biases)
    (* ram_style = "block" *) reg [255:0] weight_rom [0:2906];
    (* ram_style = "block" *) reg [31:0]  bias_rom   [0:255];

    initial begin
        $readmemh(CONV_W_FILE, weight_rom);
        $readmemh(CONV_B_FILE, bias_rom);
    end

    // Ping-pong feature map BRAMs: img=4KB (1 BRAM36), fm_a=8KB (2 BRAM36), fm_b=4KB (1 BRAM36)
    (* ram_style = "block" *) reg [7:0] img_bram  [0:4095];
    (* ram_style = "block" *) reg [7:0] fm_a_bram [0:8191];
    (* ram_style = "block" *) reg [7:0] fm_b_bram [0:4095];

    // UART RX controller:
    //   1) 0x5A 0xA5 + 3,072B -> load 32x32x3 INT8 image into img_bram & auto-start (guarded by !busy)
    //   2) 0x5A 0xB5 <thr_lo> <thr_hi> -> update runtime INT16 LE Early-Exit threshold
    wire       rx_valid;
    wire [7:0] rx_data;
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_uart_rx (
        .clk       (clk),
        .rst_n     (rst_n),
        .rx_serial (uart_rx),
        .rx_valid  (rx_valid),
        .rx_data   (rx_data)
    );

    localparam [2:0]
        RX_SYNC0  = 3'd0,
        RX_SYNC1  = 3'd1,
        RX_IMG    = 3'd2,
        RX_THR_LO = 3'd3,
        RX_THR_HI = 3'd4;

    reg [2:0]  rx_state;
    reg [11:0] rx_cnt;
    reg        rx_auto_start;
    reg        rx_wr_en;
    reg [11:0] rx_wr_addr;
    reg [7:0]  rx_wr_data;
    reg [7:0]  rx_thr_lo;
    reg        uart_thr_override;
    reg signed [15:0] uart_ee_thr;

    always @(posedge clk) begin
        if (!rst_n) begin
            rx_state          <= RX_SYNC0;
            rx_cnt            <= 12'd0;
            rx_auto_start     <= 1'b0;
            rx_wr_en          <= 1'b0;
            rx_wr_addr        <= 12'd0;
            rx_wr_data        <= 8'd0;
            rx_thr_lo         <= 8'd0;
            uart_thr_override <= 1'b0;
            uart_ee_thr       <= DEF_EE_THR;
        end else begin
            rx_auto_start <= 1'b0;
            rx_wr_en      <= 1'b0;

            // Abort in-progress RX image write if external start asserted busy
            if (busy && (rx_state == RX_IMG)) begin
                rx_state <= RX_SYNC0;
            end else if (rx_valid) begin
                case (rx_state)
                    RX_SYNC0: begin
                        if (rx_data == 8'h5A)
                            rx_state <= RX_SYNC1;
                    end

                    RX_SYNC1: begin
                        if (rx_data == 8'hA5 && !busy) begin
                            rx_cnt   <= 12'd0;
                            rx_state <= RX_IMG;
                        end else if (rx_data == 8'hB5) begin
                            rx_state <= RX_THR_LO;
                        end else if (rx_data == 8'h5A) begin
                            rx_state <= RX_SYNC1;
                        end else begin
                            rx_state <= RX_SYNC0;
                        end
                    end

                    RX_IMG: begin
                        if (!busy) begin
                            rx_wr_en   <= 1'b1;
                            rx_wr_addr <= rx_cnt;
                            rx_wr_data <= rx_data;
                            if (rx_cnt == 12'd3071) begin
                                rx_auto_start <= 1'b1;
                                rx_state      <= RX_SYNC0;
                            end else begin
                                rx_cnt <= rx_cnt + 12'd1;
                            end
                        end else begin
                            rx_state <= RX_SYNC0;
                        end
                    end

                    RX_THR_LO: begin
                        rx_thr_lo <= rx_data;
                        rx_state  <= RX_THR_HI;
                    end

                    RX_THR_HI: begin
                        uart_ee_thr       <= $signed({rx_data, rx_thr_lo});
                        uart_thr_override <= 1'b1;
                        rx_state          <= RX_SYNC0;
                    end

                    default: rx_state <= RX_SYNC0;
                endcase
            end
        end
    end

    wire signed [15:0] next_ee_thr = uart_thr_override ? uart_ee_thr :
                                     (ee_threshold == 16'sd0) ? DEF_EE_THR : ee_threshold;
    reg  signed [15:0] latched_ee_thr;
    assign active_ee_thr = next_ee_thr;

    // Top-level 6-layer sequencer FSM
    localparam [3:0]
        T_IDLE    = 4'd0,
        T_CONV1   = 4'd1,
        T_CONV2   = 4'd2,
        T_CONV3   = 4'd3,
        T_HEAD_EE = 4'd4,
        T_CONV4   = 4'd5,
        T_CONV5   = 4'd6,
        T_CONV6   = 4'd7,
        T_HEAD_DP = 4'd8,
        T_STREAM  = 4'd9,
        T_DONE    = 4'd10;

    reg [3:0]  top_state;
    reg [31:0] cyc_cnt;
    reg        counting;
    reg        conv_start;
    reg        head_start;
    reg        head_use_deep;
    reg        stream_start;
    reg        final_in_b; // 0: final 8x8x32 FM in fm_a (EE), 1: fm_b (Deep)

    // Layer configuration mux
    reg [5:0]  cfg_in_w, cfg_in_h;
    reg [6:0]  cfg_in_ch, cfg_out_ch;
    reg [1:0]  cfg_stride;
    reg        cfg_pool_en;
    reg [11:0] cfg_w_base;
    reg [7:0]  cfg_b_base;
    reg [4:0]  cfg_shift;
    reg [1:0]  cfg_src_sel; // 0: img_bram, 1: fm_a_bram, 2: fm_b_bram
    reg        cfg_dst_sel; // 0: fm_a_bram, 1: fm_b_bram

    always @(*) begin
        cfg_in_w    = 6'd32;
        cfg_in_h    = 6'd32;
        cfg_in_ch   = 7'd3;
        cfg_out_ch  = 7'd32;
        cfg_stride  = 2'd1;
        cfg_pool_en = 1'b1;
        cfg_w_base  = 12'd0;
        cfg_b_base  = 8'd0;
        cfg_shift   = SHIFT_CONV1;
        cfg_src_sel = 2'd0;
        cfg_dst_sel = 1'b0;

        case (top_state)
            T_CONV1: begin
                cfg_in_w    = 6'd32; cfg_in_h = 6'd32; cfg_in_ch = 7'd3;  cfg_out_ch = 7'd32;
                cfg_stride  = 2'd1;  cfg_pool_en = 1'b1;
                cfg_w_base  = 12'd0; cfg_b_base  = 8'd0;  cfg_shift = SHIFT_CONV1;
                cfg_src_sel = 2'd0;  cfg_dst_sel = 1'b0;  // img -> fm_a (16x16x32 = 8KB)
            end
            T_CONV2: begin
                cfg_in_w    = 6'd16; cfg_in_h = 6'd16; cfg_in_ch = 7'd32; cfg_out_ch = 7'd32;
                cfg_stride  = 2'd1;  cfg_pool_en = 1'b1;
                cfg_w_base  = 12'd27; cfg_b_base = 8'd32; cfg_shift = SHIFT_CONV2;
                cfg_src_sel = 2'd1;  cfg_dst_sel = 1'b1;  // fm_a -> fm_b (8x8x32 = 2KB)
            end
            T_CONV3: begin
                cfg_in_w    = 6'd8;  cfg_in_h = 6'd8;  cfg_in_ch = 7'd32; cfg_out_ch = 7'd32;
                cfg_stride  = 2'd1;  cfg_pool_en = 1'b0;
                cfg_w_base  = 12'd315; cfg_b_base = 8'd64; cfg_shift = SHIFT_CONV3;
                cfg_src_sel = 2'd2;  cfg_dst_sel = 1'b0;  // fm_b -> fm_a (8x8x32 = 2KB, EE CAM)
            end
            T_CONV4: begin
                cfg_in_w    = 6'd8;  cfg_in_h = 6'd8;  cfg_in_ch = 7'd32; cfg_out_ch = 7'd64;
                cfg_stride  = 2'd1;  cfg_pool_en = 1'b0;
                cfg_w_base  = 12'd603; cfg_b_base = 8'd96; cfg_shift = SHIFT_CONV4;
                cfg_src_sel = 2'd1;  cfg_dst_sel = 1'b1;  // fm_a -> fm_b (8x8x64 = 4KB)
            end
            T_CONV5: begin
                cfg_in_w    = 6'd8;  cfg_in_h = 6'd8;  cfg_in_ch = 7'd64; cfg_out_ch = 7'd64;
                cfg_stride  = 2'd1;  cfg_pool_en = 1'b0;
                cfg_w_base  = 12'd1179; cfg_b_base = 8'd160; cfg_shift = SHIFT_CONV5;
                cfg_src_sel = 2'd2;  cfg_dst_sel = 1'b0;  // fm_b -> fm_a (8x8x64 = 4KB)
            end
            T_CONV6: begin
                cfg_in_w    = 6'd8;  cfg_in_h = 6'd8;  cfg_in_ch = 7'd64; cfg_out_ch = 7'd32;
                cfg_stride  = 2'd1;  cfg_pool_en = 1'b0;
                cfg_w_base  = 12'd2331; cfg_b_base = 8'd224; cfg_shift = SHIFT_CONV6;
                cfg_src_sel = 2'd1;  cfg_dst_sel = 1'b1;  // fm_a -> fm_b (8x8x32 = 2KB, Deep CAM)
            end
            default: ;
        endcase
    end

    wire [12:0] conv_src_rd_addr;
    wire        conv_dst_wr_en;
    wire [12:0] conv_dst_wr_addr;
    wire [7:0]  conv_dst_wr_data;
    wire [12:0] conv_dst_rd_addr;
    wire [11:0] conv_w_rd_addr;
    wire [7:0]  conv_b_rd_addr;
    wire        conv_done;

    wire [10:0] head_fm_rd_addr;
    wire        head_done;
    wire [1:0]  head_pred_class;
    wire        head_ee_taken;
    wire signed [15:0] head_l0, head_l1, head_l2, head_l3;

    wire [10:0] stream_fm_rd_addr;
    wire        stream_done;

    // Synchronous ROM & BRAM ports
    reg [255:0] w_rd_data;
    reg [31:0]  b_rd_data;
    reg [7:0]   img_rd_data;
    reg [7:0]   fm_a_rd_data;
    reg [7:0]   fm_b_rd_data;

    wire [12:0] fm_a_rd_addr =
        (top_state == T_HEAD_EE)                ? {2'd0, head_fm_rd_addr} :
        (top_state == T_STREAM && !final_in_b)  ? {2'd0, stream_fm_rd_addr} :
        (cfg_src_sel == 2'd1)                   ? conv_src_rd_addr :
                                                  conv_dst_rd_addr;

    wire [11:0] fm_b_rd_addr =
        (top_state == T_HEAD_DP)                ? {1'b0, head_fm_rd_addr} :
        (top_state == T_STREAM && final_in_b)   ? {1'b0, stream_fm_rd_addr} :
        (cfg_src_sel == 2'd2)                   ? conv_src_rd_addr[11:0] :
                                                  conv_dst_rd_addr[11:0];

    wire        img_mux_wr_en   = img_wr_en | rx_wr_en;
    wire [11:0] img_mux_wr_addr = img_wr_en ? img_wr_addr : rx_wr_addr;
    wire [7:0]  img_mux_wr_data = img_wr_en ? img_wr_data : rx_wr_data;

    always @(posedge clk) begin
        w_rd_data <= weight_rom[conv_w_rd_addr];
        b_rd_data <= bias_rom[conv_b_rd_addr];

        if (img_mux_wr_en)
            img_bram[img_mux_wr_addr] <= img_mux_wr_data;
        img_rd_data <= img_bram[conv_src_rd_addr[11:0]];

        if (conv_dst_wr_en && !cfg_dst_sel)
            fm_a_bram[conv_dst_wr_addr] <= conv_dst_wr_data;
        fm_a_rd_data <= fm_a_bram[fm_a_rd_addr];

        if (conv_dst_wr_en && cfg_dst_sel)
            fm_b_bram[conv_dst_wr_addr[11:0]] <= conv_dst_wr_data;
        fm_b_rd_data <= fm_b_bram[fm_b_rd_addr];
    end

    wire [7:0] conv_src_rd_data  = (cfg_src_sel == 2'd0) ? img_rd_data :
                                   (cfg_src_sel == 2'd1) ? fm_a_rd_data :
                                                           fm_b_rd_data;
    wire [7:0] conv_dst_rd_data  = cfg_dst_sel ? fm_b_rd_data : fm_a_rd_data;
    wire [7:0] head_fm_rd_data   = head_use_deep ? fm_b_rd_data : fm_a_rd_data;
    wire [7:0] stream_fm_rd_data = final_in_b ? fm_b_rd_data : fm_a_rd_data;

    conv_layer_ctrl u_conv (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (conv_start),
        .in_w        (cfg_in_w),
        .in_h        (cfg_in_h),
        .in_ch       (cfg_in_ch),
        .out_ch      (cfg_out_ch),
        .stride      (cfg_stride),
        .pool_en     (cfg_pool_en),
        .w_base      (cfg_w_base),
        .b_base      (cfg_b_base),
        .shift       (cfg_shift),
        .src_rd_addr (conv_src_rd_addr),
        .src_rd_data (conv_src_rd_data),
        .dst_wr_en   (conv_dst_wr_en),
        .dst_wr_addr (conv_dst_wr_addr),
        .dst_wr_data (conv_dst_wr_data),
        .dst_rd_addr (conv_dst_rd_addr),
        .dst_rd_data (conv_dst_rd_data),
        .w_rd_addr   (conv_w_rd_addr),
        .w_rd_data   (w_rd_data),
        .b_rd_addr   (conv_b_rd_addr),
        .b_rd_data   (b_rd_data),
        .done        (conv_done)
    );

    early_exit_head #(
        .FC_EE_W_FILE   (FC_EE_W_FILE),
        .FC_EE_B_FILE   (FC_EE_B_FILE),
        .FC_DEEP_W_FILE (FC_DEEP_W_FILE),
        .FC_DEEP_B_FILE (FC_DEEP_B_FILE),
        .FC_SHIFT       (FC_SHIFT)
    ) u_head (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (head_start),
        .use_deep_head    (head_use_deep),
        .ee_enable        (ee_enable),
        .ee_threshold     (latched_ee_thr),
        .fm_rd_addr       (head_fm_rd_addr),
        .fm_rd_data       (head_fm_rd_data),
        .done             (head_done),
        .pred_class       (head_pred_class),
        .early_exit_taken (head_ee_taken),
        .logit0           (head_l0),
        .logit1           (head_l1),
        .logit2           (head_l2),
        .logit3           (head_l3)
    );

    result_streamer #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_streamer (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (stream_start),
        .pred_class  (pred_class),
        .exit_flag   (exit_flag),
        .cycle_count (cycle_count),
        .logit0      (logit0),
        .logit1      (logit1),
        .logit2      (logit2),
        .logit3      (logit3),
        .fm_rd_addr  (stream_fm_rd_addr),
        .fm_rd_data  (stream_fm_rd_data),
        .uart_tx     (uart_tx),
        .pkt_valid   (pkt_valid),
        .pkt_byte    (pkt_byte),
        .pkt_last    (pkt_last),
        .done        (stream_done)
    );

    always @(posedge clk) begin
        if (!rst_n) begin
            top_state      <= T_IDLE;
            busy           <= 1'b0;
            done           <= 1'b0;
            cyc_cnt        <= 32'd0;
            counting       <= 1'b0;
            conv_start     <= 1'b0;
            head_start     <= 1'b0;
            head_use_deep  <= 1'b0;
            stream_start   <= 1'b0;
            final_in_b     <= 1'b0;
            latched_ee_thr <= DEF_EE_THR;
            pred_class     <= 2'd0;
            exit_flag      <= 1'b0;
            cycle_count    <= 32'd0;
            logit0         <= 16'sd0;
            logit1         <= 16'sd0;
            logit2         <= 16'sd0;
            logit3         <= 16'sd0;
        end else begin
            done         <= 1'b0;
            conv_start   <= 1'b0;
            head_start   <= 1'b0;
            stream_start <= 1'b0;

            if (counting)
                cyc_cnt <= cyc_cnt + 32'd1;

            case (top_state)
                T_IDLE: begin
                    busy     <= 1'b0;
                    counting <= 1'b0;
                    if (start || rx_auto_start) begin
                        busy           <= 1'b1;
                        cyc_cnt        <= 32'd0;
                        counting       <= 1'b1;
                        latched_ee_thr <= next_ee_thr;
                        top_state      <= T_CONV1;
                        conv_start     <= 1'b1;
                    end
                end

                T_CONV1: begin
                    if (conv_done) begin
                        top_state  <= T_CONV2;
                        conv_start <= 1'b1;
                    end
                end

                T_CONV2: begin
                    if (conv_done) begin
                        top_state  <= T_CONV3;
                        conv_start <= 1'b1;
                    end
                end

                T_CONV3: begin
                    if (conv_done) begin
                        top_state     <= T_HEAD_EE;
                        head_use_deep <= 1'b0;
                        head_start    <= 1'b1;
                    end
                end

                T_HEAD_EE: begin
                    if (head_done) begin
                        if (head_ee_taken) begin
                            counting     <= 1'b0;
                            cycle_count  <= cyc_cnt;
                            pred_class   <= head_pred_class;
                            exit_flag    <= 1'b1;
                            logit0       <= head_l0;
                            logit1       <= head_l1;
                            logit2       <= head_l2;
                            logit3       <= head_l3;
                            final_in_b   <= 1'b0; // EE CAM resides in fm_a_bram
                            top_state    <= T_STREAM;
                            stream_start <= 1'b1;
                        end else begin
                            top_state  <= T_CONV4;
                            conv_start <= 1'b1;
                        end
                    end
                end

                T_CONV4: begin
                    if (conv_done) begin
                        top_state  <= T_CONV5;
                        conv_start <= 1'b1;
                    end
                end

                T_CONV5: begin
                    if (conv_done) begin
                        top_state  <= T_CONV6;
                        conv_start <= 1'b1;
                    end
                end

                T_CONV6: begin
                    if (conv_done) begin
                        top_state     <= T_HEAD_DP;
                        head_use_deep <= 1'b1;
                        head_start    <= 1'b1;
                    end
                end

                T_HEAD_DP: begin
                    if (head_done) begin
                        counting     <= 1'b0;
                        cycle_count  <= cyc_cnt;
                        pred_class   <= head_pred_class;
                        exit_flag    <= 1'b0;
                        logit0       <= head_l0;
                        logit1       <= head_l1;
                        logit2       <= head_l2;
                        logit3       <= head_l3;
                        final_in_b   <= 1'b1; // Deep CAM resides in fm_b_bram
                        top_state    <= T_STREAM;
                        stream_start <= 1'b1;
                    end
                end

                T_STREAM: begin
                    if (stream_done) begin
                        top_state <= T_DONE;
                    end
                end

                T_DONE: begin
                    done      <= 1'b1;
                    busy      <= 1'b0;
                    top_state <= T_IDLE;
                end

                default: top_state <= T_IDLE;
            endcase
        end
    end

endmodule
