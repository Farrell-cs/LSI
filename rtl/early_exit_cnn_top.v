`timescale 1ns / 1ps

// Programmable 64-bit Layer-ISA Early-Exit CNN Accelerator (100% PL-only).
// Supports arbitrary layer count via 16x64b microcode prog_mem:
//   OP_HALT (0), OP_CONV3X3 (1), OP_DW3X3 (2), OP_PW1X1 (3), OP_GAP_FC (4), OP_BRANCH_EE (5)
// Unified SPI0 (20 MHz Mode 0) and UART (115,200 bps) command parser:
//   0x5A 0xA5 + 3,072B         : load 32x32x3 INT8 image & auto-start (!busy guarded)
//   0x5A 0xB5 <lo> <hi>        : update signed INT16 LE Early-Exit threshold
//   0x5A 0xC5 <idx> <8B LE>    : reload 64-bit instruction prog_mem[idx[3:0]] (!busy guarded)
//   0x5A 0xD5 <flags>          : bit[0] = zero_skip_en (default 1)
module early_exit_cnn_top #(
    parameter integer CLKS_PER_BIT    = 1085,
    parameter PROG_MEM_FILE           = "prog_mem.hex",
    parameter CONV_W_FILE             = "conv_weights.hex",
    parameter CONV_B_FILE             = "conv_biases.hex",
    parameter FC_EE_W_FILE            = "fc_ee_weights.hex",
    parameter FC_EE_B_FILE            = "fc_ee_biases.hex",
    parameter FC_DEEP_W_FILE          = "fc_deep_weights.hex",
    parameter FC_DEEP_B_FILE          = "fc_deep_biases.hex",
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

    input  wire        spi_sclk,
    input  wire        spi_cs_n,
    input  wire        spi_mosi,
    output wire        spi_miso,

    output wire        pkt_valid,
    output wire [7:0]  pkt_byte,
    output wire        pkt_last,

    output reg         busy,
    output reg         done,
    output reg  [1:0]  pred_class,
    output reg         exit_flag,
    output reg  [31:0] cycle_count,
    output reg  [31:0] skipped_cycles,
    output reg  signed [15:0] logit0,
    output reg  signed [15:0] logit1,
    output reg  signed [15:0] logit2,
    output reg  signed [15:0] logit3,
    output wire signed [15:0] active_ee_thr,
    output wire        zero_skip_active
);

    // 16 x 64-bit programmable Layer-ISA microcode store
    reg [63:0] prog_mem [0:15];

    // Weight ROM (1,536 x 256-bit = 48 KB = 12 RAMB36) & Bias ROM (1,024 x 32-bit = 1 RAMB36)
    (* ram_style = "block" *) reg [255:0] weight_rom [0:1535];
    (* ram_style = "block" *) reg [31:0]  bias_rom   [0:1023];

    integer init_i;
    initial begin
        for (init_i = 0; init_i < 16;   init_i = init_i + 1) prog_mem[init_i]   = 64'd0;
        for (init_i = 0; init_i < 1536; init_i = init_i + 1) weight_rom[init_i] = 256'd0;
        for (init_i = 0; init_i < 1024; init_i = init_i + 1) bias_rom[init_i]   = 32'd0;
        $readmemh(PROG_MEM_FILE, prog_mem);
        $readmemh(CONV_W_FILE,   weight_rom);
        $readmemh(CONV_B_FILE,   bias_rom);
    end

    // Feature-map BRAMs: img=4KB (1 RAMB36), fm_a=8KB (2 RAMB36), fm_b=8KB (2 RAMB36)
    (* ram_style = "block" *) reg [7:0]  img_bram  [0:4095];
    (* ram_style = "block" *) reg [63:0] fm_a_bram [0:1023];
    (* ram_style = "block" *) reg [63:0] fm_b_bram [0:1023];

    // Dual-transport receivers: UART (115,200 bps) + SPI0 (20 MHz Mode 0)
    wire       uart_rx_valid;
    wire [7:0] uart_rx_data;
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_uart_rx (
        .clk       (clk),
        .rst_n     (rst_n),
        .rx_serial (uart_rx),
        .rx_valid  (uart_rx_valid),
        .rx_data   (uart_rx_data)
    );

    wire       spi_rx_valid;
    wire [7:0] spi_rx_data;
    wire [7:0] spi_tx_data;
    wire       spi_tx_next;
    spi_slave u_spi_slave (
        .clk      (clk),
        .rst_n    (rst_n),
        .spi_sclk (spi_sclk),
        .spi_cs_n (spi_cs_n),
        .spi_mosi (spi_mosi),
        .spi_miso (spi_miso),
        .rx_valid (spi_rx_valid),
        .rx_data  (spi_rx_data),
        .tx_data  (spi_tx_data),
        .tx_next  (spi_tx_next)
    );

    wire       cmd_valid  = spi_rx_valid | uart_rx_valid;
    wire       cmd_is_spi = spi_rx_valid;
    wire [7:0] cmd_data   = spi_rx_valid ? spi_rx_data : uart_rx_data;

    localparam [2:0]
        RX_SYNC0    = 3'd0,
        RX_SYNC1    = 3'd1,
        RX_IMG      = 3'd2,
        RX_THR_LO   = 3'd3,
        RX_THR_HI   = 3'd4,
        RX_ISA_IDX  = 3'd5,
        RX_ISA_DATA = 3'd6,
        RX_FLAGS    = 3'd7;

    reg [2:0]  rx_state;
    reg [11:0] rx_cnt;
    reg        rx_auto_start;
    reg        rx_start_is_spi;
    reg        rx_wr_en;
    reg [11:0] rx_wr_addr;
    reg [7:0]  rx_wr_data;
    reg [7:0]  rx_thr_lo;
    reg        uart_thr_override;
    reg signed [15:0] uart_ee_thr;
    reg        zero_skip_en_reg;

    reg [3:0]  isa_wr_idx;
    reg [2:0]  isa_byte_cnt;
    reg [55:0] isa_wr_buf;

    assign zero_skip_active = zero_skip_en_reg;

    always @(posedge clk) begin
        if (!rst_n) begin
            rx_state          <= RX_SYNC0;
            rx_cnt            <= 12'd0;
            rx_auto_start     <= 1'b0;
            rx_start_is_spi   <= 1'b0;
            rx_wr_en          <= 1'b0;
            rx_wr_addr        <= 12'd0;
            rx_wr_data        <= 8'd0;
            rx_thr_lo         <= 8'd0;
            uart_thr_override <= 1'b0;
            uart_ee_thr       <= DEF_EE_THR;
            zero_skip_en_reg  <= 1'b1;
            isa_wr_idx        <= 4'd0;
            isa_byte_cnt      <= 3'd0;
            isa_wr_buf        <= 56'd0;
        end else begin
            rx_auto_start <= 1'b0;
            rx_wr_en      <= 1'b0;

            if (busy && (rx_state == RX_IMG || rx_state == RX_ISA_IDX || rx_state == RX_ISA_DATA)) begin
                rx_state <= RX_SYNC0;
            end else if (cmd_valid) begin
                case (rx_state)
                    RX_SYNC0: begin
                        if (cmd_data == 8'h5A)
                            rx_state <= RX_SYNC1;
                    end

                    RX_SYNC1: begin
                        if (cmd_data == 8'hA5 && !busy) begin
                            rx_cnt   <= 12'd0;
                            rx_state <= RX_IMG;
                        end else if (cmd_data == 8'hB5) begin
                            rx_state <= RX_THR_LO;
                        end else if (cmd_data == 8'hC5 && !busy) begin
                            rx_state <= RX_ISA_IDX;
                        end else if (cmd_data == 8'hD5) begin
                            rx_state <= RX_FLAGS;
                        end else if (cmd_data == 8'h5A) begin
                            rx_state <= RX_SYNC1;
                        end else begin
                            rx_state <= RX_SYNC0;
                        end
                    end

                    RX_IMG: begin
                        if (!busy) begin
                            rx_wr_en   <= 1'b1;
                            rx_wr_addr <= rx_cnt;
                            rx_wr_data <= cmd_data;
                            if (rx_cnt == 12'd3071) begin
                                rx_auto_start   <= 1'b1;
                                rx_start_is_spi <= cmd_is_spi;
                                rx_state        <= RX_SYNC0;
                            end else begin
                                rx_cnt <= rx_cnt + 12'd1;
                            end
                        end else begin
                            rx_state <= RX_SYNC0;
                        end
                    end

                    RX_THR_LO: begin
                        rx_thr_lo <= cmd_data;
                        rx_state  <= RX_THR_HI;
                    end

                    RX_THR_HI: begin
                        uart_ee_thr       <= $signed({cmd_data, rx_thr_lo});
                        uart_thr_override <= 1'b1;
                        rx_state          <= RX_SYNC0;
                    end

                    RX_ISA_IDX: begin
                        isa_wr_idx   <= cmd_data[3:0];
                        isa_byte_cnt <= 3'd0;
                        rx_state     <= RX_ISA_DATA;
                    end

                    RX_ISA_DATA: begin
                        if (isa_byte_cnt == 3'd7) begin
                            prog_mem[isa_wr_idx] <= {cmd_data, isa_wr_buf};
                            rx_state             <= RX_SYNC0;
                        end else begin
                            isa_wr_buf[isa_byte_cnt*8 +: 8] <= cmd_data;
                            isa_byte_cnt <= isa_byte_cnt + 3'd1;
                        end
                    end

                    RX_FLAGS: begin
                        zero_skip_en_reg <= cmd_data[0];
                        rx_state         <= RX_SYNC0;
                    end

                    default: rx_state <= RX_SYNC0;
                endcase
            end
        end
    end

    wire signed [15:0] next_ee_thr = uart_thr_override ? uart_ee_thr :
                                     (ee_threshold == 16'sd0) ? DEF_EE_THR : ee_threshold;
    reg  signed [15:0] latched_ee_thr;
    reg                latched_zero_skip;
    assign active_ee_thr = next_ee_thr;

    // 64-bit Layer-ISA Execution FSM
    localparam [3:0]
        OP_HALT      = 4'd0,
        OP_CONV3X3   = 4'd1,
        OP_DW3X3     = 4'd2,
        OP_PW1X1     = 4'd3,
        OP_GAP_FC    = 4'd4,
        OP_BRANCH_EE = 4'd5;

    localparam [2:0]
        T_IDLE      = 3'd0,
        T_FETCH     = 3'd1,
        T_WAIT_CONV = 3'd2,
        T_WAIT_HEAD = 3'd3,
        T_STREAM    = 3'd4,
        T_DONE      = 3'd5;

    reg [2:0]  top_state;
    reg [3:0]  pc;
    reg [63:0] ir;
    reg [31:0] cyc_cnt;
    reg [31:0] skip_accum;
    reg        counting;
    reg        conv_start;
    reg        head_start;
    reg        stream_start;
    reg        stream_use_spi;
    reg        last_head_ee_taken;
    reg        final_in_b;

    // Decode fields from active instruction register (ir)
    wire [3:0]  ir_opcode   = ir[63:60];
    wire [1:0]  ir_src_sel  = ir[59:58];
    wire        ir_dst_sel  = ir[57];
    wire        ir_pool_en  = ir[56];
    wire [5:0]  ir_in_w     = ir[55:50];
    wire [5:0]  ir_in_h     = ir[49:44];
    wire [7:0]  ir_in_ch    = ir[43:36];
    wire [7:0]  ir_out_ch   = ir[35:28];
    wire [4:0]  ir_shift    = ir[27:23];
    wire [11:0] ir_w_base   = ir[22:11];
    wire [9:0]  ir_b_base   = ir[10:1];
    wire        ir_relu_en  = ir[0];

    wire [63:0] fetch_instr   = prog_mem[pc];
    wire [3:0]  fetch_opcode  = fetch_instr[63:60];
    wire [3:0]  fetch_target  = fetch_instr[4:1];

    // Datapath interconnect
    wire [11:0] conv_img_rd_addr;
    wire [9:0]  conv_src_fm_rd_addr;
    wire        conv_dst_wr_en;
    wire [9:0]  conv_dst_wr_addr;
    wire [63:0] conv_dst_wr_data;
    wire [9:0]  conv_dst_rd_addr;
    wire [11:0] conv_w_rd_addr;
    wire [9:0]  conv_b_rd_addr;
    wire [31:0] conv_skipped;
    wire        conv_done;

    wire [9:0]  head_fm_rd_addr;
    wire        head_done;
    wire [1:0]  head_pred_class;
    wire        head_ee_taken;
    wire signed [15:0] head_l0, head_l1, head_l2, head_l3;

    wire [9:0]  stream_fm_rd_addr;
    wire        stream_done;

    // Synchronous ROM & BRAM ports
    reg [255:0] w_rd_data;
    reg [31:0]  b_rd_data;
    reg [7:0]   img_rd_data;
    reg [63:0]  fm_a_rd_data;
    reg [63:0]  fm_b_rd_data;

    wire head_src_is_b = (ir_src_sel == 2'd2);

    wire [9:0] fm_a_rd_addr =
        (top_state == T_WAIT_HEAD && !head_src_is_b) ? head_fm_rd_addr :
        (top_state == T_STREAM    && !final_in_b)    ? stream_fm_rd_addr :
        (ir_src_sel == 2'd1)                         ? conv_src_fm_rd_addr :
                                                       conv_dst_rd_addr;

    wire [9:0] fm_b_rd_addr =
        (top_state == T_WAIT_HEAD && head_src_is_b)  ? head_fm_rd_addr :
        (top_state == T_STREAM    && final_in_b)     ? stream_fm_rd_addr :
        (ir_src_sel == 2'd2)                         ? conv_src_fm_rd_addr :
                                                       conv_dst_rd_addr;

    wire        img_mux_wr_en   = img_wr_en | rx_wr_en;
    wire [11:0] img_mux_wr_addr = img_wr_en ? img_wr_addr : rx_wr_addr;
    wire [7:0]  img_mux_wr_data = img_wr_en ? img_wr_data : rx_wr_data;

    always @(posedge clk) begin
        w_rd_data <= weight_rom[conv_w_rd_addr];
        b_rd_data <= bias_rom[conv_b_rd_addr];

        if (img_mux_wr_en)
            img_bram[img_mux_wr_addr] <= img_mux_wr_data;
        img_rd_data <= img_bram[conv_img_rd_addr];

        if (conv_dst_wr_en && !ir_dst_sel)
            fm_a_bram[conv_dst_wr_addr] <= conv_dst_wr_data;
        fm_a_rd_data <= fm_a_bram[fm_a_rd_addr];

        if (conv_dst_wr_en && ir_dst_sel)
            fm_b_bram[conv_dst_wr_addr] <= conv_dst_wr_data;
        fm_b_rd_data <= fm_b_bram[fm_b_rd_addr];
    end

    wire [63:0] conv_src_fm_rd_data = (ir_src_sel == 2'd1) ? fm_a_rd_data : fm_b_rd_data;
    wire [63:0] conv_dst_rd_data    = ir_dst_sel ? fm_b_rd_data : fm_a_rd_data;
    wire [63:0] head_fm_rd_data     = head_src_is_b ? fm_b_rd_data : fm_a_rd_data;
    wire [63:0] stream_fm_rd_data   = final_in_b ? fm_b_rd_data : fm_a_rd_data;

    conv_layer_ctrl u_conv (
        .clk            (clk),
        .rst_n          (rst_n),
        .start          (conv_start),
        .zero_skip_en   (latched_zero_skip),
        .opcode         (ir_opcode),
        .src_is_img     (ir_src_sel == 2'd0),
        .pool_en        (ir_pool_en),
        .relu_en        (ir_relu_en),
        .in_w           (ir_in_w),
        .in_h           (ir_in_h),
        .in_ch          (ir_in_ch),
        .out_ch         (ir_out_ch),
        .shift          (ir_shift),
        .w_base         (ir_w_base),
        .b_base         (ir_b_base),
        .img_rd_addr    (conv_img_rd_addr),
        .img_rd_data    (img_rd_data),
        .src_fm_rd_addr (conv_src_fm_rd_addr),
        .src_fm_rd_data (conv_src_fm_rd_data),
        .dst_wr_en      (conv_dst_wr_en),
        .dst_wr_addr    (conv_dst_wr_addr),
        .dst_wr_data    (conv_dst_wr_data),
        .dst_rd_addr    (conv_dst_rd_addr),
        .dst_rd_data    (conv_dst_rd_data),
        .w_rd_addr      (conv_w_rd_addr),
        .w_rd_data      (w_rd_data),
        .b_rd_addr      (conv_b_rd_addr),
        .b_rd_data      (b_rd_data),
        .skipped_cycles (conv_skipped),
        .done           (conv_done)
    );

    early_exit_head #(
        .FC_EE_W_FILE   (FC_EE_W_FILE),
        .FC_EE_B_FILE   (FC_EE_B_FILE),
        .FC_DEEP_W_FILE (FC_DEEP_W_FILE),
        .FC_DEEP_B_FILE (FC_DEEP_B_FILE)
    ) u_head (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (head_start),
        .use_deep_head    (ir_dst_sel),
        .fc_shift         (ir_shift),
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
        .use_spi_tx  (stream_use_spi),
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
        .spi_tx_data (spi_tx_data),
        .spi_tx_next (spi_tx_next),
        .pkt_valid   (pkt_valid),
        .pkt_byte    (pkt_byte),
        .pkt_last    (pkt_last),
        .done        (stream_done)
    );

    always @(posedge clk) begin
        if (!rst_n) begin
            top_state          <= T_IDLE;
            pc                 <= 4'd0;
            ir                 <= 64'd0;
            busy               <= 1'b0;
            done               <= 1'b0;
            cyc_cnt            <= 32'd0;
            skip_accum         <= 32'd0;
            counting           <= 1'b0;
            conv_start         <= 1'b0;
            head_start         <= 1'b0;
            stream_start       <= 1'b0;
            stream_use_spi     <= 1'b0;
            last_head_ee_taken <= 1'b0;
            final_in_b         <= 1'b0;
            latched_ee_thr     <= DEF_EE_THR;
            latched_zero_skip  <= 1'b1;
            pred_class         <= 2'd0;
            exit_flag          <= 1'b0;
            cycle_count        <= 32'd0;
            skipped_cycles     <= 32'd0;
            logit0             <= 16'sd0;
            logit1             <= 16'sd0;
            logit2             <= 16'sd0;
            logit3             <= 16'sd0;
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
                        busy               <= 1'b1;
                        pc                 <= 4'd0;
                        cyc_cnt            <= 32'd0;
                        skip_accum         <= 32'd0;
                        counting           <= 1'b1;
                        last_head_ee_taken <= 1'b0;
                        exit_flag          <= 1'b0;
                        latched_ee_thr     <= next_ee_thr;
                        latched_zero_skip  <= zero_skip_en_reg;
                        stream_use_spi     <= rx_auto_start ? rx_start_is_spi : 1'b0;
                        top_state          <= T_FETCH;
                    end
                end

                T_FETCH: begin
                    ir <= fetch_instr;
                    case (fetch_opcode)
                        OP_CONV3X3, OP_DW3X3, OP_PW1X1: begin
                            conv_start <= 1'b1;
                            top_state  <= T_WAIT_CONV;
                        end

                        OP_GAP_FC: begin
                            head_start <= 1'b1;
                            top_state  <= T_WAIT_HEAD;
                        end

                        OP_BRANCH_EE: begin
                            if (last_head_ee_taken) begin
                                exit_flag <= 1'b1;
                                pc        <= fetch_target;
                            end else begin
                                pc        <= pc + 4'd1;
                            end
                            top_state <= T_FETCH;
                        end

                        default: begin // OP_HALT
                            counting       <= 1'b0;
                            cycle_count    <= cyc_cnt;
                            skipped_cycles <= skip_accum;
                            stream_start   <= 1'b1;
                            top_state      <= T_STREAM;
                        end
                    endcase
                end

                T_WAIT_CONV: begin
                    if (conv_done) begin
                        skip_accum <= skip_accum + conv_skipped;
                        pc         <= pc + 4'd1;
                        top_state  <= T_FETCH;
                    end
                end

                T_WAIT_HEAD: begin
                    if (head_done) begin
                        pred_class         <= head_pred_class;
                        last_head_ee_taken <= head_ee_taken;
                        logit0             <= head_l0;
                        logit1             <= head_l1;
                        logit2             <= head_l2;
                        logit3             <= head_l3;
                        final_in_b         <= head_src_is_b;
                        pc                 <= pc + 4'd1;
                        top_state          <= T_FETCH;
                    end
                end

                T_STREAM: begin
                    if (stream_done)
                        top_state <= T_DONE;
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
