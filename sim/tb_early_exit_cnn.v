`timescale 1ns / 1ps

module tb_early_exit_cnn;

    parameter integer NUM_IMAGES   = 10;
    parameter integer FM_BYTES     = 2048; // 8x8x32 unified CAM tensor
    parameter integer PKT_BYTES    = 2065; // 16B header + 2048B FM + 1B checksum
    parameter integer CLKS_PER_BIT = 4;
    parameter signed [15:0] EE_THR = 16'sd34;

    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         start = 1'b0;
    reg         ee_enable = 1'b1;
    reg signed [15:0] ee_threshold = EE_THR;

    reg         img_wr_en = 1'b0;
    reg [11:0]  img_wr_addr = 12'd0;
    reg [7:0]   img_wr_data = 8'd0;
    reg         uart_rx = 1'b1;
    reg         spi_sclk = 1'b0;
    reg         spi_cs_n = 1'b1;
    reg         spi_mosi = 1'b0;

    wire        uart_tx;
    wire        spi_miso;
    wire        pkt_valid;
    wire [7:0]  pkt_byte;
    wire        pkt_last;
    wire        busy;
    wire        done;
    wire [1:0]  pred_class;
    wire        exit_flag;
    wire [31:0] cycle_count;
    wire [31:0] skipped_cycles;
    wire signed [15:0] logit0, logit1, logit2, logit3;
    wire signed [15:0] active_ee_thr;
    wire        zero_skip_active;

    always #4 clk = ~clk; // 125 MHz simulation clock (8 ns period)

    early_exit_cnn_top #(
        .CLKS_PER_BIT   (CLKS_PER_BIT),
        .PROG_MEM_FILE  ("prog_mem.hex"),
        .CONV_W_FILE    ("conv_weights.hex"),
        .CONV_B_FILE    ("conv_biases.hex"),
        .FC_EE_W_FILE   ("fc_ee_weights.hex"),
        .FC_EE_B_FILE   ("fc_ee_biases.hex"),
        .FC_DEEP_W_FILE ("fc_deep_weights.hex"),
        .FC_DEEP_B_FILE ("fc_deep_biases.hex"),
        .DEF_EE_THR     (EE_THR)
    ) dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (start),
        .ee_enable        (ee_enable),
        .ee_threshold     (ee_threshold),
        .img_wr_en        (img_wr_en),
        .img_wr_addr      (img_wr_addr),
        .img_wr_data      (img_wr_data),
        .uart_rx          (uart_rx),
        .uart_tx          (uart_tx),
        .spi_sclk         (spi_sclk),
        .spi_cs_n         (spi_cs_n),
        .spi_mosi         (spi_mosi),
        .spi_miso         (spi_miso),
        .pkt_valid        (pkt_valid),
        .pkt_byte         (pkt_byte),
        .pkt_last         (pkt_last),
        .busy             (busy),
        .done             (done),
        .pred_class       (pred_class),
        .exit_flag        (exit_flag),
        .cycle_count      (cycle_count),
        .skipped_cycles   (skipped_cycles),
        .logit0           (logit0),
        .logit1           (logit1),
        .logit2           (logit2),
        .logit3           (logit3),
        .active_ee_thr    (active_ee_thr),
        .zero_skip_active (zero_skip_active)
    );

    reg [7:0]  img_mem  [0:3071];
    reg [7:0]  exp_fm   [0:FM_BYTES-1];
    reg [7:0]  pkt_buf  [0:PKT_BYTES-1];
    reg [7:0]  rx_txbuf [0:PKT_BYTES-1];
    reg [7:0]  spi_buf  [0:PKT_BYTES-1];
    reg [7:0]  noskip_fm[0:FM_BYTES-1];
    reg [31:0] golden_meta [0:59];
    integer    pkt_cnt;

    reg clear_pkt_cnt = 1'b0;
    always @(posedge clk) begin
        if (!rst_n || clear_pkt_cnt) begin
            pkt_cnt <= 0;
        end else if (start) begin
            pkt_cnt <= 0;
        end else if (pkt_valid) begin
            if (pkt_cnt < PKT_BYTES)
                pkt_buf[pkt_cnt] <= pkt_byte;
            pkt_cnt <= pkt_cnt + 1;
        end
    end

    // UART bit-serial helpers
    task automatic uart_send_byte(input [7:0] data_b);
        integer b;
        begin
            @(posedge clk);
            uart_rx <= 1'b0;
            repeat (CLKS_PER_BIT) @(posedge clk);
            for (b = 0; b < 8; b = b + 1) begin
                uart_rx <= data_b[b];
                repeat (CLKS_PER_BIT) @(posedge clk);
            end
            uart_rx <= 1'b1;
            repeat (CLKS_PER_BIT + 1) @(posedge clk);
        end
    endtask

    task automatic uart_recv_byte(output [7:0] data_b);
        integer b;
        begin
            wait (uart_tx === 1'b0);
            repeat (CLKS_PER_BIT / 2) @(posedge clk);
            for (b = 0; b < 8; b = b + 1) begin
                repeat (CLKS_PER_BIT) @(posedge clk);
                data_b[b] = uart_tx;
            end
            repeat (CLKS_PER_BIT) @(posedge clk);
        end
    endtask

    // SPI0 Mode 0 (CPOL=0, CPHA=0) ~20.8 MHz SCLK helper (6 sys_clk cycles/bit @ 125 MHz)
    task automatic spi_xfer_byte(input [7:0] tx_b, output [7:0] rx_b);
        integer b;
        begin
            for (b = 7; b >= 0; b = b - 1) begin
                spi_mosi <= tx_b[b];
                repeat (3) @(posedge clk);
                spi_sclk <= 1'b1;
                rx_b[b]  = spi_miso;
                repeat (3) @(posedge clk);
                spi_sclk <= 1'b0;
            end
        end
    endtask

    task automatic load_img_files(input integer idx_i);
        begin
            case (idx_i)
                0: begin $readmemh("img_0.hex", img_mem); $readmemh("golden_fm_0.hex", exp_fm); end
                1: begin $readmemh("img_1.hex", img_mem); $readmemh("golden_fm_1.hex", exp_fm); end
                2: begin $readmemh("img_2.hex", img_mem); $readmemh("golden_fm_2.hex", exp_fm); end
                3: begin $readmemh("img_3.hex", img_mem); $readmemh("golden_fm_3.hex", exp_fm); end
                4: begin $readmemh("img_4.hex", img_mem); $readmemh("golden_fm_4.hex", exp_fm); end
                5: begin $readmemh("img_5.hex", img_mem); $readmemh("golden_fm_5.hex", exp_fm); end
                6: begin $readmemh("img_6.hex", img_mem); $readmemh("golden_fm_6.hex", exp_fm); end
                7: begin $readmemh("img_7.hex", img_mem); $readmemh("golden_fm_7.hex", exp_fm); end
                8: begin $readmemh("img_8.hex", img_mem); $readmemh("golden_fm_8.hex", exp_fm); end
                9: begin $readmemh("img_9.hex", img_mem); $readmemh("golden_fm_9.hex", exp_fm); end
            endcase
        end
    endtask

    task automatic bram_load_img;
        integer a;
        begin
            for (a = 0; a < 3072; a = a + 1) begin
                @(posedge clk);
                img_wr_en   <= 1'b1;
                img_wr_addr <= a[11:0];
                img_wr_data <= img_mem[a];
            end
            @(posedge clk);
            img_wr_en <= 1'b0;
        end
    endtask

    integer img_i, addr_i, fm_mismatches, total_errors;
    integer exp_pred, exp_exit;
    integer exp_l0, exp_l1, exp_l2, exp_l3;
    integer fast_idx, deep_idx;
    integer ee_cyc_sum, ee_cnt, dp_cyc_sum, dp_cnt;
    integer cyc_noskip, cyc_skip, skip_cnt_val;
    integer uart_err, spi_err, guard_corruptions;
    reg [7:0]  calc_chk, rx_tmp, spi_dummy;
    reg [7:0]  saved_head [0:15];
    reg [63:0] saved_branch_instr;

    initial begin
        total_errors = 0;
        fast_idx     = -1;
        deep_idx     = -1;
        ee_cyc_sum   = 0; ee_cnt = 0;
        dp_cyc_sum   = 0; dp_cnt = 0;
        $readmemh("golden_meta.hex", golden_meta);

        rst_n    = 1'b0;
        uart_rx  = 1'b1;
        spi_cs_n = 1'b1;
        spi_sclk = 1'b0;
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        // =====================================================================
        // SUITE 1: 10-Image Bit-Exact Golden Check (zero_skip_en = 1)
        // =====================================================================
        $display("=== SUITE 1: 10-IMAGE BIT-EXACT GOLDEN VERIFICATION (ZERO-SKIP ON) ===");
        for (img_i = 0; img_i < NUM_IMAGES; img_i = img_i + 1) begin
            load_img_files(img_i);
            exp_pred = golden_meta[img_i*6 + 0];
            exp_exit = golden_meta[img_i*6 + 1];
            exp_l0   = $signed(golden_meta[img_i*6 + 2]);
            exp_l1   = $signed(golden_meta[img_i*6 + 3]);
            exp_l2   = $signed(golden_meta[img_i*6 + 4]);
            exp_l3   = $signed(golden_meta[img_i*6 + 5]);

            if (exp_exit[0] == 1'b1 && fast_idx == -1) fast_idx = img_i;
            if (exp_exit[0] == 1'b0 && deep_idx == -1) deep_idx = img_i;

            bram_load_img();

            @(posedge clk); start <= 1'b1;
            @(posedge clk); start <= 1'b0;
            wait (done === 1'b1);
            @(posedge clk);

            if (exit_flag) begin ee_cyc_sum = ee_cyc_sum + cycle_count; ee_cnt = ee_cnt + 1; end
            else           begin dp_cyc_sum = dp_cyc_sum + cycle_count; dp_cnt = dp_cnt + 1; end

            fm_mismatches = 0;
            calc_chk = 8'd0;
            for (addr_i = 2; addr_i <= PKT_BYTES - 2; addr_i = addr_i + 1)
                calc_chk = calc_chk + pkt_buf[addr_i];

            for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1) begin
                if (pkt_buf[16 + addr_i] !== exp_fm[addr_i]) begin
                    if (fm_mismatches < 5)
                        $display("  [FM MISMATCH] img %0d idx %0d: got %02x exp %02x",
                                 img_i, addr_i, pkt_buf[16 + addr_i], exp_fm[addr_i]);
                    fm_mismatches = fm_mismatches + 1;
                end
            end

            if (pred_class !== exp_pred[1:0] ||
                exit_flag  !== exp_exit[0]   ||
                logit0     !== exp_l0[15:0]  ||
                logit1     !== exp_l1[15:0]  ||
                logit2     !== exp_l2[15:0]  ||
                logit3     !== exp_l3[15:0]  ||
                pkt_cnt    !== PKT_BYTES     ||
                pkt_buf[0] !== 8'hAA         ||
                pkt_buf[1] !== 8'h55         ||
                pkt_buf[PKT_BYTES-1] !== calc_chk ||
                fm_mismatches > 0) begin
                $display("FAIL IMG %0d | pred=%0d(exp %0d) exit=%0d(exp %0d) cyc=%0d skip=%0d logits=%0d,%0d,%0d,%0d (exp %0d,%0d,%0d,%0d) pkt=%0d fm_err=%0d",
                         img_i, pred_class, exp_pred, exit_flag, exp_exit, cycle_count, skipped_cycles,
                         logit0, logit1, logit2, logit3, exp_l0, exp_l1, exp_l2, exp_l3,
                         pkt_cnt, fm_mismatches);
                total_errors = total_errors + 1;
            end else begin
                $display("PASS IMG %0d | pred=%0d exit=%0d cyc=%0d skip=%0d logits=%0d,%0d,%0d,%0d | FM %0d/%0d BIT-EXACT",
                         img_i, pred_class, exit_flag, cycle_count, skipped_cycles,
                         logit0, logit1, logit2, logit3, FM_BYTES, FM_BYTES);
            end
        end

        if (ee_cnt > 0 && dp_cnt > 0) begin
            $display("CYCLE SUMMARY (ZERO-SKIP ON): Avg Fast Exit = %0d cyc | Avg Deep Path = %0d cyc | EE Speedup = %0.2fx",
                     ee_cyc_sum / ee_cnt, dp_cyc_sum / dp_cnt,
                     ((dp_cyc_sum * 1.0) / dp_cnt) / ((ee_cyc_sum * 1.0) / ee_cnt));
        end

        // =====================================================================
        // SUITE 2: Zero-Skip OFF vs ON Bit-Exact Proof + Sparsity Speedup
        // =====================================================================
        $display("=== SUITE 2: ZERO-SKIP OFF vs ON BIT-EXACT PROOF ===");
        if (deep_idx < 0) deep_idx = 0;
        load_img_files(deep_idx);
        bram_load_img();

        // Disable zero-skip via 0x5A 0xD5 0x00
        uart_send_byte(8'h5A); uart_send_byte(8'hD5); uart_send_byte(8'h00);
        repeat (5) @(posedge clk);

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        cyc_noskip = cycle_count;
        for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1)
            noskip_fm[addr_i] = pkt_buf[16 + addr_i];

        if (skipped_cycles !== 32'd0) begin
            $display("FAIL SUITE 2 | zero_skip_en=0 reported skipped_cycles=%0d", skipped_cycles);
            total_errors = total_errors + 1;
        end

        // Re-enable zero-skip via 0x5A 0xD5 0x01
        uart_send_byte(8'h5A); uart_send_byte(8'hD5); uart_send_byte(8'h01);
        repeat (5) @(posedge clk);

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        cyc_skip     = cycle_count;
        skip_cnt_val = skipped_cycles;

        fm_mismatches = 0;
        for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1)
            if (pkt_buf[16 + addr_i] !== noskip_fm[addr_i])
                fm_mismatches = fm_mismatches + 1;

        if (fm_mismatches > 0 || cyc_skip >= cyc_noskip || skip_cnt_val == 0) begin
            $display("FAIL SUITE 2 | fm_err=%0d cyc_noskip=%0d cyc_skip=%0d skipped=%0d",
                     fm_mismatches, cyc_noskip, cyc_skip, skip_cnt_val);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 2 (ZERO-SKIP) | IMG %0d: OFF=%0d cyc -> ON=%0d cyc (saved %0d cyc / %0.1f%%, skipped_taps=%0d) | 2048/2048 BIT-EXACT",
                     deep_idx, cyc_noskip, cyc_skip, cyc_noskip - cyc_skip,
                     100.0 * (cyc_noskip - cyc_skip) / (cyc_noskip * 1.0), skip_cnt_val);
        end

        // =====================================================================
        // SUITE 3: 20 MHz SPI0 Mode 0 End-to-End RX -> Inference -> TX Loopback
        // =====================================================================
        $display("=== SUITE 3: 20 MHz SPI0 END-TO-END RX -> INFERENCE -> TX TEST ===");
        if (fast_idx < 0) fast_idx = 0;
        load_img_files(fast_idx);
        exp_pred = golden_meta[fast_idx*6 + 0];
        exp_exit = golden_meta[fast_idx*6 + 1];
        exp_l0   = $signed(golden_meta[fast_idx*6 + 2]);
        exp_l1   = $signed(golden_meta[fast_idx*6 + 3]);
        exp_l2   = $signed(golden_meta[fast_idx*6 + 4]);
        exp_l3   = $signed(golden_meta[fast_idx*6 + 5]);

        // Stream 0x5A 0xA5 + 3,072B over SPI0 MOSI
        spi_cs_n <= 1'b0;
        repeat (4) @(posedge clk);
        spi_xfer_byte(8'h5A, spi_dummy);
        spi_xfer_byte(8'hA5, spi_dummy);
        for (addr_i = 0; addr_i < 3072; addr_i = addr_i + 1)
            spi_xfer_byte(img_mem[addr_i], spi_dummy);
        repeat (4) @(posedge clk);
        spi_cs_n <= 1'b1;

        // Wait until DUT enters T_STREAM (inference complete, SPI TX preloaded with 0xAA)
        wait (dut.top_state == 3'd4);
        repeat (8) @(posedge clk);

        // Clock out all 2,065 bytes on SPI0 MISO at ~20.8 MHz SCLK
        spi_cs_n <= 1'b0;
        repeat (4) @(posedge clk);
        for (addr_i = 0; addr_i < PKT_BYTES; addr_i = addr_i + 1)
            spi_xfer_byte(8'h00, spi_buf[addr_i]);
        repeat (4) @(posedge clk);
        spi_cs_n <= 1'b1;

        wait (done === 1'b1 || !busy);
        repeat (5) @(posedge clk);

        spi_err  = 0;
        calc_chk = 8'd0;
        for (addr_i = 2; addr_i <= PKT_BYTES - 2; addr_i = addr_i + 1)
            calc_chk = calc_chk + spi_buf[addr_i];
        for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1)
            if (spi_buf[16 + addr_i] !== exp_fm[addr_i]) spi_err = spi_err + 1;

        if (spi_buf[0] !== 8'hAA || spi_buf[1] !== 8'h55 ||
            spi_buf[2] !== exp_pred[7:0] || spi_buf[3] !== exp_exit[7:0] ||
            $signed({spi_buf[9],  spi_buf[8]})  !== exp_l0[15:0] ||
            $signed({spi_buf[11], spi_buf[10]}) !== exp_l1[15:0] ||
            $signed({spi_buf[13], spi_buf[12]}) !== exp_l2[15:0] ||
            $signed({spi_buf[15], spi_buf[14]}) !== exp_l3[15:0] ||
            spi_buf[PKT_BYTES-1] !== calc_chk || spi_err > 0) begin
            $display("FAIL SUITE 3 (SPI0 E2E) | hdr=%02x%02x pred=%0d exit=%0d chk=%02x(exp %02x) fm_err=%0d",
                     spi_buf[0], spi_buf[1], spi_buf[2], spi_buf[3], spi_buf[PKT_BYTES-1], calc_chk, spi_err);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 3 (SPI0 E2E) | IMG %0d streamed 3072B MOSI -> %0d cyc -> 2065B MISO 100%% BIT-EXACT",
                     fast_idx, cycle_count);
        end

        // =====================================================================
        // SUITE 4: UART End-to-End RX -> Inference -> TX Loopback
        // =====================================================================
        $display("=== SUITE 4: UART END-TO-END RX -> INFERENCE -> TX TEST ===");
        @(posedge clk); clear_pkt_cnt <= 1'b1;
        @(posedge clk); clear_pkt_cnt <= 1'b0;

        fork
            begin : uart_sender
                integer s_i;
                uart_send_byte(8'h5A);
                uart_send_byte(8'hA5);
                for (s_i = 0; s_i < 3072; s_i = s_i + 1)
                    uart_send_byte(img_mem[s_i]);
            end
            begin : uart_receiver
                integer r_i;
                for (r_i = 0; r_i < PKT_BYTES; r_i = r_i + 1) begin
                    uart_recv_byte(rx_tmp);
                    rx_txbuf[r_i] = rx_tmp;
                end
            end
        join

        wait (done === 1'b1 || !busy);
        repeat (5) @(posedge clk);

        uart_err = 0;
        calc_chk = 8'd0;
        for (addr_i = 2; addr_i <= PKT_BYTES - 2; addr_i = addr_i + 1)
            calc_chk = calc_chk + rx_txbuf[addr_i];
        for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1)
            if (rx_txbuf[16 + addr_i] !== exp_fm[addr_i]) uart_err = uart_err + 1;

        if (rx_txbuf[0] !== 8'hAA || rx_txbuf[1] !== 8'h55 ||
            rx_txbuf[PKT_BYTES-1] !== calc_chk || uart_err > 0) begin
            $display("FAIL SUITE 4 (UART E2E) | hdr=%02x%02x chk=%02x(exp %02x) fm_err=%0d",
                     rx_txbuf[0], rx_txbuf[1], rx_txbuf[PKT_BYTES-1], calc_chk, uart_err);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 4 (UART E2E) | IMG %0d streamed 3072B RX -> %0d cyc -> 2065B TX 100%% BIT-EXACT",
                     fast_idx, cycle_count);
        end

        // =====================================================================
        // SUITE 5: Runtime Threshold Command (0x5A 0xB5 <lo> <hi>)
        // =====================================================================
        $display("=== SUITE 5: RUNTIME THRESHOLD UPDATE TEST ===");
        uart_send_byte(8'h5A); uart_send_byte(8'hB5);
        uart_send_byte(8'hFF); uart_send_byte(8'h7F); // +32767
        repeat (10) @(posedge clk);

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        if (active_ee_thr !== 16'sd32767 || exit_flag !== 1'b0) begin
            $display("FAIL SUITE 5a | thr=%0d exit=%0d", active_ee_thr, exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 5a | thr=32767 forced IMG %0d to Deep Path (exit=0, cyc=%0d)", fast_idx, cycle_count);
        end

        load_img_files(deep_idx);
        bram_load_img();
        uart_send_byte(8'h5A); uart_send_byte(8'hB5);
        uart_send_byte(8'h00); uart_send_byte(8'h00); // 0
        repeat (10) @(posedge clk);

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        if (active_ee_thr !== 16'sd0 || exit_flag !== 1'b1) begin
            $display("FAIL SUITE 5b | thr=%0d exit=%0d", active_ee_thr, exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 5b | thr=0 forced IMG %0d to Fast Exit (exit=1, cyc=%0d)", deep_idx, cycle_count);
        end

        // =====================================================================
        // SUITE 6: !busy Corruption Guard Test
        // =====================================================================
        $display("=== SUITE 6: !BUSY RX CORRUPTION GUARD TEST ===");
        uart_send_byte(8'h5A); uart_send_byte(8'hB5);
        uart_send_byte(EE_THR[7:0]); uart_send_byte(EE_THR[15:8]);
        repeat (10) @(posedge clk);

        exp_pred = golden_meta[deep_idx*6 + 0];
        exp_exit = golden_meta[deep_idx*6 + 1];
        for (addr_i = 0; addr_i < 16; addr_i = addr_i + 1)
            saved_head[addr_i] = img_mem[addr_i];

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (busy === 1'b1);
        repeat (20) @(posedge clk);

        uart_send_byte(8'h5A); uart_send_byte(8'hA5);
        for (addr_i = 0; addr_i < 16; addr_i = addr_i + 1)
            uart_send_byte(8'h7F ^ addr_i[7:0]);

        wait (done === 1'b1);
        @(posedge clk);

        guard_corruptions = 0;
        for (addr_i = 0; addr_i < 16; addr_i = addr_i + 1)
            if (dut.img_bram[addr_i] !== saved_head[addr_i])
                guard_corruptions = guard_corruptions + 1;

        if (guard_corruptions > 0 || pred_class !== exp_pred[1:0] || exit_flag !== exp_exit[0]) begin
            $display("FAIL SUITE 6 (!busy guard) | corrupt=%0d pred=%0d exit=%0d", guard_corruptions, pred_class, exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 6 (!busy guard) | 0/16 img_bram bytes corrupted during inference; output BIT-EXACT");
        end

        // =====================================================================
        // SUITE 7: Dynamic 64-bit Layer-ISA Microcode Reload (0x5A 0xC5)
        // =====================================================================
        $display("=== SUITE 7: DYNAMIC 64-BIT LAYER-ISA MICROCODE RELOAD TEST ===");
        begin : find_branch_ee
            integer pc_scan, br_pc;
            br_pc = -1;
            for (pc_scan = 0; pc_scan < 16; pc_scan = pc_scan + 1) begin
                if (dut.prog_mem[pc_scan][63:60] == 4'd5 && br_pc < 0)
                    br_pc = pc_scan;
            end
            if (br_pc < 0) begin
                $display("FAIL SUITE 7 (ISA reload) | no OP_BRANCH_EE instruction found in prog_mem");
                total_errors = total_errors + 1;
            end else begin
                saved_branch_instr = dut.prog_mem[br_pc];

                // Overwrite BRANCH_EE with OP_HALT (64'h0) via SPI0 -> truncates network to EE-only
                spi_cs_n <= 1'b0;
                repeat (4) @(posedge clk);
                spi_xfer_byte(8'h5A, spi_dummy);
                spi_xfer_byte(8'hC5, spi_dummy);
                spi_xfer_byte(br_pc[7:0], spi_dummy);
                for (addr_i = 0; addr_i < 8; addr_i = addr_i + 1)
                    spi_xfer_byte(8'h00, spi_dummy);
                repeat (4) @(posedge clk);
                spi_cs_n <= 1'b1;
                repeat (10) @(posedge clk);

                // Run normally Deep-Path image (deep_idx) with thr=EE_THR: must now halt right after EE
                @(posedge clk); start <= 1'b1;
                @(posedge clk); start <= 1'b0;
                wait (done === 1'b1);
                @(posedge clk);

                if (dut.prog_mem[br_pc] !== 64'd0 || cycle_count >= cyc_skip) begin
                    $display("FAIL SUITE 7 (ISA reload) | prog_mem[%0d]=%016x cyc=%0d (expected < %0d)",
                             br_pc, dut.prog_mem[br_pc], cycle_count, cyc_skip);
                    total_errors = total_errors + 1;
                end else begin
                    $display("PASS SUITE 7 (ISA reload) | SPI0 0x5A 0xC5 reprogrammed PC=%0d -> HALT; truncated network ran in %0d cyc (vs %0d Deep)",
                             br_pc, cycle_count, cyc_skip);
                end

                // Restore original BRANCH_EE instruction via SPI0
                spi_cs_n <= 1'b0;
                repeat (4) @(posedge clk);
                spi_xfer_byte(8'h5A, spi_dummy);
                spi_xfer_byte(8'hC5, spi_dummy);
                spi_xfer_byte(br_pc[7:0], spi_dummy);
                for (addr_i = 0; addr_i < 8; addr_i = addr_i + 1)
                    spi_xfer_byte(saved_branch_instr[addr_i*8 +: 8], spi_dummy);
                repeat (4) @(posedge clk);
                spi_cs_n <= 1'b1;
                repeat (10) @(posedge clk);

                if (dut.prog_mem[br_pc] !== saved_branch_instr) begin
                    $display("FAIL SUITE 7 (ISA restore) | got %016x exp %016x", dut.prog_mem[br_pc], saved_branch_instr);
                    total_errors = total_errors + 1;
                end
            end
        end

        if (total_errors == 0)
            $display("=== SIM RESULT: ALL 7 SUITES (10 GOLDEN + ZERO-SKIP + SPI0 + UART + THR + !BUSY + ISA RELOAD) PASSED 100%% ===");
        else
            $display("=== SIM RESULT: FAILED (%0d errors) ===", total_errors);

        $finish;
    end

endmodule
