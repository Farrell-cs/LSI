`timescale 1ns / 1ps

module tb_early_exit_cnn;

    parameter integer NUM_IMAGES  = 10;
    parameter integer FM_BYTES    = 2048; // 8x8x32 unified CAM tensor
    parameter integer PKT_BYTES   = 2065; // 16B header + 2048B FM + 1B checksum
    parameter integer CLKS_PER_BIT = 4;

    parameter [4:0] SHIFT_CONV1 = 5'd7;
    parameter [4:0] SHIFT_CONV2 = 5'd6;
    parameter [4:0] SHIFT_CONV3 = 5'd8;
    parameter [4:0] SHIFT_CONV4 = 5'd6;
    parameter [4:0] SHIFT_CONV5 = 5'd8;
    parameter [4:0] SHIFT_CONV6 = 5'd9;
    parameter integer FC_SHIFT  = 5;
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

    wire        uart_tx;
    wire        pkt_valid;
    wire [7:0]  pkt_byte;
    wire        pkt_last;
    wire        busy;
    wire        done;
    wire [1:0]  pred_class;
    wire        exit_flag;
    wire [31:0] cycle_count;
    wire signed [15:0] logit0, logit1, logit2, logit3;
    wire signed [15:0] active_ee_thr;

    always #4 clk = ~clk; // 125 MHz simulation clock (8 ns period)

    early_exit_cnn_top #(
        .CLKS_PER_BIT   (CLKS_PER_BIT),
        .CONV_W_FILE    ("conv_weights.hex"),
        .CONV_B_FILE    ("conv_biases.hex"),
        .FC_EE_W_FILE   ("fc_ee_weights.hex"),
        .FC_EE_B_FILE   ("fc_ee_biases.hex"),
        .FC_DEEP_W_FILE ("fc_deep_weights.hex"),
        .FC_DEEP_B_FILE ("fc_deep_biases.hex"),
        .SHIFT_CONV1    (SHIFT_CONV1),
        .SHIFT_CONV2    (SHIFT_CONV2),
        .SHIFT_CONV3    (SHIFT_CONV3),
        .SHIFT_CONV4    (SHIFT_CONV4),
        .SHIFT_CONV5    (SHIFT_CONV5),
        .SHIFT_CONV6    (SHIFT_CONV6),
        .FC_SHIFT       (FC_SHIFT),
        .DEF_EE_THR     (EE_THR)
    ) dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (start),
        .ee_enable     (ee_enable),
        .ee_threshold  (ee_threshold),
        .img_wr_en     (img_wr_en),
        .img_wr_addr   (img_wr_addr),
        .img_wr_data   (img_wr_data),
        .uart_rx       (uart_rx),
        .uart_tx       (uart_tx),
        .pkt_valid     (pkt_valid),
        .pkt_byte      (pkt_byte),
        .pkt_last      (pkt_last),
        .busy          (busy),
        .done          (done),
        .pred_class    (pred_class),
        .exit_flag     (exit_flag),
        .cycle_count   (cycle_count),
        .logit0        (logit0),
        .logit1        (logit1),
        .logit2        (logit2),
        .logit3        (logit3),
        .active_ee_thr (active_ee_thr)
    );

    reg [7:0] img_mem  [0:3071];
    reg [7:0] exp_fm   [0:FM_BYTES-1];
    reg [7:0] pkt_buf  [0:PKT_BYTES-1];
    reg [7:0] rx_txbuf [0:PKT_BYTES-1];
    integer   pkt_cnt;

    // 6 words per image: pred, exit_flag, l0, l1, l2, l3 (32-bit hex)
    reg [31:0] golden_meta [0:59];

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

    // Bit-accurate UART TX helper (drives DUT uart_rx)
    task automatic uart_send_byte(input [7:0] data_b);
        integer b;
        begin
            // Start bit
            @(posedge clk);
            uart_rx <= 1'b0;
            repeat (CLKS_PER_BIT) @(posedge clk);
            // 8 data bits LSB-first
            for (b = 0; b < 8; b = b + 1) begin
                uart_rx <= data_b[b];
                repeat (CLKS_PER_BIT) @(posedge clk);
            end
            // Stop bit + 1-bit inter-byte guard
            uart_rx <= 1'b1;
            repeat (CLKS_PER_BIT + 1) @(posedge clk);
        end
    endtask

    // Bit-accurate UART RX helper (samples DUT uart_tx)
    task automatic uart_recv_byte(output [7:0] data_b);
        integer b;
        begin
            // Wait for falling edge (start bit)
            wait (uart_tx === 1'b0);
            // Move to middle of start bit
            repeat (CLKS_PER_BIT / 2) @(posedge clk);
            // Sample 8 data bits LSB-first
            for (b = 0; b < 8; b = b + 1) begin
                repeat (CLKS_PER_BIT) @(posedge clk);
                data_b[b] = uart_tx;
            end
            // Wait into stop bit
            repeat (CLKS_PER_BIT) @(posedge clk);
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

    integer img_i, addr_i, fm_mismatches, total_errors;
    integer exp_pred, exp_exit;
    integer exp_l0, exp_l1, exp_l2, exp_l3;
    integer fast_idx, deep_idx;
    integer ee_cycles, deep_cycles;
    integer uart_rx_mismatches, guard_corruptions;
    reg [7:0] calc_chk;
    reg [7:0] rx_byte_tmp;
    reg [7:0] saved_head [0:15];

    initial begin
        total_errors = 0;
        fast_idx     = -1;
        deep_idx     = -1;
        ee_cycles    = 0;
        deep_cycles  = 0;
        $readmemh("golden_meta.hex", golden_meta);

        rst_n = 1'b0;
        uart_rx = 1'b1;
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        // =====================================================================
        // SUITE 1: 10-Image Bit-Exact Golden Check (BRAM Load Interface)
        // =====================================================================
        $display("=== SUITE 1: 10-IMAGE BIT-EXACT GOLDEN VERIFICATION ===");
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

            for (addr_i = 0; addr_i < 3072; addr_i = addr_i + 1) begin
                @(posedge clk);
                img_wr_en   <= 1'b1;
                img_wr_addr <= addr_i[11:0];
                img_wr_data <= img_mem[addr_i];
            end
            @(posedge clk);
            img_wr_en <= 1'b0;

            @(posedge clk);
            start <= 1'b1;
            @(posedge clk);
            start <= 1'b0;

            wait (done === 1'b1);
            @(posedge clk);

            if (exit_flag) ee_cycles   = cycle_count;
            else           deep_cycles = cycle_count;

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
                $display("FAIL IMG %0d | pred=%0d(exp %0d) exit=%0d(exp %0d) cyc=%0d logits=%0d,%0d,%0d,%0d (exp %0d,%0d,%0d,%0d) pkt=%0d fm_err=%0d",
                         img_i, pred_class, exp_pred, exit_flag, exp_exit, cycle_count,
                         logit0, logit1, logit2, logit3, exp_l0, exp_l1, exp_l2, exp_l3,
                         pkt_cnt, fm_mismatches);
                total_errors = total_errors + 1;
            end else begin
                $display("PASS IMG %0d | pred=%0d exit=%0d cyc=%0d logits=%0d,%0d,%0d,%0d | FM %0d/%0d BIT-EXACT | PKT %0dB OK",
                         img_i, pred_class, exit_flag, cycle_count, logit0, logit1, logit2, logit3,
                         FM_BYTES, FM_BYTES, PKT_BYTES);
            end
        end

        if (ee_cycles > 0 && deep_cycles > 0) begin
            $display("CYCLE SUMMARY: Fast Exit = %0d cyc | Deep Path = %0d cyc | Speedup = %0.2fx",
                     ee_cycles, deep_cycles, (deep_cycles * 1.0) / (ee_cycles * 1.0));
        end

        // =====================================================================
        // SUITE 2: End-to-End UART RX (0x5A 0xA5 + 3072B) -> Inference -> UART TX
        // =====================================================================
        $display("=== SUITE 2: END-TO-END UART RX -> INFERENCE -> UART TX TEST ===");
        if (fast_idx < 0) fast_idx = 0;
        load_img_files(fast_idx);
        exp_pred = golden_meta[fast_idx*6 + 0];
        exp_exit = golden_meta[fast_idx*6 + 1];
        exp_l0   = $signed(golden_meta[fast_idx*6 + 2]);
        exp_l1   = $signed(golden_meta[fast_idx*6 + 3]);
        exp_l2   = $signed(golden_meta[fast_idx*6 + 4]);
        exp_l3   = $signed(golden_meta[fast_idx*6 + 5]);

        @(posedge clk);
        clear_pkt_cnt <= 1'b1;
        @(posedge clk);
        clear_pkt_cnt <= 1'b0;

        // Send 0x5A 0xA5 + 3,072 image bytes over uart_rx, then capture 2,065 bytes on uart_tx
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
                    uart_recv_byte(rx_byte_tmp);
                    rx_txbuf[r_i] = rx_byte_tmp;
                end
            end
        join

        wait (done === 1'b1 || !busy);
        repeat (5) @(posedge clk);

        uart_rx_mismatches = 0;
        calc_chk = 8'd0;
        for (addr_i = 2; addr_i <= PKT_BYTES - 2; addr_i = addr_i + 1)
            calc_chk = calc_chk + rx_txbuf[addr_i];

        for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1) begin
            if (rx_txbuf[16 + addr_i] !== exp_fm[addr_i])
                uart_rx_mismatches = uart_rx_mismatches + 1;
        end

        if (rx_txbuf[0] !== 8'hAA ||
            rx_txbuf[1] !== 8'h55 ||
            rx_txbuf[2] !== exp_pred[7:0] ||
            rx_txbuf[3] !== exp_exit[7:0] ||
            $signed({rx_txbuf[9],  rx_txbuf[8]})  !== exp_l0[15:0] ||
            $signed({rx_txbuf[11], rx_txbuf[10]}) !== exp_l1[15:0] ||
            $signed({rx_txbuf[13], rx_txbuf[12]}) !== exp_l2[15:0] ||
            $signed({rx_txbuf[15], rx_txbuf[14]}) !== exp_l3[15:0] ||
            rx_txbuf[PKT_BYTES-1] !== calc_chk ||
            uart_rx_mismatches > 0) begin
            $display("FAIL SUITE 2 (UART E2E) | hdr=%02x%02x pred=%0d exit=%0d chk=%02x(exp %02x) fm_err=%0d",
                     rx_txbuf[0], rx_txbuf[1], rx_txbuf[2], rx_txbuf[3],
                     rx_txbuf[PKT_BYTES-1], calc_chk, uart_rx_mismatches);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 2 (UART E2E) | IMG %0d streamed 3072B RX -> %0d cyc -> 2065B TX 100%% BIT-EXACT",
                     fast_idx, cycle_count);
        end

        // =====================================================================
        // SUITE 3: Runtime UART Threshold Command (0x5A 0xB5 <lo> <hi>)
        // =====================================================================
        $display("=== SUITE 3: RUNTIME UART THRESHOLD UPDATE TEST ===");
        // 3a. Set threshold = +32767 (0xFF 0x7F LE) -> force Fast-Exit image to take Deep Path
        uart_send_byte(8'h5A);
        uart_send_byte(8'hB5);
        uart_send_byte(8'hFF);
        uart_send_byte(8'h7F);
        repeat (10) @(posedge clk);

        if (active_ee_thr !== 16'sd32767) begin
            $display("FAIL SUITE 3a | active_ee_thr=%0d (exp 32767)", active_ee_thr);
            total_errors = total_errors + 1;
        end

        // Re-run fast_idx (already in img_bram from Suite 2)
        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);

        if (exit_flag !== 1'b0) begin
            $display("FAIL SUITE 3a | thr=32767 did not force Deep Path (exit_flag=%0d)", exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 3a | UART thr=32767 forced IMG %0d onto Deep Path (exit=0, cyc=%0d)",
                     fast_idx, cycle_count);
        end

        // 3b. Set threshold = 0 (0x00 0x00) -> force Deep-Path image to take Fast Exit
        if (deep_idx < 0) deep_idx = 0;
        load_img_files(deep_idx);
        for (addr_i = 0; addr_i < 3072; addr_i = addr_i + 1) begin
            @(posedge clk);
            img_wr_en   <= 1'b1;
            img_wr_addr <= addr_i[11:0];
            img_wr_data <= img_mem[addr_i];
        end
        @(posedge clk);
        img_wr_en <= 1'b0;

        uart_send_byte(8'h5A);
        uart_send_byte(8'hB5);
        uart_send_byte(8'h00);
        uart_send_byte(8'h00);
        repeat (10) @(posedge clk);

        if (active_ee_thr !== 16'sd0) begin
            $display("FAIL SUITE 3b | active_ee_thr=%0d (exp 0)", active_ee_thr);
            total_errors = total_errors + 1;
        end

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);

        if (exit_flag !== 1'b1) begin
            $display("FAIL SUITE 3b | thr=0 did not force Fast Exit (exit_flag=%0d)", exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 3b | UART thr=0 forced IMG %0d onto Fast Exit (exit=1, cyc=%0d)",
                     deep_idx, cycle_count);
        end

        // =====================================================================
        // SUITE 4: !busy Guard on UART RX Image Loader
        // =====================================================================
        $display("=== SUITE 4: !BUSY UART RX CORRUPTION GUARD TEST ===");
        // Restore default threshold via UART so deep_idx runs full Deep Path
        uart_send_byte(8'h5A);
        uart_send_byte(8'hB5);
        uart_send_byte(EE_THR[7:0]);
        uart_send_byte(EE_THR[15:8]);
        repeat (10) @(posedge clk);

        exp_pred = golden_meta[deep_idx*6 + 0];
        exp_exit = golden_meta[deep_idx*6 + 1];
        exp_l0   = $signed(golden_meta[deep_idx*6 + 2]);
        exp_l1   = $signed(golden_meta[deep_idx*6 + 3]);
        exp_l2   = $signed(golden_meta[deep_idx*6 + 4]);
        exp_l3   = $signed(golden_meta[deep_idx*6 + 5]);

        for (addr_i = 0; addr_i < 16; addr_i = addr_i + 1)
            saved_head[addr_i] = img_mem[addr_i];

        // Start inference on deep_idx and inject poison 0x5A 0xA5 + 16 bytes while busy=1
        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (busy === 1'b1);
        repeat (20) @(posedge clk);

        uart_send_byte(8'h5A);
        uart_send_byte(8'hA5);
        for (addr_i = 0; addr_i < 16; addr_i = addr_i + 1)
            uart_send_byte(8'h7F ^ addr_i[7:0]);

        wait (done === 1'b1);
        @(posedge clk);

        guard_corruptions = 0;
        for (addr_i = 0; addr_i < 16; addr_i = addr_i + 1) begin
            if (dut.img_bram[addr_i] !== saved_head[addr_i])
                guard_corruptions = guard_corruptions + 1;
        end

        if (guard_corruptions > 0 ||
            pred_class !== exp_pred[1:0] ||
            exit_flag  !== exp_exit[0]   ||
            logit0     !== exp_l0[15:0]  ||
            logit1     !== exp_l1[15:0]  ||
            logit2     !== exp_l2[15:0]  ||
            logit3     !== exp_l3[15:0]) begin
            $display("FAIL SUITE 4 (!busy guard) | corrupt=%0d pred=%0d(exp %0d) exit=%0d",
                     guard_corruptions, pred_class, exp_pred, exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 4 (!busy guard) | 0/16 img_bram bytes corrupted during active inference; output 100%% BIT-EXACT");
        end

        if (total_errors == 0)
            $display("=== SIM RESULT: ALL 4 SUITES (10 GOLDEN + UART E2E + RUNTIME THR + !BUSY GUARD) PASSED 100%% ===");
        else
            $display("=== SIM RESULT: FAILED (%0d errors) ===", total_errors);

        $finish;
    end

endmodule
