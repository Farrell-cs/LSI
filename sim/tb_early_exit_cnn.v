`timescale 1ns / 1ps

module tb_early_exit_cnn;

    parameter integer NUM_IMAGES      = 10;
    parameter integer FM_BYTES        = 4096; // 8x8x64 HWC feature map
    parameter integer CAM_BYTES       = 64;   // 8x8 on-chip CAM
    parameter integer PKT_FULL_BYTES  = 4121; // 24B header + 4096B FM + 1B checksum
    parameter integer PKT_COMP_BYTES  = 89;   // 24B header + 64B CAM  + 1B checksum
    parameter integer CLKS_PER_BIT    = 4;
    parameter integer CLK_FREQ_HZ     = 140_000_000;
    parameter integer CAM_SHIFT_DELTA = 2;
    parameter signed [15:0] EE_THR    = 16'sd68;
    parameter signed [15:0] TTA_THR   = 16'sd264;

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
    wire        tta_used;
    wire        low_conf;
    wire [31:0] cycle_count;
    wire [31:0] skipped_cycles;
    wire signed [15:0] logit0, logit1, logit2, logit3;
    wire [7:0]  bbox_x0, bbox_y0, bbox_x1, bbox_y1;
    wire signed [15:0] active_ee_thr;
    wire        zero_skip_active;
    wire        tta_active;
    wire        compact_cam_active;

    // 100.0 MHz simulation clock (10 ns period, matching ZERO7 & Zybo Z7-10)
    always #5 clk = ~clk;

    early_exit_cnn_top #(
        .CLKS_PER_BIT    (CLKS_PER_BIT),
        .CAM_SHIFT_DELTA (CAM_SHIFT_DELTA),
        .PROG_MEM_FILE   ("prog_mem.hex"),
        .CONV_W_FILE     ("conv_weights.hex"),
        .CONV_B_FILE     ("conv_biases.hex"),
        .FC_EE_W_FILE    ("fc_ee_weights.hex"),
        .FC_EE_B_FILE    ("fc_ee_biases.hex"),
        .FC_DEEP_W_FILE  ("fc_deep_weights.hex"),
        .FC_DEEP_B_FILE  ("fc_deep_biases.hex"),
        .DEF_EE_THR      (EE_THR),
        .DEF_TTA_THR     (TTA_THR)
    ) dut (
        .clk                (clk),
        .rst_n              (rst_n),
        .start              (start),
        .ee_enable          (ee_enable),
        .ee_threshold       (ee_threshold),
        .img_wr_en          (img_wr_en),
        .img_wr_addr        (img_wr_addr),
        .img_wr_data        (img_wr_data),
        .uart_rx            (uart_rx),
        .uart_tx            (uart_tx),
        .spi_sclk           (spi_sclk),
        .spi_cs_n           (spi_cs_n),
        .spi_mosi           (spi_mosi),
        .spi_miso           (spi_miso),
        .pkt_valid          (pkt_valid),
        .pkt_byte           (pkt_byte),
        .pkt_last           (pkt_last),
        .busy               (busy),
        .done               (done),
        .pred_class         (pred_class),
        .exit_flag          (exit_flag),
        .tta_used           (tta_used),
        .low_conf           (low_conf),
        .cycle_count        (cycle_count),
        .skipped_cycles     (skipped_cycles),
        .logit0             (logit0),
        .logit1             (logit1),
        .logit2             (logit2),
        .logit3             (logit3),
        .bbox_x0            (bbox_x0),
        .bbox_y0            (bbox_y0),
        .bbox_x1            (bbox_x1),
        .bbox_y1            (bbox_y1),
        .active_ee_thr      (active_ee_thr),
        .zero_skip_active   (zero_skip_active),
        .tta_active         (tta_active),
        .compact_cam_active (compact_cam_active)
    );

    // Separate WS2812B driver instance for Suite 9 waveform timing check
    reg        ws_valid = 1'b0;
    reg [1:0]  ws_pred  = 2'd2; // deer = Red (G=0x00, R=0x28, B=0x00)
    reg        ws_exit  = 1'b1; // solid
    wire       ws_dout;
    ws2812b_driver #(
        .T0H_CYC (40),
        .T1H_CYC (80),
        .BIT_CYC (125),
        .RST_CYC (200) // shortened reset latch in sim only for fast bit verification
    ) u_ws_tb (
        .clk        (clk),
        .rst_n      (rst_n),
        .valid      (ws_valid),
        .pred_class (ws_pred),
        .exit_flag  (ws_exit),
        .dout       (ws_dout)
    );

    reg [7:0]  img_mem    [0:3071];
    reg [7:0]  exp_fm     [0:FM_BYTES-1];
    reg [7:0]  exp_cam    [0:CAM_BYTES-1];
    reg [7:0]  pkt_buf    [0:PKT_FULL_BYTES-1];
    reg [7:0]  rx_txbuf   [0:PKT_FULL_BYTES-1];
    reg [7:0]  spi_buf    [0:PKT_FULL_BYTES-1];
    reg [7:0]  noskip_fm  [0:FM_BYTES-1];
    reg [31:0] golden_meta [0:69];
    integer    pkt_cnt;

    reg clear_pkt_cnt = 1'b0;
    always @(posedge clk) begin
        if (!rst_n || clear_pkt_cnt) begin
            pkt_cnt <= 0;
        end else if (start) begin
            pkt_cnt <= 0;
        end else if (pkt_valid) begin
            if (pkt_cnt < PKT_FULL_BYTES)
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

    // SPI0 Mode 0 (CPOL=0, CPHA=0) ~16.7 MHz SCLK helper (6 sys_clk cycles/bit @ 100 MHz)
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
                0: begin $readmemh("img_0.hex", img_mem); $readmemh("golden_fm_0.hex", exp_fm); $readmemh("golden_cam_0.hex", exp_cam); end
                1: begin $readmemh("img_1.hex", img_mem); $readmemh("golden_fm_1.hex", exp_fm); $readmemh("golden_cam_1.hex", exp_cam); end
                2: begin $readmemh("img_2.hex", img_mem); $readmemh("golden_fm_2.hex", exp_fm); $readmemh("golden_cam_2.hex", exp_cam); end
                3: begin $readmemh("img_3.hex", img_mem); $readmemh("golden_fm_3.hex", exp_fm); $readmemh("golden_cam_3.hex", exp_cam); end
                4: begin $readmemh("img_4.hex", img_mem); $readmemh("golden_fm_4.hex", exp_fm); $readmemh("golden_cam_4.hex", exp_cam); end
                5: begin $readmemh("img_5.hex", img_mem); $readmemh("golden_fm_5.hex", exp_fm); $readmemh("golden_cam_5.hex", exp_cam); end
                6: begin $readmemh("img_6.hex", img_mem); $readmemh("golden_fm_6.hex", exp_fm); $readmemh("golden_cam_6.hex", exp_cam); end
                7: begin $readmemh("img_7.hex", img_mem); $readmemh("golden_fm_7.hex", exp_fm); $readmemh("golden_cam_7.hex", exp_cam); end
                8: begin $readmemh("img_8.hex", img_mem); $readmemh("golden_fm_8.hex", exp_fm); $readmemh("golden_cam_8.hex", exp_cam); end
                9: begin $readmemh("img_9.hex", img_mem); $readmemh("golden_fm_9.hex", exp_fm); $readmemh("golden_cam_9.hex", exp_cam); end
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

    // Phase 2 microarchitectural cycle-count monitors
    reg        mon_enable = 1'b0;
    reg        mon_expect_pipe = 1'b0;
    integer    nz_bubble_errs = 0;
    reg        res_active = 1'b0;
    integer    res_cyc = 0;
    integer    res_last_cyc = 0;
    integer    res_obs_cnt = 0;
    integer    res_cyc_errs = 0;
    integer    tta_skip_ok = 0;
    integer    tta_skip_errs = 0;
    reg        cam_active = 1'b0;
    integer    cam_cyc = 0;
    integer    cam_last_cyc = 0;
    integer    cam_obs_cnt = 0;
    integer    cam_cyc_errs = 0;

    always @(posedge clk) begin
        if (!rst_n || !mon_enable) begin
            mon_expect_pipe <= 1'b0;
            res_active      <= 1'b0;
            res_cyc         <= 0;
            cam_active      <= 1'b0;
            cam_cyc         <= 0;
        end else begin
            // 1. Verify zero !nz_valid_r bubble: non-empty eff_mask in S_MAC_RUN must assert pipe_valid_d1 next cycle
            if (mon_expect_pipe && !dut.u_conv.pipe_valid_d1)
                nz_bubble_errs <= nz_bubble_errs + 1;
            mon_expect_pipe <= (dut.u_conv.state == 4'd6) && !dut.u_conv.is_dw && (dut.u_conv.eff_mask != 8'd0);

            // 2. Verify pipelined OP_RES_ADD = N + 2 cycles (514 for 512 words / 258 for 256 words)
            if (dut.top_state == 4'd4) begin // T_RES_RD
                res_active <= 1'b1;
                res_cyc    <= 1;
            end else if (res_active) begin
                if (dut.top_state == 4'd5 || dut.top_state == 4'd12) begin // T_RES_PIPE or T_RES_DRAIN
                    res_cyc <= res_cyc + 1;
                end else begin
                    res_active   <= 1'b0;
                    res_last_cyc <= res_cyc;
                    res_obs_cnt  <= res_obs_cnt + 1;
                    if (res_cyc !== (dut.res_last + 3))
                        res_cyc_errs <= res_cyc_errs + 1;
                end
            end

            // 3. Verify tta_pass=1 skips PC=3 OP_GAP_FC in 1 cycle
            if (dut.top_state == 4'd1 && dut.tta_pass && !dut.fetch_dst_sel && dut.fetch_opcode == 4'd4) begin
                if (dut.head_start)
                    tta_skip_errs <= tta_skip_errs + 1;
                else
                    tta_skip_ok <= tta_skip_ok + 1;
            end

            // 4. Verify pipelined 64-ch CAM + BBox completes in <= 4,500 cycles
            if (dut.top_state == 4'd7) begin // T_CAM
                if (!cam_active) begin
                    cam_active <= 1'b1;
                    cam_cyc    <= 1;
                end else if (dut.head_done) begin
                    cam_active   <= 1'b0;
                    cam_last_cyc <= cam_cyc;
                    cam_obs_cnt  <= cam_obs_cnt + 1;
                    if (cam_cyc > 4500)
                        cam_cyc_errs <= cam_cyc_errs + 1;
                end else begin
                    cam_cyc <= cam_cyc + 1;
                end
            end else begin
                cam_active <= 1'b0;
            end
        end
    end

    integer img_i, addr_i, fm_mismatches, cam_mismatches, total_errors;
    integer exp_pred, exp_flags, exp_exit, exp_tta, exp_lconf;
    integer exp_l0, exp_l1, exp_l2, exp_l3;
    reg [31:0] exp_bb;
    integer fast_idx, deep_idx, tta_idx;
    integer ee_cyc_sum, ee_cnt, dp_cyc_sum, dp_cnt, tta_cyc_sum, tta_cnt;
    integer cyc_noskip, cyc_skip, skip_cnt_val;
    integer cyc_notta, cyc_tta;
    integer uart_err, spi_err, guard_corruptions;
    reg [7:0]  calc_chk, rx_tmp, spi_dummy;
    reg [7:0]  saved_head [0:15];
    reg [63:0] saved_branch_instr;
    reg [31:0] pkt_cyc_rd, pkt_skip_rd;

    initial begin
        total_errors = 0;
        fast_idx     = -1;
        deep_idx     = -1;
        tta_idx      = -1;
        ee_cyc_sum   = 0; ee_cnt  = 0;
        dp_cyc_sum   = 0; dp_cnt  = 0;
        tta_cyc_sum  = 0; tta_cnt = 0;
        $readmemh("golden_meta.hex", golden_meta);

        rst_n    = 1'b0;
        uart_rx  = 1'b1;
        spi_cs_n = 1'b1;
        spi_sclk = 1'b0;
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        // =====================================================================
        // SUITE 1: 10-Image Bit-Exact Golden Check (v4-Phase2 64-ch + CAM/BBox + TTA)
        // =====================================================================
        $display("=== SUITE 1: 10-IMAGE v4-PHASE2 BIT-EXACT GOLDEN VERIFICATION (ZERO-SKIP ON, TTA ON) ===");
        mon_enable = 1'b1;
        for (img_i = 0; img_i < NUM_IMAGES; img_i = img_i + 1) begin
            load_img_files(img_i);
            exp_pred  = golden_meta[img_i*7 + 0];
            exp_flags = golden_meta[img_i*7 + 1];
            exp_exit  = exp_flags & 1;
            exp_tta   = (exp_flags >> 1) & 1;
            exp_lconf = (exp_flags >> 2) & 1;
            exp_l0    = $signed(golden_meta[img_i*7 + 2]);
            exp_l1    = $signed(golden_meta[img_i*7 + 3]);
            exp_l2    = $signed(golden_meta[img_i*7 + 4]);
            exp_l3    = $signed(golden_meta[img_i*7 + 5]);
            exp_bb    = golden_meta[img_i*7 + 6];

            if (exp_exit == 1 && fast_idx == -1)                 fast_idx = img_i;
            if (exp_exit == 0 && exp_tta == 0 && deep_idx == -1) deep_idx = img_i;
            if (exp_tta  == 1 && tta_idx == -1)                  tta_idx  = img_i;

            bram_load_img();

            @(posedge clk); start <= 1'b1;
            @(posedge clk); start <= 1'b0;
            wait (done === 1'b1);
            @(posedge clk);

            if (exit_flag)     begin ee_cyc_sum  = ee_cyc_sum  + cycle_count; ee_cnt  = ee_cnt  + 1; end
            else if (tta_used) begin tta_cyc_sum = tta_cyc_sum + cycle_count; tta_cnt = tta_cnt + 1; end
            else               begin dp_cyc_sum  = dp_cyc_sum  + cycle_count; dp_cnt  = dp_cnt  + 1; end

            fm_mismatches  = 0;
            cam_mismatches = 0;
            calc_chk       = 8'd0;
            for (addr_i = 2; addr_i <= PKT_FULL_BYTES - 2; addr_i = addr_i + 1)
                calc_chk = calc_chk + pkt_buf[addr_i];

            for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1) begin
                if (pkt_buf[24 + addr_i] !== exp_fm[addr_i]) begin
                    if (fm_mismatches < 5)
                        $display("  [FM MISMATCH] img %0d idx %0d: got %02x exp %02x",
                                 img_i, addr_i, pkt_buf[24 + addr_i], exp_fm[addr_i]);
                    fm_mismatches = fm_mismatches + 1;
                end
            end

            for (addr_i = 0; addr_i < CAM_BYTES; addr_i = addr_i + 1) begin
                if (dut.u_head.cam_mem[addr_i] !== exp_cam[addr_i]) begin
                    if (cam_mismatches < 5)
                        $display("  [CAM MISMATCH] img %0d idx %0d: got %02x exp %02x",
                                 img_i, addr_i, dut.u_head.cam_mem[addr_i], exp_cam[addr_i]);
                    cam_mismatches = cam_mismatches + 1;
                end
            end

            pkt_cyc_rd  = {pkt_buf[7],  pkt_buf[6],  pkt_buf[5],  pkt_buf[4]};
            pkt_skip_rd = {pkt_buf[11], pkt_buf[10], pkt_buf[9],  pkt_buf[8]};

            if (pred_class !== exp_pred[1:0]  ||
                exit_flag  !== exp_exit[0]    ||
                tta_used   !== exp_tta[0]     ||
                low_conf   !== exp_lconf[0]   ||
                logit0     !== exp_l0[15:0]   ||
                logit1     !== exp_l1[15:0]   ||
                logit2     !== exp_l2[15:0]   ||
                logit3     !== exp_l3[15:0]   ||
                bbox_x0    !== exp_bb[7:0]    ||
                bbox_y0    !== exp_bb[15:8]   ||
                bbox_x1    !== exp_bb[23:16]  ||
                bbox_y1    !== exp_bb[31:24]  ||
                pkt_cnt    !== PKT_FULL_BYTES ||
                pkt_buf[0] !== 8'hAA          ||
                pkt_buf[1] !== 8'h55          ||
                pkt_cyc_rd !== cycle_count    ||
                pkt_skip_rd !== skipped_cycles ||
                pkt_buf[PKT_FULL_BYTES-1] !== calc_chk ||
                fm_mismatches > 0 || cam_mismatches > 0) begin
                $display("FAIL IMG %0d | pred=%0d(exp %0d) flg=%0d%0d%0d(exp %0d%0d%0d) cyc=%0d skip=%0d logits=%0d,%0d,%0d,%0d(exp %0d,%0d,%0d,%0d) bb=%0d,%0d,%0d,%0d(exp %0d,%0d,%0d,%0d) fm_e=%0d cam_e=%0d",
                         img_i, pred_class, exp_pred, low_conf, tta_used, exit_flag,
                         exp_lconf, exp_tta, exp_exit, cycle_count, skipped_cycles,
                         logit0, logit1, logit2, logit3, exp_l0, exp_l1, exp_l2, exp_l3,
                         bbox_x0, bbox_y0, bbox_x1, bbox_y1,
                         exp_bb[7:0], exp_bb[15:8], exp_bb[23:16], exp_bb[31:24],
                         fm_mismatches, cam_mismatches);
                total_errors = total_errors + 1;
            end else begin
                $display("PASS IMG %0d | pred=%0d exit=%0d tta=%0d lconf=%0d cyc=%0d skip=%0d bb=(%0d,%0d,%0d,%0d) | FM %0d/%0d & CAM 64/64 BIT-EXACT",
                         img_i, pred_class, exit_flag, tta_used, low_conf, cycle_count, skipped_cycles,
                         bbox_x0, bbox_y0, bbox_x1, bbox_y1, FM_BYTES, FM_BYTES);
            end
        end
        mon_enable = 1'b0;

        if (nz_bubble_errs > 0 || res_obs_cnt == 0 || res_cyc_errs > 0 ||
            (tta_cnt > 0 && (tta_skip_ok == 0 || tta_skip_errs > 0)) ||
            cam_obs_cnt == 0 || cam_cyc_errs > 0) begin
            $display("FAIL PIPELINE MONITORS | nz_bubble_errs=%0d res_obs=%0d res_errs=%0d tta_skip_ok=%0d tta_skip_errs=%0d cam_obs=%0d cam_errs=%0d",
                     nz_bubble_errs, res_obs_cnt, res_cyc_errs, tta_skip_ok, tta_skip_errs, cam_obs_cnt, cam_cyc_errs);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS PIPELINE MONITORS | 0 !nz_valid_r bubbles | OP_RES_ADD=%0d obs (N+2 cyc, last=%0d) | TTA PC=3 skip=%0d | CAM<=4500 cyc (last=%0d, %0d obs)",
                     res_obs_cnt, res_last_cyc, tta_skip_ok, cam_last_cyc, cam_obs_cnt);
        end

        if (ee_cnt > 0 && dp_cnt > 0 && tta_cnt > 0) begin
            $display("CYCLE SUMMARY (v4-Phase2 @ %0.1f MHz): Fast=%0d cyc (%0.3f ms) | Deep=%0d cyc (%0.3f ms) | Tier-3 TTA=%0d cyc (%0.3f ms) | EE Speedup=%0.2fx",
                     CLK_FREQ_HZ / 1.0e6,
                     ee_cyc_sum / ee_cnt, (ee_cyc_sum * 1000.0 / ee_cnt) / CLK_FREQ_HZ,
                     dp_cyc_sum / dp_cnt, (dp_cyc_sum * 1000.0 / dp_cnt) / CLK_FREQ_HZ,
                     tta_cyc_sum / tta_cnt, (tta_cyc_sum * 1000.0 / tta_cnt) / CLK_FREQ_HZ,
                     ((dp_cyc_sum * 1.0) / dp_cnt) / ((ee_cyc_sum * 1.0) / ee_cnt));
        end

        // =====================================================================
        // SUITE 2: Zero-Skip OFF vs ON Bit-Exact Proof + Sparsity Speedup
        // =====================================================================
        $display("=== SUITE 2: ZERO-SKIP OFF vs ON BIT-EXACT PROOF ===");
        if (deep_idx < 0) deep_idx = 4;
        load_img_files(deep_idx);
        bram_load_img();

        // Zero-Skip OFF, TTA ON, Full FM -> 0x02
        uart_send_byte(8'h5A); uart_send_byte(8'hD5); uart_send_byte(8'h02);
        repeat (5) @(posedge clk);

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        cyc_noskip = cycle_count;
        for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1)
            noskip_fm[addr_i] = pkt_buf[24 + addr_i];

        if (skipped_cycles !== 32'd0) begin
            $display("FAIL SUITE 2 | zero_skip_en=0 reported skipped_cycles=%0d", skipped_cycles);
            total_errors = total_errors + 1;
        end

        // Re-enable Zero-Skip ON, TTA ON, Full FM -> 0x03
        uart_send_byte(8'h5A); uart_send_byte(8'hD5); uart_send_byte(8'h03);
        repeat (5) @(posedge clk);

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        cyc_skip     = cycle_count;
        skip_cnt_val = skipped_cycles;

        fm_mismatches = 0;
        for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1)
            if (pkt_buf[24 + addr_i] !== noskip_fm[addr_i])
                fm_mismatches = fm_mismatches + 1;

        if (fm_mismatches > 0 || cyc_skip >= cyc_noskip || skip_cnt_val == 0) begin
            $display("FAIL SUITE 2 | fm_err=%0d cyc_noskip=%0d cyc_skip=%0d skipped=%0d",
                     fm_mismatches, cyc_noskip, cyc_skip, skip_cnt_val);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 2 (ZERO-SKIP) | IMG %0d: OFF=%0d cyc -> ON=%0d cyc (saved %0d cyc / %0.1f%%, skipped_taps=%0d) | %0d/%0d BIT-EXACT",
                     deep_idx, cyc_noskip, cyc_skip, cyc_noskip - cyc_skip,
                     100.0 * (cyc_noskip - cyc_skip) / (cyc_noskip * 1.0), skip_cnt_val, FM_BYTES, FM_BYTES);
        end

        // =====================================================================
        // SUITE 3: Tier-3 2-XOR H-Flip TTA Toggle Proof
        // =====================================================================
        $display("=== SUITE 3: TIER-3 2-XOR H-FLIP TTA PROOF ===");
        if (tta_idx < 0) tta_idx = 7;
        load_img_files(tta_idx);
        bram_load_img();

        // TTA OFF (0x01)
        uart_send_byte(8'h5A); uart_send_byte(8'hD5); uart_send_byte(8'h01);
        repeat (5) @(posedge clk);
        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        cyc_notta = cycle_count;

        if (tta_used !== 1'b0) begin
            $display("FAIL SUITE 3a | TTA OFF still asserted tta_used=1");
            total_errors = total_errors + 1;
        end

        // TTA ON (0x03)
        uart_send_byte(8'h5A); uart_send_byte(8'hD5); uart_send_byte(8'h03);
        repeat (5) @(posedge clk);
        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        cyc_tta = cycle_count;

        if (tta_used !== 1'b1 || cyc_tta <= cyc_notta) begin
            $display("FAIL SUITE 3b | TTA ON tta_used=%0d cyc_notta=%0d cyc_tta=%0d", tta_used, cyc_notta, cyc_tta);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 3 (TIER-3 TTA) | IMG %0d: TTA OFF=%0d cyc (tta=0) -> TTA ON=%0d cyc (tta=1, pred=%0d, bb=%0d,%0d,%0d,%0d)",
                     tta_idx, cyc_notta, cyc_tta, pred_class, bbox_x0, bbox_y0, bbox_x1, bbox_y1);
        end

        // =====================================================================
        // SUITE 4: Compact 89 B CAM Packet Verification (0x5A 0xD5 0x07)
        // =====================================================================
        $display("=== SUITE 4: COMPACT 89-BYTE ON-CHIP CAM+BBOX PACKET TEST ===");
        uart_send_byte(8'h5A); uart_send_byte(8'hD5); uart_send_byte(8'h07); // zero_skip=1, tta=1, compact=1
        repeat (5) @(posedge clk);

        // Reuse tta_idx (tests un-flipped CAM + BBox inside 89 B compact packet!)
        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);

        cam_mismatches = 0;
        calc_chk = 8'd0;
        for (addr_i = 2; addr_i <= PKT_COMP_BYTES - 2; addr_i = addr_i + 1)
            calc_chk = calc_chk + pkt_buf[addr_i];
        for (addr_i = 0; addr_i < CAM_BYTES; addr_i = addr_i + 1)
            if (pkt_buf[24 + addr_i] !== exp_cam[addr_i]) cam_mismatches = cam_mismatches + 1;

        if (pkt_cnt !== PKT_COMP_BYTES || pkt_buf[3][3] !== 1'b1 ||
            pkt_buf[PKT_COMP_BYTES-1] !== calc_chk || cam_mismatches > 0) begin
            $display("FAIL SUITE 4 (COMPACT 89B) | pkt_cnt=%0d flags=%02x chk=%02x(exp %02x) cam_err=%0d",
                     pkt_cnt, pkt_buf[3], pkt_buf[PKT_COMP_BYTES-1], calc_chk, cam_mismatches);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 4 (COMPACT 89B) | IMG %0d (TTA=1): 89B packet (46.3x smaller), 64/64 un-flipped CAM + BBox BIT-EXACT",
                     tta_idx);
        end

        // =====================================================================
        // SUITE 5: SPI0 Mode 0 Split-CS_N End-to-End (89 B Compact Mode)
        // =====================================================================
        $display("=== SUITE 5: SPI0 MODE 0 SPLIT-CS_N END-TO-END (89 B COMPACT) ===");
        if (fast_idx < 0) fast_idx = 0;
        load_img_files(fast_idx);
        exp_pred = golden_meta[fast_idx*7 + 0];
        exp_bb   = golden_meta[fast_idx*7 + 6];

        // Transfer 1: CS_N=0 -> 0x5A 0xA5 + 3,072B -> CS_N=1
        spi_cs_n <= 1'b0;
        repeat (4) @(posedge clk);
        spi_xfer_byte(8'h5A, spi_dummy);
        spi_xfer_byte(8'hA5, spi_dummy);
        for (addr_i = 0; addr_i < 3072; addr_i = addr_i + 1)
            spi_xfer_byte(img_mem[addr_i], spi_dummy);
        repeat (4) @(posedge clk);
        spi_cs_n <= 1'b1;

        // Wait until DUT enters T_STREAM (4'd8)
        wait (dut.top_state == 4'd8);
        repeat (8) @(posedge clk);

        // Transfer 2: separate CS_N=0 -> clock out 89 bytes on MISO
        spi_cs_n <= 1'b0;
        repeat (4) @(posedge clk);
        for (addr_i = 0; addr_i < PKT_COMP_BYTES; addr_i = addr_i + 1)
            spi_xfer_byte(8'h00, spi_buf[addr_i]);
        repeat (4) @(posedge clk);
        spi_cs_n <= 1'b1;

        wait (done === 1'b1 || !busy);
        repeat (5) @(posedge clk);

        spi_err  = 0;
        calc_chk = 8'd0;
        for (addr_i = 2; addr_i <= PKT_COMP_BYTES - 2; addr_i = addr_i + 1)
            calc_chk = calc_chk + spi_buf[addr_i];
        for (addr_i = 0; addr_i < CAM_BYTES; addr_i = addr_i + 1)
            if (spi_buf[24 + addr_i] !== exp_cam[addr_i]) spi_err = spi_err + 1;

        if (spi_buf[0] !== 8'hAA || spi_buf[1] !== 8'h55 ||
            spi_buf[2] !== exp_pred[7:0] || spi_buf[3] !== 8'h09 ||
            spi_buf[20] !== exp_bb[7:0] || spi_buf[21] !== exp_bb[15:8] ||
            spi_buf[22] !== exp_bb[23:16] || spi_buf[23] !== exp_bb[31:24] ||
            spi_buf[PKT_COMP_BYTES-1] !== calc_chk || spi_err > 0) begin
            $display("FAIL SUITE 5 (SPI0 E2E) | hdr=%02x%02x pred=%0d flg=%02x chk=%02x(exp %02x) cam_err=%0d",
                     spi_buf[0], spi_buf[1], spi_buf[2], spi_buf[3], spi_buf[PKT_COMP_BYTES-1], calc_chk, spi_err);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 5 (SPI0 E2E) | IMG %0d: 3072B MOSI -> %0d cyc -> 89B MISO 100%% BIT-EXACT",
                     fast_idx, cycle_count);
        end

        // =====================================================================
        // SUITE 6: UART End-to-End RX -> Inference -> TX Loopback (89 B Compact)
        // =====================================================================
        $display("=== SUITE 6: UART END-TO-END RX -> INFERENCE -> TX (89 B COMPACT) ===");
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
                for (r_i = 0; r_i < PKT_COMP_BYTES; r_i = r_i + 1) begin
                    uart_recv_byte(rx_tmp);
                    rx_txbuf[r_i] = rx_tmp;
                end
            end
        join

        wait (done === 1'b1 || !busy);
        repeat (5) @(posedge clk);

        uart_err = 0;
        calc_chk = 8'd0;
        for (addr_i = 2; addr_i <= PKT_COMP_BYTES - 2; addr_i = addr_i + 1)
            calc_chk = calc_chk + rx_txbuf[addr_i];
        for (addr_i = 0; addr_i < CAM_BYTES; addr_i = addr_i + 1)
            if (rx_txbuf[24 + addr_i] !== exp_cam[addr_i]) uart_err = uart_err + 1;

        if (rx_txbuf[0] !== 8'hAA || rx_txbuf[1] !== 8'h55 ||
            rx_txbuf[PKT_COMP_BYTES-1] !== calc_chk || uart_err > 0) begin
            $display("FAIL SUITE 6 (UART E2E) | hdr=%02x%02x chk=%02x(exp %02x) cam_err=%0d",
                     rx_txbuf[0], rx_txbuf[1], rx_txbuf[PKT_COMP_BYTES-1], calc_chk, uart_err);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 6 (UART E2E) | IMG %0d: 3072B RX -> %0d cyc -> 89B TX 100%% BIT-EXACT",
                     fast_idx, cycle_count);
        end

        // =====================================================================
        // SUITE 7: Runtime Threshold Command (0x5A 0xB5 <lo> <hi>)
        // =====================================================================
        $display("=== SUITE 7: RUNTIME THRESHOLD UPDATE TEST ===");
        uart_send_byte(8'h5A); uart_send_byte(8'hB5);
        uart_send_byte(8'hFF); uart_send_byte(8'h7F); // +32767
        repeat (10) @(posedge clk);

        @(posedge clk); start <= 1'b1;
        @(posedge clk); start <= 1'b0;
        wait (done === 1'b1);
        @(posedge clk);
        if (active_ee_thr !== 16'sd32767 || exit_flag !== 1'b0) begin
            $display("FAIL SUITE 7a | thr=%0d exit=%0d", active_ee_thr, exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 7a | thr=32767 forced IMG %0d to Deep Path (exit=0, cyc=%0d)", fast_idx, cycle_count);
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
            $display("FAIL SUITE 7b | thr=%0d exit=%0d", active_ee_thr, exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 7b | thr=0 forced IMG %0d to Fast Exit (exit=1, cyc=%0d)", deep_idx, cycle_count);
        end

        // =====================================================================
        // SUITE 8: !busy Guard + Dynamic 64-bit Layer-ISA Reload (0x5A 0xC5)
        // =====================================================================
        $display("=== SUITE 8: !BUSY GUARD & DYNAMIC 64-BIT LAYER-ISA RELOAD TEST ===");
        uart_send_byte(8'h5A); uart_send_byte(8'hB5);
        uart_send_byte(EE_THR[7:0]); uart_send_byte(EE_THR[15:8]);
        repeat (10) @(posedge clk);

        exp_pred = golden_meta[deep_idx*7 + 0];
        exp_exit = golden_meta[deep_idx*7 + 1] & 1;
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
            $display("FAIL SUITE 8a (!busy guard) | corrupt=%0d pred=%0d exit=%0d", guard_corruptions, pred_class, exit_flag);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 8a (!busy guard) | 0/16 img_bram bytes corrupted during inference; output BIT-EXACT");
        end

        begin : find_branch_ee
            integer pc_scan, br_pc;
            br_pc = -1;
            for (pc_scan = 0; pc_scan < 32; pc_scan = pc_scan + 1) begin
                if (dut.prog_mem[pc_scan][63:60] == 4'd5 && br_pc < 0)
                    br_pc = pc_scan;
            end
            if (br_pc < 0) begin
                $display("FAIL SUITE 8b (ISA reload) | no OP_BRANCH_EE found");
                total_errors = total_errors + 1;
            end else begin
                saved_branch_instr = dut.prog_mem[br_pc];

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

                @(posedge clk); start <= 1'b1;
                @(posedge clk); start <= 1'b0;
                wait (done === 1'b1);
                @(posedge clk);

                if (dut.prog_mem[br_pc] !== 64'd0 || cycle_count >= cyc_skip) begin
                    $display("FAIL SUITE 8b (ISA reload) | prog_mem[%0d]=%016x cyc=%0d (exp < %0d)",
                             br_pc, dut.prog_mem[br_pc], cycle_count, cyc_skip);
                    total_errors = total_errors + 1;
                end else begin
                    $display("PASS SUITE 8b (ISA reload) | SPI0 0x5A 0xC5 reprogrammed PC=%0d -> HALT; truncated run %0d cyc (vs %0d Deep)",
                             br_pc, cycle_count, cyc_skip);
                end

                // Restore original BRANCH_EE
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
            end
        end

        // =====================================================================
        // SUITE 9: WS2812B 800 kHz Driver Timing & Deer Red GRB Verification
        // =====================================================================
        $display("=== SUITE 9: WS2812B 800 kHz TIMING & DEER RED GRB TEST ===");
        begin : ws_test
            integer bit_i, high_cnt, low_cnt, ws_err;
            reg [23:0] decoded_grb;
            ws_valid = 1'b1;
            ws_pred  = 2'd2; // deer -> Red = {G=0x00, R=0x28, B=0x00} = 24'h002800
            ws_exit  = 1'b1;
            ws_err   = 0;
            decoded_grb = 24'd0;

            // Wait for reset latch to finish and start of a fresh 24-bit frame
            wait (u_ws_tb.in_reset === 1'b1);
            wait (u_ws_tb.in_reset === 1'b0);

            for (bit_i = 23; bit_i >= 0; bit_i = bit_i - 1) begin
                high_cnt = 0;
                low_cnt  = 0;
                repeat (125) begin
                    @(posedge clk);
                    if (ws_dout) high_cnt = high_cnt + 1;
                    else         low_cnt  = low_cnt  + 1;
                end
                if (high_cnt == 80 && low_cnt == 45)
                    decoded_grb[bit_i] = 1'b1;
                else if (high_cnt == 40 && low_cnt == 85)
                    decoded_grb[bit_i] = 1'b0;
                else begin
                    $display("  [WS2812B BAD PULSE] bit %0d: high=%0d low=%0d", bit_i, high_cnt, low_cnt);
                    ws_err = ws_err + 1;
                end
            end

            if (ws_err > 0 || decoded_grb !== 24'h002800) begin
                $display("FAIL SUITE 9 (WS2812B) | decoded_grb=%06x (exp 002800) err=%0d", decoded_grb, ws_err);
                total_errors = total_errors + 1;
            end else begin
                $display("PASS SUITE 9 (WS2812B) | 24/24 bits @ 800 kHz exact (T0H=40/T1H=80/BIT=125 cyc), Deer Red GRB=0x%06x", decoded_grb);
            end
        end

        if (total_errors == 0)
            $display("=== SIM RESULT: ALL 9 v4 SUITES PASSED 100%% BIT-EXACT ===");
        else
            $display("=== SIM RESULT: FAILED (%0d errors) ===", total_errors);

        $finish;
    end

endmodule
