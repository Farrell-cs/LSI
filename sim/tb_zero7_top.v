`timescale 1ns / 1ps

// Board-level acceptance testbench for Gigafirm ZERO7 top-level (zero7_top).
// Drives 20 MHz clk_20m -> MMCME2_BASE (140 MHz sys_clk), CLKS_PER_BIT = 1215 (115,200 bps).
// Covers 6 suites:
//   1. Deselected spi_miso === 1'bz whenever spi_cs_n === 1'b1
//   2. True 20 MHz SPI0 Mode 0 Compact 89 B (Fast Exit IMG) end-to-end + data_ready
//   3. True 20 MHz SPI0 Mode 0 Full 4,121 B (Deep IMG) end-to-end (zero Bit-7 corruption)
//   4. CS_N abort recovery (truncated 0x5A 0xA5 TX + short Transfer-2 RX -> data_ready=0)
//   5. WS2812B-V5 timing (T0H=300ns, T1H=650ns, BIT=1250ns, RST>=280us) & low_conf LED gate
//   6. Real CLKS_PER_BIT = 1215 (115,200 bps) UART inference on zero7_top
module tb_zero7_top;

    parameter integer FM_BYTES         = 4096;
    parameter integer CAM_BYTES        = 64;
    parameter integer PKT_FULL_BYTES   = 4121;
    parameter integer PKT_COMP_BYTES   = 89;
    parameter integer CLK_FREQ_HZ      = 140_000_000;
    parameter real    CLKFBOUT_MULT_F  = 56.0;
    parameter real    CLKOUT0_DIVIDE_F = 8.0;
    parameter integer CLKS_PER_BIT     = CLK_FREQ_HZ / 115200;
    parameter integer CAM_SHIFT_DELTA  = 2;
    parameter signed [15:0] EE_THR     = 16'sd68;
    parameter signed [15:0] TTA_THR    = 16'sd264;

    reg        clk_20m   = 1'b0;
    reg        rst_btn_n = 1'b0;
    reg        ee_enable = 1'b1;

    reg        spi_sclk  = 1'b0;
    reg        spi_cs_n  = 1'b1;
    reg        spi_mosi  = 1'b0;
    wire       spi_miso;

    reg        uart_rx   = 1'b1;
    wire       uart_tx;
    wire       data_ready;
    wire [1:0] led_pred;
    wire       led_exit;
    wire       led_rgb;

    // 20.0 MHz ZERO7 crystal (pin B13)
    always #25 clk_20m = ~clk_20m;

    zero7_top #(
        .CLK_FREQ_HZ      (CLK_FREQ_HZ),
        .CLKFBOUT_MULT_F  (CLKFBOUT_MULT_F),
        .CLKOUT0_DIVIDE_F (CLKOUT0_DIVIDE_F),
        .CLKS_PER_BIT     (CLKS_PER_BIT),
        .CAM_SHIFT_DELTA  (CAM_SHIFT_DELTA),
        .DEF_EE_THR       (EE_THR),
        .DEF_TTA_THR      (TTA_THR),
        .RST_ACTIVE_LOW   (1)
    ) dut (
        .clk_20m    (clk_20m),
        .rst_btn_n  (rst_btn_n),
        .ee_enable  (ee_enable),
        .spi_sclk   (spi_sclk),
        .spi_cs_n   (spi_cs_n),
        .spi_mosi   (spi_mosi),
        .spi_miso   (spi_miso),
        .uart_rx    (uart_rx),
        .uart_tx    (uart_tx),
        .data_ready (data_ready),
        .led_pred   (led_pred),
        .led_exit   (led_exit),
        .led_rgb    (led_rgb)
    );

    // VCD-visible monitor wires for internal MMCM/CNN/SPI signals (single $dumpvars scope)
    wire        sys_clk        = dut.sys_clk;
    wire        rst_n_sync     = dut.rst_n_sync;
    wire [3:0]  u_cnn_top_state = dut.u_cnn.top_state;
    wire        u_cnn_busy     = dut.u_cnn.busy;
    wire        u_cnn_done     = dut.u_cnn.done;
    wire [31:0] u_cnn_cyc_cnt  = dut.u_cnn.cycle_count;
    wire        spi_tx_next    = dut.u_cnn.u_spi_slave.tx_next;
    wire [2:0]  spi_bit_cnt    = dut.u_cnn.u_spi_slave.bit_cnt;
    wire [7:0]  spi_tx_shift   = dut.u_cnn.u_spi_slave.tx_shift;

    reg [7:0]  img_mem     [0:3071];
    reg [7:0]  exp_fm      [0:FM_BYTES-1];
    reg [7:0]  exp_cam     [0:CAM_BYTES-1];
    reg [7:0]  spi_buf     [0:PKT_FULL_BYTES-1];
    reg [7:0]  uart_buf    [0:PKT_COMP_BYTES-1];
    reg [31:0] golden_meta [0:69];

    integer total_errors;
    integer addr_i, mismatch_cnt, scan_i;
    integer fast_idx, deep_idx, lconf_idx;
    integer exp_pred, exp_flags, exp_l0, exp_l1, exp_l2, exp_l3;
    reg [31:0] exp_bb;
    reg [7:0]  calc_chk, spi_dummy, rx_tmp;
    reg [31:0] pkt_cyc, pkt_skip;
    reg signed [15:0] pkt_l0, pkt_l1, pkt_l2, pkt_l3;
    integer timed_out;

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------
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
                default: begin $readmemh("img_0.hex", img_mem); $readmemh("golden_fm_0.hex", exp_fm); $readmemh("golden_cam_0.hex", exp_cam); end
            endcase
            exp_pred  = golden_meta[idx_i*7 + 0];
            exp_flags = golden_meta[idx_i*7 + 1];
            exp_l0    = $signed(golden_meta[idx_i*7 + 2]);
            exp_l1    = $signed(golden_meta[idx_i*7 + 3]);
            exp_l2    = $signed(golden_meta[idx_i*7 + 4]);
            exp_l3    = $signed(golden_meta[idx_i*7 + 5]);
            exp_bb    = golden_meta[idx_i*7 + 6];
        end
    endtask

    function [23:0] class_to_grb;
        input [1:0] cls;
        begin
            case (cls)
                2'd0:    class_to_grb = 24'h180018; // cat: cyan
                2'd1:    class_to_grb = 24'h000020; // dog: blue
                2'd2:    class_to_grb = 24'h002800; // deer: red
                default: class_to_grb = 24'h142400; // horse: amber
            endcase
        end
    endfunction

    task automatic check_miso_hiz(input integer suite_id);
        begin
            #2;
            if (spi_cs_n !== 1'b1 || spi_miso !== 1'bz) begin
                $display("FAIL SUITE %0d (MISO Hi-Z) | cs_n=%b miso=%b (expected z) at %0t ns",
                         suite_id, spi_cs_n, spi_miso, $realtime);
                total_errors = total_errors + 1;
            end
        end
    endtask

    // True 20.0 MHz SPI0 Mode 0 (CPOL=0, CPHA=0): 25 ns low + 25 ns high = 50 ns
    task automatic spi20_xfer_byte(input [7:0] tx_b, output [7:0] rx_b);
        integer b;
        begin
            for (b = 7; b >= 0; b = b - 1) begin
                spi_mosi = tx_b[b];
                #25;
                spi_sclk = 1'b1;
                rx_b[b]  = spi_miso;
                #25;
                spi_sclk = 1'b0;
            end
        end
    endtask

    task automatic spi20_begin;
        begin
            spi_sclk = 1'b0;
            spi_cs_n = 1'b0;
            #30; // >= 3 sys_clk cycles for 2-FF cs_sync + cs_fall before first SCLK edge
        end
    endtask

    task automatic spi20_end(input integer suite_id);
        begin
            #30; // >= 3 sys_clk cycles so last sclk_rise completes while cs_active=1
            spi_cs_n = 1'b1;
            #30;
            check_miso_hiz(suite_id);
        end
    endtask

    task automatic spi20_send_cfg(input [7:0] flags_b, input integer suite_id);
        begin
            spi20_begin();
            spi20_xfer_byte(8'h5A, spi_dummy);
            spi20_xfer_byte(8'hD5, spi_dummy);
            spi20_xfer_byte(flags_b, spi_dummy);
            spi20_end(suite_id);
        end
    endtask

    task automatic spi20_send_image(input integer suite_id);
        integer a;
        begin
            spi20_begin();
            spi20_xfer_byte(8'h5A, spi_dummy);
            spi20_xfer_byte(8'hA5, spi_dummy);
            for (a = 0; a < 3072; a = a + 1)
                spi20_xfer_byte(img_mem[a], spi_dummy);
            spi20_end(suite_id);
        end
    endtask

    task automatic wait_data_ready_level(input reg target_val, input integer max_cyc, output integer did_timeout);
        integer c;
        begin
            did_timeout = 1;
            for (c = 0; c < max_cyc; c = c + 1) begin
                if (data_ready === target_val) begin
                    did_timeout = 0;
                    c = max_cyc;
                end else begin
                    @(posedge dut.sys_clk);
                end
            end
        end
    endtask

    task automatic spi20_read_packet(input integer n_bytes, input integer suite_id);
        integer a;
        begin
            spi20_begin();
            for (a = 0; a < n_bytes; a = a + 1)
                spi20_xfer_byte(8'h00, spi_buf[a]);
            spi20_end(suite_id);
        end
    endtask

    task automatic uart868_send_byte(input [7:0] data_b);
        integer b;
        begin
            @(posedge dut.sys_clk);
            uart_rx <= 1'b0;
            repeat (CLKS_PER_BIT) @(posedge dut.sys_clk);
            for (b = 0; b < 8; b = b + 1) begin
                uart_rx <= data_b[b];
                repeat (CLKS_PER_BIT) @(posedge dut.sys_clk);
            end
            uart_rx <= 1'b1;
            repeat (CLKS_PER_BIT + 2) @(posedge dut.sys_clk);
        end
    endtask

    task automatic uart868_recv_byte(output [7:0] data_b);
        integer b;
        begin
            wait (uart_tx === 1'b0);
            repeat (CLKS_PER_BIT / 2) @(posedge dut.sys_clk);
            for (b = 0; b < 8; b = b + 1) begin
                repeat (CLKS_PER_BIT) @(posedge dut.sys_clk);
                data_b[b] = uart_tx;
            end
            repeat (CLKS_PER_BIT) @(posedge dut.sys_clk);
        end
    endtask

    // Black-box WS2812B-V5 frame capture directly from led_rgb pin
    task automatic capture_ws2812b_frame(
        input  integer measure_reset,
        output [23:0]  grb_out,
        output real    rst_ns_out,
        output integer err_cnt_out
    );
        integer bit_i, frame_done;
        real t_rise, t_fall, t_high, t_bit, t_gap_start, t_gap;
        begin
            grb_out     = 24'd0;
            rst_ns_out  = 0.0;
            err_cnt_out = 0;

            // Synchronize to an active high pulse so t_gap_start always begins at a real negedge
            if (led_rgb !== 1'b1)
                @(posedge led_rgb);

            // Find a >= 280 us reset idle period on led_rgb without touching internal signals
            frame_done = 0;
            while (!frame_done) begin
                @(negedge led_rgb);
                t_gap_start = $realtime;
                @(posedge led_rgb);
                t_gap = $realtime - t_gap_start;
                if (t_gap >= 280000.0) begin
                    rst_ns_out = t_gap;
                    frame_done = 1;
                end else if (measure_reset && t_gap > 5000.0) begin
                    rst_ns_out = t_gap;
                    err_cnt_out = err_cnt_out + 1;
                    $display("  [WS2812B SHORT RESET] gap=%0.1f ns (< 280000 ns)", t_gap);
                    frame_done = 1;
                end
            end

            // Currently at posedge led_rgb of bit 23
            t_rise = $realtime;
            for (bit_i = 23; bit_i >= 0; bit_i = bit_i - 1) begin
                @(negedge led_rgb);
                t_fall = $realtime;
                t_high = t_fall - t_rise;

                if (bit_i > 0) begin
                    @(posedge led_rgb);
                    t_bit  = $realtime - t_rise;
                    t_rise = $realtime;
                    if (t_bit < 1230.0 || t_bit > 1270.0) begin
                        $display("  [WS2812B BAD PERIOD] bit %0d: bit_t=%0.1f ns (exp 1250 +- 20 ns)", bit_i, t_bit);
                        err_cnt_out = err_cnt_out + 1;
                    end
                end

                if (t_high >= 280.0 && t_high <= 320.0) begin
                    grb_out[bit_i] = 1'b0;
                end else if (t_high >= 630.0 && t_high <= 670.0) begin
                    grb_out[bit_i] = 1'b1;
                end else begin
                    $display("  [WS2812B BAD PULSE] bit %0d: t_high=%0.1f ns (exp 300 or 650 +- 20 ns)", bit_i, t_high);
                    err_cnt_out = err_cnt_out + 1;
                end
            end
        end
    endtask

    // Verify 24-byte header + checksum of spi_buf
    task automatic check_packet_header(
        input integer suite_id,
        input integer img_idx,
        input integer pkt_len,
        input [7:0]   exp_flg_byte,
        output integer hdr_err
    );
        integer i;
        begin
            hdr_err = 0;
            calc_chk = 8'd0;
            for (i = 2; i <= pkt_len - 2; i = i + 1)
                calc_chk = calc_chk + spi_buf[i];

            pkt_cyc  = {spi_buf[7],  spi_buf[6],  spi_buf[5],  spi_buf[4]};
            pkt_skip = {spi_buf[11], spi_buf[10], spi_buf[9],  spi_buf[8]};
            pkt_l0   = $signed({spi_buf[13], spi_buf[12]});
            pkt_l1   = $signed({spi_buf[15], spi_buf[14]});
            pkt_l2   = $signed({spi_buf[17], spi_buf[16]});
            pkt_l3   = $signed({spi_buf[19], spi_buf[18]});

            if (spi_buf[0] !== 8'hAA || spi_buf[1] !== 8'h55 ||
                spi_buf[2] !== exp_pred[7:0] || spi_buf[3] !== exp_flg_byte ||
                pkt_cyc == 32'd0 ||
                pkt_l0 !== exp_l0[15:0] || pkt_l1 !== exp_l1[15:0] ||
                pkt_l2 !== exp_l2[15:0] || pkt_l3 !== exp_l3[15:0] ||
                spi_buf[20] !== exp_bb[7:0]   || spi_buf[21] !== exp_bb[15:8] ||
                spi_buf[22] !== exp_bb[23:16] || spi_buf[23] !== exp_bb[31:24] ||
                spi_buf[pkt_len - 1] !== calc_chk) begin
                $display("FAIL SUITE %0d (IMG %0d HDR) | hdr=%02x%02x pred=%0d(exp %0d) flg=%02x(exp %02x) cyc=%0d l=(%0d,%0d,%0d,%0d) bb=(%0d,%0d,%0d,%0d) chk=%02x(exp %02x)",
                         suite_id, img_idx, spi_buf[0], spi_buf[1], spi_buf[2], exp_pred, spi_buf[3], exp_flg_byte,
                         pkt_cyc, pkt_l0, pkt_l1, pkt_l2, pkt_l3,
                         spi_buf[20], spi_buf[21], spi_buf[22], spi_buf[23],
                         spi_buf[pkt_len - 1], calc_chk);
                hdr_err = 1;
            end
        end
    endtask

    // -------------------------------------------------------------------------
    // Main Test Sequence
    // -------------------------------------------------------------------------
    initial begin
        total_errors = 0;
        fast_idx     = -1;
        deep_idx     = -1;
        lconf_idx    = -1;
        $readmemh("golden_meta.hex", golden_meta);

        for (scan_i = 0; scan_i < 10; scan_i = scan_i + 1) begin
            if (fast_idx < 0 && ((golden_meta[scan_i*7 + 1] & 32'h7) == 32'h1))
                fast_idx = scan_i;
            if (deep_idx < 0 && ((golden_meta[scan_i*7 + 1] & 32'h7) == 32'h0))
                deep_idx = scan_i;
            if (lconf_idx < 0 && ((golden_meta[scan_i*7 + 1] & 32'h4) != 32'h0))
                lconf_idx = scan_i;
        end
        if (fast_idx < 0)  fast_idx  = 0;
        if (deep_idx < 0)  deep_idx  = 4;
        if (lconf_idx < 0) lconf_idx = 7;

        // VCD waveform capture (single top-level scope with monitor wires for clean VCD headers)
        $dumpfile("zero7_wave.vcd");
        $dumpvars(1, tb_zero7_top);

        rst_btn_n = 1'b0;
        ee_enable = 1'b1;
        spi_sclk  = 1'b0;
        spi_cs_n  = 1'b1;
        spi_mosi  = 1'b0;
        uart_rx   = 1'b1;

        wait (dut.mmcm_locked === 1'b1);
        #250;
        rst_btn_n = 1'b1;
        wait (dut.rst_n_sync === 1'b1);
        repeat (20) @(posedge dut.sys_clk);

        // =====================================================================
        // SUITE 1: Deselected spi_miso === 1'bz whenever spi_cs_n === 1'b1
        // =====================================================================
        $display("=== SUITE 1 (zero7_top): DESELECTED SPI_MISO HIGH-Z CHECK ===");
        if (spi_miso !== 1'bz || data_ready !== 1'b0) begin
            $display("FAIL SUITE 1 | post-reset spi_miso=%b (exp z) data_ready=%b (exp 0)", spi_miso, data_ready);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 1 | spi_miso === 1'bz while spi_cs_n === 1'b1, data_ready === 0");
        end

        // =====================================================================
        // SUITE 2: True 20 MHz SPI0 Mode 0 Compact 89 B (Fast Exit)
        // =====================================================================
        $display("=== SUITE 2 (zero7_top): 20 MHz SPI0 MODE 0 COMPACT 89 B (IMG %0d) ===", fast_idx);
        load_img_files(fast_idx);
        spi20_send_cfg(8'h07, 2); // zero_skip=1, tta=1, compact=1
        spi20_send_image(2);

        wait_data_ready_level(1'b1, 500000, timed_out);
        if (timed_out) begin
            $display("FAIL SUITE 2 | timed out waiting for data_ready == 1");
            total_errors = total_errors + 1;
        end else begin
            check_miso_hiz(2);
            spi20_read_packet(PKT_COMP_BYTES, 2);
            wait_data_ready_level(1'b0, 1000, timed_out);

            check_packet_header(2, fast_idx, PKT_COMP_BYTES, (8'h08 | exp_flags[7:0]), mismatch_cnt);
            for (addr_i = 0; addr_i < CAM_BYTES; addr_i = addr_i + 1)
                if (spi_buf[24 + addr_i] !== exp_cam[addr_i]) mismatch_cnt = mismatch_cnt + 1;

            if (mismatch_cnt > 0 || timed_out || led_pred !== exp_pred[1:0] || led_exit !== exp_flags[0]) begin
                $display("FAIL SUITE 2 (20 MHz SPI0 Compact) | err=%0d dr_drop_to=%0d led_pred=%0d led_exit=%0d",
                         mismatch_cnt, timed_out, led_pred, led_exit);
                total_errors = total_errors + 1;
            end else begin
                $display("PASS SUITE 2 (20 MHz SPI0 Compact 89 B) | IMG %0d: cyc=%0d skip=%0d 64/64 CAM & sum8=0x%02x BIT-EXACT",
                         fast_idx, pkt_cyc, pkt_skip, spi_buf[PKT_COMP_BYTES - 1]);
            end
        end

        // =====================================================================
        // SUITE 3: True 20 MHz SPI0 Mode 0 Full 4,121 B (Deep FM)
        // =====================================================================
        // Pause VCD during Suite 3/4 bulk transfers to keep zero7_wave.vcd compact (~5-10 MB)
        $dumpoff;
        $display("=== SUITE 3 (zero7_top): 20 MHz SPI0 MODE 0 FULL %0d B (IMG %0d) ===", PKT_FULL_BYTES, deep_idx);
        load_img_files(deep_idx);
        spi20_send_cfg(8'h03, 3); // zero_skip=1, tta=1, compact=0
        spi20_send_image(3);

        wait_data_ready_level(1'b1, 500000, timed_out);
        if (timed_out) begin
            $display("FAIL SUITE 3 | timed out waiting for data_ready == 1");
            total_errors = total_errors + 1;
        end else begin
            check_miso_hiz(3);
            spi20_read_packet(PKT_FULL_BYTES, 3);
            wait_data_ready_level(1'b0, 1000, timed_out);

            check_packet_header(3, deep_idx, PKT_FULL_BYTES, exp_flags[7:0], mismatch_cnt);
            for (addr_i = 0; addr_i < FM_BYTES; addr_i = addr_i + 1) begin
                if (spi_buf[24 + addr_i] !== exp_fm[addr_i]) begin
                    if (mismatch_cnt < 8)
                        $display("  [SUITE 3 FM MISMATCH] idx %0d: got %02x exp %02x",
                                 addr_i, spi_buf[24 + addr_i], exp_fm[addr_i]);
                    mismatch_cnt = mismatch_cnt + 1;
                end
            end

            if (mismatch_cnt > 0 || timed_out || led_pred !== exp_pred[1:0] || led_exit !== exp_flags[0]) begin
                $display("FAIL SUITE 3 (20 MHz SPI0 Full %0d B) | err=%0d dr_drop_to=%0d", PKT_FULL_BYTES, mismatch_cnt, timed_out);
                total_errors = total_errors + 1;
            end else begin
                $display("PASS SUITE 3 (20 MHz SPI0 Full %0d B) | IMG %0d: cyc=%0d %0d/%0d FM & sum8=0x%02x BIT-EXACT (0 byte-boundary errors)",
                         PKT_FULL_BYTES, deep_idx, pkt_cyc, FM_BYTES, FM_BYTES, spi_buf[PKT_FULL_BYTES - 1]);
            end
        end

        // =====================================================================
        // SUITE 4: CS_N Abort Recovery (Truncated TX + Short Transfer-2 RX)
        // =====================================================================
        $display("=== SUITE 4 (zero7_top): CS_N ABORT RECOVERY ===");
        load_img_files(fast_idx);
        spi20_send_cfg(8'h07, 4); // compact=1

        // 4a: Truncated 0x5A 0xA5 TX frame (raise CS_N after only 32 payload bytes)
        spi20_begin();
        spi20_xfer_byte(8'h5A, spi_dummy);
        spi20_xfer_byte(8'hA5, spi_dummy);
        for (addr_i = 0; addr_i < 32; addr_i = addr_i + 1)
            spi20_xfer_byte(img_mem[addr_i], spi_dummy);
        spi20_end(4);
        #200;

        if (data_ready !== 1'b0) begin
            $display("FAIL SUITE 4a | truncated TX left data_ready=%b", data_ready);
            total_errors = total_errors + 1;
        end

        // Recover with normal fast_idx inference
        spi20_send_image(4);
        wait_data_ready_level(1'b1, 500000, timed_out);
        if (timed_out) begin
            $display("FAIL SUITE 4a | recovery IMG %0d timed out waiting for data_ready", fast_idx);
            total_errors = total_errors + 1;
        end else begin
            spi20_read_packet(PKT_COMP_BYTES, 4);
            wait_data_ready_level(1'b0, 1000, timed_out);
            check_packet_header(4, fast_idx, PKT_COMP_BYTES, (8'h08 | exp_flags[7:0]), mismatch_cnt);
            for (addr_i = 0; addr_i < CAM_BYTES; addr_i = addr_i + 1)
                if (spi_buf[24 + addr_i] !== exp_cam[addr_i]) mismatch_cnt = mismatch_cnt + 1;
            if (mismatch_cnt > 0 || timed_out) begin
                $display("FAIL SUITE 4a | post-TX-abort IMG %0d mismatch_cnt=%0d", fast_idx, mismatch_cnt);
                total_errors = total_errors + 1;
            end
        end

        // 4b: Short Transfer-2 RX frame (read only 10 bytes then raise CS_N)
        spi20_send_image(4);
        wait_data_ready_level(1'b1, 500000, timed_out);
        if (timed_out) begin
            $display("FAIL SUITE 4b | IMG %0d timed out waiting for data_ready", fast_idx);
            total_errors = total_errors + 1;
        end else begin
            spi20_begin();
            for (addr_i = 0; addr_i < 10; addr_i = addr_i + 1)
                spi20_xfer_byte(8'h00, spi_buf[addr_i]);
            spi20_end(4);

            wait_data_ready_level(1'b0, 1000, timed_out);
            if (timed_out || spi_buf[0] !== 8'hAA || spi_buf[1] !== 8'h55) begin
                $display("FAIL SUITE 4b | short Transfer-2 did not drop data_ready (to=%0d hdr=%02x%02x)",
                         timed_out, spi_buf[0], spi_buf[1]);
                total_errors = total_errors + 1;
            end
        end

        // Subsequent fast_idx inference must succeed bit-exact (no busy=1 deadlock)
        spi20_send_image(4);
        wait_data_ready_level(1'b1, 500000, timed_out);
        if (timed_out) begin
            $display("FAIL SUITE 4b | post-RX-abort IMG %0d timed out (busy deadlock)", fast_idx);
            total_errors = total_errors + 1;
        end else begin
            spi20_read_packet(PKT_COMP_BYTES, 4);
            wait_data_ready_level(1'b0, 1000, timed_out);
            check_packet_header(4, fast_idx, PKT_COMP_BYTES, (8'h08 | exp_flags[7:0]), mismatch_cnt);
            for (addr_i = 0; addr_i < CAM_BYTES; addr_i = addr_i + 1)
                if (spi_buf[24 + addr_i] !== exp_cam[addr_i]) mismatch_cnt = mismatch_cnt + 1;
            if (mismatch_cnt > 0 || timed_out) begin
                $display("FAIL SUITE 4b | post-RX-abort IMG %0d mismatch_cnt=%0d", fast_idx, mismatch_cnt);
                total_errors = total_errors + 1;
            end else begin
                $display("PASS SUITE 4 (CS_N Abort Recovery) | Truncated TX & 10-byte Transfer-2 recovered cleanly; subsequent IMG %0d BIT-EXACT", fast_idx);
            end
        end

        // =====================================================================
        // SUITE 5: WS2812B-V5 Timing & low_conf LED Gating
        // =====================================================================
        $display("=== SUITE 5 (zero7_top): WS2812B-V5 TIMING & LOW_CONF LED GATING ===");
        begin : suite5_ws
            reg [23:0] grb_cat, grb_lconf, exp_grb;
            real rst_cat_ns, rst_lconf_ns;
            integer ws_err1, ws_err2;

            exp_grb = class_to_grb(exp_pred[1:0]);

            // 5a: Measure WS2812B-V5 timing on current fast_idx (exit=1, low_conf=0)
            $dumpon;
            capture_ws2812b_frame(1, grb_cat, rst_cat_ns, ws_err1);
            $dumpoff;
            if (ws_err1 > 0 || rst_cat_ns < 280000.0 || grb_cat !== exp_grb) begin
                $display("FAIL SUITE 5a (WS2812B-V5) | err=%0d rst=%0.1f ns (exp >=280000) grb=%06x (exp %06x)",
                         ws_err1, rst_cat_ns, grb_cat, exp_grb);
                total_errors = total_errors + 1;
            end else begin
                $display("PASS SUITE 5a (WS2812B-V5) | RST=%0.1f us (>=280 us), T0H=300ns/T1H=650ns/BIT=1250ns exact, IMG %0d GRB=0x%06x",
                         rst_cat_ns / 1000.0, fast_idx, grb_cat);
            end

            // 5b: Run low_conf=1 sample -> verify led_rgb outputs dim white 24'h040404
            load_img_files(lconf_idx);
            if ((exp_flags & 4) == 0) begin
                $display("FAIL SUITE 5b | golden IMG %0d does not have low_conf=1 (flags=0x%02x)", lconf_idx, exp_flags);
                total_errors = total_errors + 1;
            end else begin
                spi20_send_image(5);
                wait_data_ready_level(1'b1, 500000, timed_out);
                if (timed_out) begin
                    $display("FAIL SUITE 5b | IMG %0d timed out waiting for data_ready", lconf_idx);
                    total_errors = total_errors + 1;
                end else begin
                    spi20_read_packet(PKT_COMP_BYTES, 5);
                    wait_data_ready_level(1'b0, 1000, timed_out);
                    check_packet_header(5, lconf_idx, PKT_COMP_BYTES, (8'h08 | exp_flags[7:0]), mismatch_cnt);
                    if (mismatch_cnt > 0 || timed_out) begin
                        $display("FAIL SUITE 5b | IMG %0d packet mismatch=%0d", lconf_idx, mismatch_cnt);
                        total_errors = total_errors + 1;
                    end else begin
                        // Wait 1 full frame+reset (>330 us) so next led_rgb frame reflects latched low_conf=1
                        #350000;
                        capture_ws2812b_frame(1, grb_lconf, rst_lconf_ns, ws_err2);
                        if (ws_err2 > 0 || grb_lconf !== 24'h040404) begin
                            $display("FAIL SUITE 5b (low_conf LED gate) | err=%0d grb=%06x (exp dim white 040404)",
                                     ws_err2, grb_lconf);
                            total_errors = total_errors + 1;
                        end else begin
                            $display("PASS SUITE 5b (low_conf LED gate) | IMG %0d (pred=%0d, low_conf=1): led_rgb gated to dim white GRB=0x%06x",
                                     lconf_idx, exp_pred, grb_lconf);
                        end
                    end
                end
            end
        end

        // =====================================================================
        // SUITE 6: Real CLKS_PER_BIT (115,200 bps) UART Inference
        // =====================================================================
        $display("=== SUITE 6 (zero7_top): REAL 115,200 BPS (CLKS_PER_BIT=%0d) UART E2E ===", CLKS_PER_BIT);
        load_img_files(fast_idx);
        check_miso_hiz(6);

        // 6a: Send 7 configuration bytes over uart_rx at CLKS_PER_BIT
        $dumpon;
        uart868_send_byte(8'h5A);
        uart868_send_byte(8'hD5);
        uart868_send_byte(8'h07); // zero_skip=1, tta=1, compact=1
        uart868_send_byte(8'h5A);
        uart868_send_byte(8'hB5);
        uart868_send_byte(EE_THR[7:0]);
        uart868_send_byte(EE_THR[15:8]);
        $dumpoff;
        repeat (10) @(posedge dut.sys_clk);

        if (dut.u_cnn.active_ee_thr !== EE_THR) begin
            $display("FAIL SUITE 6 (UART RX config) | active_ee_thr=%0d (exp %0d)", dut.u_cnn.active_ee_thr, EE_THR);
            total_errors = total_errors + 1;
        end

        // 6b: Preload 0x5A 0xA5 + img_mem[0..3070] over fast 20 MHz SPI keeping CS_N=0 idle,
        // then send final byte img_mem[3071] over uart_rx @ 115,200 bps so cmd_is_spi==0
        // triggers UART inference and 89 B uart_tx @ CLKS_PER_BIT.
        spi20_begin();
        spi20_xfer_byte(8'h5A, spi_dummy);
        spi20_xfer_byte(8'hA5, spi_dummy);
        for (addr_i = 0; addr_i < 3071; addr_i = addr_i + 1)
            spi20_xfer_byte(img_mem[addr_i], spi_dummy);

        fork
            begin : uart_rx_final_byte
                uart868_send_byte(img_mem[3071]);
                wait (dut.u_cnn.busy === 1'b1);
                #30;
                spi_cs_n = 1'b1;
                #30;
                check_miso_hiz(6);
            end
            begin : uart_tx_receiver
                integer r_i;
                for (r_i = 0; r_i < PKT_COMP_BYTES; r_i = r_i + 1) begin
                    uart868_recv_byte(rx_tmp);
                    uart_buf[r_i] = rx_tmp;
                end
            end
        join

        repeat (20) @(posedge dut.sys_clk);

        mismatch_cnt = 0;
        calc_chk = 8'd0;
        for (addr_i = 2; addr_i <= PKT_COMP_BYTES - 2; addr_i = addr_i + 1)
            calc_chk = calc_chk + uart_buf[addr_i];
        for (addr_i = 0; addr_i < CAM_BYTES; addr_i = addr_i + 1)
            if (uart_buf[24 + addr_i] !== exp_cam[addr_i]) mismatch_cnt = mismatch_cnt + 1;

        if (data_ready !== 1'b0 || uart_buf[0] !== 8'hAA || uart_buf[1] !== 8'h55 ||
            uart_buf[2] !== exp_pred[7:0] || uart_buf[3] !== (8'h08 | exp_flags[7:0]) ||
            uart_buf[PKT_COMP_BYTES - 1] !== calc_chk || mismatch_cnt > 0) begin
            $display("FAIL SUITE 6 (UART 115200) | dr=%b hdr=%02x%02x pred=%0d flg=%02x chk=%02x(exp %02x) cam_err=%0d",
                     data_ready, uart_buf[0], uart_buf[1], uart_buf[2], uart_buf[3],
                     uart_buf[PKT_COMP_BYTES - 1], calc_chk, mismatch_cnt);
            total_errors = total_errors + 1;
        end else begin
            $display("PASS SUITE 6 (UART 115,200 bps) | IMG %0d: 3072B RX -> 89B TX 100%% BIT-EXACT (data_ready=0)", fast_idx);
        end

        if (total_errors == 0)
            $display("=== ZERO7_TOP SIM RESULT: ALL 6 BOARD-TOP SUITES PASSED 100%% ===");
        else
            $display("=== ZERO7_TOP SIM RESULT: FAILED (%0d errors) ===", total_errors);

        $finish;
    end

endmodule
