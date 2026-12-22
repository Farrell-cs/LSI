`timescale 1ns / 1ps

// SPI Mode 0 (CPOL=0, CPHA=0, MSB-first) slave synchronized to sys_clk.
// Supports up to 20 MHz SCLK at 100-125 MHz sys_clk.
module spi_slave (
    input  wire       clk,
    input  wire       rst_n,

    input  wire       spi_sclk,
    input  wire       spi_cs_n,
    input  wire       spi_mosi,
    output wire       spi_miso,

    output reg        rx_valid,
    output reg  [7:0] rx_data,

    input  wire [7:0] tx_data,
    output reg        tx_next
);

    (* ASYNC_REG = "TRUE" *) reg [2:0] sclk_sync;
    (* ASYNC_REG = "TRUE" *) reg [2:0] cs_sync;
    (* ASYNC_REG = "TRUE" *) reg [1:0] mosi_sync;

    always @(posedge clk) begin
        if (!rst_n) begin
            sclk_sync <= 3'b000;
            cs_sync   <= 3'b111;
            mosi_sync <= 2'b00;
        end else begin
            sclk_sync <= {sclk_sync[1:0], spi_sclk};
            cs_sync   <= {cs_sync[1:0],   spi_cs_n};
            mosi_sync <= {mosi_sync[0],   spi_mosi};
        end
    end

    wire cs_active = !cs_sync[1];
    wire cs_fall   =  cs_sync[2] && !cs_sync[1];
    wire sclk_rise = !sclk_sync[2] &&  sclk_sync[1];
    wire sclk_fall =  sclk_sync[2] && !sclk_sync[1];
    wire mosi_bit  =  mosi_sync[1];

    reg [2:0] bit_cnt;
    reg [7:0] rx_shift;
    reg [7:0] tx_shift;
    reg       tx_load_d1;

    assign spi_miso = cs_active ? tx_shift[7] : 1'b0;

    always @(posedge clk) begin
        if (!rst_n) begin
            bit_cnt    <= 3'd0;
            rx_shift   <= 8'd0;
            tx_shift   <= 8'd0;
            tx_load_d1 <= 1'b0;
            rx_valid   <= 1'b0;
            rx_data    <= 8'd0;
            tx_next    <= 1'b0;
        end else begin
            rx_valid   <= 1'b0;
            tx_next    <= 1'b0;
            tx_load_d1 <= tx_next;

            if (!cs_active) begin
                bit_cnt    <= 3'd0;
                tx_load_d1 <= 1'b0;
                tx_shift   <= tx_data;
            end else if (cs_fall) begin
                bit_cnt    <= 3'd0;
                tx_load_d1 <= 1'b0;
                tx_shift   <= tx_data;
            end else begin
                if (tx_load_d1)
                    tx_shift <= tx_data;

                if (sclk_rise) begin
                    rx_shift <= {rx_shift[6:0], mosi_bit};
                    if (bit_cnt == 3'd7) begin
                        bit_cnt  <= 3'd0;
                        rx_data  <= {rx_shift[6:0], mosi_bit};
                        rx_valid <= 1'b1;
                        tx_next  <= 1'b1;
                    end else begin
                        bit_cnt  <= bit_cnt + 3'd1;
                        tx_shift <= {tx_shift[6:0], 1'b0};
                    end
                end
            end
        end
    end

endmodule
