`timescale 1ns / 1ps

// 4-bank 64-bit Even/Odd split streaming line buffer (2x RAMB36E1 total).
// Even-X and Odd-X split guarantees conflict-free simultaneous 2-pixel read every cycle.
// Includes lightweight distributed non-zero bitmask RAM for 0-latency broadcast zero-skipping.
module line_buffer_4bank (
    input  wire        clk,

    input  wire        wr_even_en,
    input  wire        wr_odd_en,
    input  wire [8:0]  wr_addr,      // {bank[1:0], word_off[6:0]}
    input  wire [63:0] wr_data,

    input  wire [8:0]  rd_even_addr,
    input  wire [8:0]  rd_odd_addr,
    output reg  [63:0] rd_even_data,
    output reg  [63:0] rd_odd_data,

    input  wire [8:0]  nz_even_addr,
    input  wire [8:0]  nz_odd_addr,
    output wire [7:0]  nz_even_mask,
    output wire [7:0]  nz_odd_mask
);

    (* ram_style = "block" *) reg [63:0] even_ram [0:511];
    (* ram_style = "block" *) reg [63:0] odd_ram  [0:511];

    (* ram_style = "distributed" *) reg [7:0] nz_even_ram [0:511];
    (* ram_style = "distributed" *) reg [7:0] nz_odd_ram  [0:511];

    wire [7:0] wr_nz;
    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin : gen_nz
            assign wr_nz[i] = (wr_data[i*8 +: 8] != 8'd0);
        end
    endgenerate

    always @(posedge clk) begin
        if (wr_even_en) begin
            even_ram[wr_addr]    <= wr_data;
            nz_even_ram[wr_addr] <= wr_nz;
        end
        if (wr_odd_en) begin
            odd_ram[wr_addr]     <= wr_data;
            nz_odd_ram[wr_addr]  <= wr_nz;
        end

        rd_even_data <= even_ram[rd_even_addr];
        rd_odd_data  <= odd_ram[rd_odd_addr];
    end

    assign nz_even_mask = nz_even_ram[nz_even_addr];
    assign nz_odd_mask  = nz_odd_ram[nz_odd_addr];

endmodule
