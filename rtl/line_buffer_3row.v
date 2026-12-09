`timescale 1ns / 1ps

module line_buffer_3row (
    input  wire       clk,
    input  wire       wr_en,
    input  wire [1:0] wr_bank,
    input  wire [8:0] wr_addr,
    input  wire [7:0] wr_data,
    input  wire [1:0] rd_bank,
    input  wire [8:0] rd_addr,
    output reg  [7:0] rd_data
);

    (* ram_style = "block" *) reg [7:0] bank0 [0:511];
    (* ram_style = "block" *) reg [7:0] bank1 [0:511];
    (* ram_style = "block" *) reg [7:0] bank2 [0:511];

    reg [7:0] q0, q1, q2;
    reg [1:0] rd_bank_d1;

    always @(posedge clk) begin
        if (wr_en && wr_bank == 2'd0) bank0[wr_addr] <= wr_data;
        if (wr_en && wr_bank == 2'd1) bank1[wr_addr] <= wr_data;
        if (wr_en && wr_bank == 2'd2) bank2[wr_addr] <= wr_data;

        q0 <= bank0[rd_addr];
        q1 <= bank1[rd_addr];
        q2 <= bank2[rd_addr];
        rd_bank_d1 <= rd_bank;
    end

    always @(*) begin
        case (rd_bank_d1)
            2'd0:    rd_data = q0;
            2'd1:    rd_data = q1;
            default: rd_data = q2;
        endcase
    end

endmodule
