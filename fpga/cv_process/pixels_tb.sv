// Sends the JPEG data of test_cv.py through jpeg.sv and pixels.sv and writes down every pair of
// pixels, or, without data, the pairs of pairs.hex through pixels.sv alone.
`timescale 1ns/1ps
module pixels_tb;
    parameter COLUMNS = 4, ROWS = 2, BYTES = 0, PAIRS = 0;
    reg clk = 0, reset = 1;
    always #5 clk = !clk;
    reg [7:0] stream [0:131071];
    reg [44:0] pairs [0:65535];             // {pair, line, red, green, blue}
    integer place = 0, k = 0, file, idle = 0;
    wire take, valid, done, broken;
    wire [9:0] pair;
    wire [10:0] line;
    wire [7:0] red, green, blue;
    jpeg #(COLUMNS, ROWS) decoder(clk, reset, place == 0 ? 9'h100 : {1'b0, stream[place-1]}, !reset && place <= BYTES && BYTES > 0,
        take, valid, pair, line, red, green, blue, done, broken);
    wire is_green, is_red, is_disc;
    wire [8:0] x, y;
    pixels dut(clk, !reset && k < PAIRS, pairs[k][44:35], pairs[k][34:24], pairs[k][23:16], pairs[k][15:8], pairs[k][7:0],
        is_green, is_red, is_disc, x, y);
    initial begin
        if (BYTES > 0) $readmemh("stream.hex", stream);
        if (PAIRS > 0) $readmemh("pairs.hex", pairs);
        file = $fopen("answers.txt");
        #100 reset = 0;
    end
    always @(negedge clk) if (!reset) begin
        if (valid) $fdisplay(file, "%0d %0d %0d %0d %0d", pair, line, red, green, blue);
        if (is_green || is_red || is_disc) $fdisplay(file, "%0d %0d %0d %0d %0d", x, y, is_green, is_red, is_disc);
        if (PAIRS > 0 && k >= PAIRS) idle = idle+1;
        if (done || idle == 10) $finish;
    end
    always @(posedge clk) begin
        if (take) place <= place+1;
        if (!reset && k < PAIRS) k <= k+1;
    end
endmodule
