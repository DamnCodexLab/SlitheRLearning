// Runs the commands of test_cv.py on planes.sv and writes down what comes out.
`timescale 1ns/1ps
module planes_tb;
    reg clk = 0;
    always #5 clk = !clk;
    reg [20:0] seen [0:131071];             // {disc, red, green, y, x} of the cells that are set
    reg [33:0] commands [0:255];
    integer k = 0;
    reg on = 0, clear = 0, start = 0;
    reg [15:0] address = 0;
    integer n, file, cycles;
    wire busy;
    wire [17:0] count, some;
    wire [26:0] sum_x, sum_y;
    wire [31:0] data;
    planes dut(clk, on && seen[k][18], on && seen[k][19], on && seen[k][20], seen[k][8:0], seen[k][17:9], clear, start,
        commands[n][15:0], commands[n][33:16], busy, count, sum_x, sum_y, some, address, data);
    initial begin
        $readmemh("seen.hex", seen);
        $readmemh("commands.hex", commands);
        file = $fopen("answers.txt");
        n = 0;
        @(negedge clk) while (busy) @(negedge clk);
        on = 1;
        while (seen[k] !== 21'bx) @(negedge clk) k = k+1;
        on = 0;
        for (n = 0; commands[n] !== 34'bx; n = n+1) begin
            start = 1;
            @(negedge clk) start = 0;
            cycles = 1;
            while (busy) @(negedge clk) cycles = cycles+1;
            $fdisplay(file, "%0d %0d %0d %0d %0d %0d", count, sum_x, sum_y, some[8:0], some[17:9], cycles);
        end
        for (integer p = 0; p < 6; p = p+1) for (integer w = 0; w < 5122; w = w+1) begin
            address = p << 13 | w;                   // the answer comes two cycles later
            @(negedge clk) if (w >= 1 && w <= 5120) $fdisplay(file, "%0d", data);
        end
        $finish;
    end
endmodule
