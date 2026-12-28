// The board on a table: packets of the Pi go in at the network plug, with the centre button
// held down and all servos switched on. Writes down what comes out for test_cv.py: the line of
// text, both sides of the talk with the policy circuit and the first pulse of each servo.
`timescale 1ns/1ps
module cv_top_tb;
    reg clk = 0, crs = 0;
    reg [1:0] d = 0;
    always #5 clk = !clk;
    wire refclk, tx;
    wire [7:0] servo;
    cv_top dut(.clk, .crs, .rxerr(1'b0), .rxd(d), .refclk, .rstn(), .txen(), .txd(),
        .go(1'b1), .swap(1'b0), .switches(8'hFF), .servo, .led(), .tx);

    reg [7:0] frames [0:1048575];          // whole Ethernet frames of 1054 bytes
    integer text, asked, answered, pulses, seen = 0;
    reg line = 0;
    initial begin
        $readmemh("frames.hex", frames);
        text = $fopen("text.txt");
        asked = $fopen("asked.txt");
        answered = $fopen("answered.txt");
        pulses = $fopen("pulses.txt");
        #1000000;                          // the program starts first
        for (integer n = 0; frames[n] !== 8'bx; n = n+1) begin
            for (integer i = 0; i < 8; i = i+2) @(negedge refclk) {crs, d} = {1'b1, frames[n][i +: 2]};
            if (n % 1054 == 1053) begin
                @(negedge refclk) {crs, d} = 0;
                repeat (47) @(negedge refclk);
            end
        end
    end

    wire [2:0] fresh;
    wire [7:0] letter, question, answer;
    receive to_computer(dut.fast, tx, fresh[0], letter);
    receive to_policy(dut.fast, dut.policy_in, fresh[1], question);
    receive from_policy(dut.fast, dut.policy_out, fresh[2], answer);
    always @(posedge dut.fast) begin
        if (fresh[0]) $fwrite(text, "%c", letter);
        if (fresh[0] && letter == 10) begin line = 1; $display("line at %t", $realtime); end
        if (fresh[1]) $fdisplay(asked, "%0d", question);
        if (fresh[2]) $fdisplay(answered, "%0d", answer);
    end
    for (genvar i = 0; i < 8; i = i+1) begin
        realtime rise = 0;
        always @(posedge servo[i]) rise = $realtime;
        always @(negedge servo[i]) if (rise > 0) $fdisplay(pulses, "%0d %0.3f %0.3f", i, rise / 1000, ($realtime - rise) / 1000);
    end
    always @(posedge clk) if (line) $finish;
    initial #100000000 $display("no line of text came");
    initial #100000001 $finish;
endmodule
