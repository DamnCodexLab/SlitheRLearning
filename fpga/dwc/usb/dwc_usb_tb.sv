`timescale 1ns/1ps
// Plays the computer: sends the bytes in host.hex and compares the actions in the answers
// with fpga.hex. In host.hex, 100 waits for the next answer and 100 + n for n pulses of
// the head servo. What came back goes to answers.txt, servo pulses to pulses.txt:
//   answers.txt: time in clock cycles, byte
//   pulses.txt:  time when it ended, servo 0-7, length
module dwc_usb_tb;
    `include "vectors.svh"                // HOST: words in host.hex; ANSWERS in fpga.hex
    parameter BIT = 100;
    localparam LENGTH = 59;               // bytes of an answer
    reg clk = 0; always #5 clk = ~clk;
    reg rx = 1;
    reg [7:0] switches = 0;
    wire tx;
    wire [7:0] servo;
    reg [8:0] host [0:HOST-1];
    reg [7:0] fpga [0:8*ANSWERS-1];
    reg [7:0] seen, sum = 0;
    integer i, j, k, s, waited, received = 0, expected = 0, now = 0, high = 0, which = 0, silence = 0, answers, pulses;
    dwc_usb #(.BIT(BIT)) dut(.clk(clk), .rx(rx), .tx(tx), .switches(switches), .servo(servo), .led());

    initial begin
        $readmemh("host.hex", host);
        $readmemh("fpga.hex", fpga);
        answers = $fopen("answers.txt");
        pulses = $fopen("pulses.txt");
        if ($value$plusargs("switches=%b", switches)) $display("Switches %b", switches);
        repeat (5 * BIT) @(negedge clk);
        for (i = 0; i < HOST; i = i + 1)
            if (host[i] > 9'h100) repeat (host[i][7:0]) @(posedge servo[0]);
            else if (host[i][8]) begin
                expected = expected + LENGTH;
                waited = 0;
                while (received < expected) begin
                    @(negedge clk);
                    waited = waited + 1;
                    if (waited > 700 * BIT + 50000) $fatal(1, "No answer after word %0d", i);
                end
            end else begin
                rx = 0; repeat (BIT) @(negedge clk);
                for (j = 0; j < 8; j = j + 1) begin rx = host[i][j]; repeat (BIT) @(negedge clk); end
                rx = 1; repeat (BIT) @(negedge clk);
            end
        repeat (700 * BIT + 50000) @(negedge clk);
        if (received != ANSWERS * LENGTH) $fatal(1, "%0d bytes came back, expected %0d", received, ANSWERS * LENGTH);
        $display("PASS: %0d answers", ANSWERS);
        $finish;
    end

    always begin
        @(negedge tx);
        repeat (BIT / 2) @(posedge clk);
        if (tx !== 0) $fatal(1, "Glitch instead of a start bit");
        for (k = 0; k < 8; k = k + 1) begin repeat (BIT) @(posedge clk); seen[k] = tx; end
        repeat (BIT) @(posedge clk);
        if (tx !== 1) $fatal(1, "No stop bit");
        k = received % LENGTH;
        if (received >= ANSWERS * LENGTH) $fatal(1, "Unexpected answer");
        if (k < 8 && seen !== fpga[received / LENGTH * 8 + k])
            $fatal(1, "Byte %0d of answer %0d is %h", k, received / LENGTH, seen);
        if (k == LENGTH - 1 && seen !== sum) $fatal(1, "Wrong sum in answer %0d", received / LENGTH);
        sum = k == LENGTH - 1 ? 0 : sum + seen;
        $fdisplay(answers, "%0d %0d", now, seen);
        received = received + 1;
    end

    always @(posedge clk) begin
        now <= now + 1;
        silence <= servo ? 0 : silence + 1;
        if (silence > 10_000_000) $fatal(1, "No servo pulses");
        if (servo & (servo - 1)) $fatal(1, "Two servo pulses at once");
        if (servo) begin
            high <= high + 1;
            for (s = 0; s < 8; s = s + 1) if (servo[s]) which <= s;
        end else if (high) begin
            $fdisplay(pulses, "%0d %0d %0d", now, which, high);
            high <= 0;
        end
    end
endmodule
