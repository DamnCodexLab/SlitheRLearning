// The whole way in a simulator: the bytes of a picture go in, the line of text about the snake
// comes out, with the real processor running the real program and the real policy circuit.
`timescale 1ns/1ps
module vision_tb;
    reg clk = 0, clk100 = 0, reset = 1;
    always #6.25 clk = !clk;
    always #5 clk100 = !clk100;
    reg [7:0] stream [0:1048575];
    integer size = 0, place = 0, file;
    reg waited = 0;                        // the program runs first
    wire take, to_policy, from_policy, to_computer, fresh;
    wire [7:0] letter, leds, servo, led;
    vision dut(clk, reset, place == 0 ? 9'h100 : {1'b0, stream[place-1]}, waited && place <= size, take,
        2'b00, leds, to_policy, from_policy, to_computer);
    dwc_usb policy(.clk(clk100), .rx(to_policy), .tx(from_policy), .switches(8'd0), .servo(servo), .led(led));
    receive text(clk, to_computer, fresh, letter);
    always @(posedge clk) begin
        if (take) place <= place+1;
        if (fresh) $fwrite(file, "%c", letter);
        if (fresh && letter == 10) begin
            $fclose(file);
            $display("PASS: a line after %t", $realtime);
            $finish;
        end
    end
    initial begin
        $readmemh("stream.hex", stream);
        while (stream[size] !== 8'bx) size = size+1;
        file = $fopen("line.txt");
        #1000 reset = 0;
        #1000000 waited = 1;
        #200000000 $display("nothing came, leds %b", leds);
        $finish;
    end
endmodule
