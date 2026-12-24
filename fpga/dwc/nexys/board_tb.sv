`timescale 1ns/1ps
module board_tb;
    reg clk=0, btnc=1, sw0=0;
    always #5 clk=~clk;
    wire pass_led, fail_led;
    board_top dut(clk, btnc, sw0, pass_led, fail_led);
    task run_test(input fault);
        integer checked;
        begin
            btnc=1;
            sw0=fault;
            repeat (4) @(negedge dut.policy_clk);
            if ({pass_led,fail_led} !== 2'b00) $fatal(1,"Reset failed");
            btnc=0;
            checked=0;
            repeat (50) begin
                @(negedge dut.policy_clk);
                if (dut.state == dut.CHECK) begin
                    if (dut.index !== checked || dut.valid !== 1 ||
                        dut.action !== dut.expected[checked])
                        $fatal(1,"Core mismatch at vector %0d",checked);
                    checked=checked+1;
                end
            end
            if (checked != dut.VECTORS || {pass_led,fail_led} !== {!fault,fault})
                $fatal(1,"Board status failed, fault=%b checked=%0d",fault,checked);
        end
    endtask
    initial begin
        run_test(0);
        run_test(1);
        run_test(0);
        $display("PASS: board reset, every vector, one-bit fault and retry");
        $finish;
    end
endmodule
