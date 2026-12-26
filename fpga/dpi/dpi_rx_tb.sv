// Exercise full-sized frames and prove the checker catches a single flipped bit.
`timescale 1ns/1ps
module dpi_rx_tb;
    reg clk = 0, hs, vs, de;
    reg [7:0] r,g,b;
    wire [3:0] led;
    dpi_test dut(clk,hs,vs,de,r,g,b,led);
    always #13.468 clk = !clk;
    integer f,i,j;
    initial begin
        for (f=0; f<3; f=f+1)
            for (j=0; j<1125; j=j+1)
                for (i=0; i<2200; i=i+1) begin
                    @(posedge clk);
                    vs = j < 5;
                    hs = i >= 2008 && i < 2052;
                    de = j >= 41 && j < 1121 && i < 1920;
                    r = i;
                    g = j-41;
                    b = r ^ g;
                    if (f==1 && j==1120 && i==1919) b = b ^ 1;
                    if (j==0 && i==4) begin
                        if (f==1 && led !== 4'b0110) $fatal(1,"good frame %b",led);
                        if (f==2) begin
                            if (led !== 4'b1010) $fatal(1,"corrupt frame %b",led);
                            $display("PASS: 1080p and last-pixel error");
                            $finish;
                        end
                    end
                end
    end
endmodule
