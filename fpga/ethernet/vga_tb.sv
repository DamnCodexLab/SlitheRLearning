// Fill the picture, then check sync timing and every pixel of one VGA frame.
`timescale 1ns/1ps
module vga_tb;
    reg wclk=0, clk=0, we=0;
    reg [9:0] wx=0;
    reg [8:0] wy=0;
    wire hsync, vsync;
    wire [11:0] rgb;
    function automatic [11:0] color(input integer x, y);
        color=x*7+y*13;
    endfunction
    vga dut(wclk,we,wx,wy,color(wx,wy),clk,hsync,vsync,rgb);
    always #10 wclk=!wclk;
    always #6.734 clk=!clk;
    integer x, y;
    initial begin
        for(integer n=0;n<640*360;n=n+1) begin
            @(negedge wclk); we=1; wx=n%640; wy=n/640;
        end
        @(negedge wclk); we=0;
        @(posedge vsync);
        // VSYNC rises 25 lines before the first line of the picture.
        for(integer n=0;n<1650*750;n=n+1) begin
            @(negedge clk);
            x=n%1650;
            y=n/1650-25;
            if(hsync!==(x>=1390 && x<1430)) $fatal(1,"hsync %0d %0d",x,y);
            if(vsync!==(y<-20)) $fatal(1,"vsync %0d %0d",x,y);
            if(rgb!==(x<1280 && y>=0 && y<720 ? color(x/2,y/2) : 12'd0)) $fatal(1,"pixel %0d %0d",x,y);
        end
        @(negedge clk);
        if(!vsync) $fatal(1,"frame length");
        $display("PASS: 720p timing, every pixel");
        $finish;
    end
endmodule
