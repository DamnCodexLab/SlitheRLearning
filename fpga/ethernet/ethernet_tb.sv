// Drive RMII in wire order and check CRC rejection, loss and recovery.
`timescale 1ns/1ps
module ethernet_tb;
    reg clk=0, crs=0;
    reg [1:0] d=0;
    wire valid,start,done,err;
    wire [23:0] rgb;
    wire [9:0] x;
    wire [8:0] y;
    ethernet_rx #(.PACKETS(720)) dut(clk,crs,1'b0,d,valid,start,done,err,rgb,x,y);
    always #10 clk=!clk;
    integer pixels=0, frames=0, errors=0;
    always @(posedge clk) begin
        if(start) pixels=0;
        if(valid) begin
            if(x!==pixels%640 || y!==pixels/640 ||
               rgb!=={x[7:0],y[7:0],x[7:0]^y[7:0]}) $fatal(1,"pixel %d",pixels);
            pixels=pixels+1;
        end
        if(done) begin
            if(pixels!=230400) $fatal(1,"short frame");
            frames=frames+1;
        end
        if(err) errors=errors+1;
    end
    reg [31:0] crc, fcs;
    task automatic send(input [7:0] v);
        integer i;
        begin
            for(i=0;i<8;i=i+2) begin
                @(negedge clk); crs=1; d=v[i+:2];
            end
            crc=crc ^ v;
            for(i=0;i<8;i=i+1) crc=crc[0] ? (crc>>1)^32'hedb88320 : crc>>1;
        end
    endtask
    task automatic pkt(input integer n, input bit corrupt);
        integer i;
        begin
            repeat(7) send('h55);
            send('hd5);
            crc='1;
            send(2); repeat(4) send(0); send(1);
            repeat(6) send(3);
            send('h88); send('hb5);
            send(0); send(24); send(n>>8); send(n);
            for(i=(n%2)*320;i<(n%2+1)*320;i=i+1) begin
                send(i); send(n/2); send(i^(n/2));
            end
            fcs=(~crc)^corrupt;
            repeat(4) begin send(fcs); fcs=fcs>>8; end
            @(negedge clk); crs=0; d=0;
            repeat(48) @(negedge clk);
        end
    endtask
    initial begin
        for(integer n=0;n<720;n=n+1) pkt(n,0);
        if(frames!=1 || errors!=0) $fatal(1,"initial");
        pkt(0,0); pkt(2,0); pkt(3,0);
        if(frames!=1 || errors==0) $fatal(1,"missing packet");
        errors=0;
        pkt(0,0); pkt(1,0); pkt(2,0); pkt(3,1);
        if(frames!=1 || errors!=1) $fatal(1,"CRC");
        for(integer n=0;n<720;n=n+1) pkt(n,0);
        if(frames!=2) $fatal(1,"recovery");
        $display("PASS: RGB, loss, CRC, recovery");
        $finish;
    end
endmodule
