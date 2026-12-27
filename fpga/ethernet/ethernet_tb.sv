// Drive RMII in wire order and check the bytes for the decoder after CRC errors, lost and
// cut packets and when the buffer is full.
`timescale 1ns/1ps
module ethernet_tb;
    reg clk=0, crs=0, out_clk=0;
    reg [1:0] d=0;
    wire err, head_valid;
    wire [8:0] head;
    reg open=1;
    ethernet_rx dut(clk,crs,1'b0,d,err,out_clk,head,head_valid,head_valid && open);
    always #10 clk=!clk;
    always #6.154 out_clk=!out_clk;
    integer bytes=0, marks=0, errors=0;
    reg [7:0] picture;                // each byte is picture + its place
    always @(posedge out_clk) if(head_valid && open) begin
        if(head[8]) begin marks=marks+1; bytes=0; end
        else begin
            if(bytes==0) picture=head[7:0];
            if(head[7:0]!==8'(picture+bytes+bytes/1024)) $fatal(1,"byte %d",bytes);
            bytes=bytes+1;
        end
    end
    always @(posedge clk) if(err) errors=errors+1;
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
    task automatic pkt(input integer id, n, input bit corrupt, input integer length=1024);
        integer i;
        begin
            repeat(7) send('h55);
            send('hd5);
            crc='1;
            send(2); repeat(4) send(0); send(1);
            repeat(6) send(3);
            send('h88); send('hb5);
            send(id>>8); send(id); send(n>>8); send(n);
            for(i=0;i<length;i=i+1) send(id+n*1025+i);
            fcs=(~crc)^corrupt;
            repeat(4) begin send(fcs); fcs=fcs>>8; end
            @(negedge clk); crs=0; d=0;
            repeat(48) @(negedge clk);
        end
    endtask
    task check(input integer want_marks, want_bytes, want_errors);
        #20000                        // until the last packet is read
        if(marks!=want_marks || bytes!=want_bytes || errors!=want_errors)
            $fatal(1,"marks %d bytes %d errors %d",marks,bytes,errors);
    endtask
    initial begin
        pkt(5,1,0);                                       check(0,0,0); // joined too late
        for(integer n=0;n<4;n=n+1) pkt(6,n,0);            check(1,4096,0);
        pkt(7,0,0); pkt(7,2,0); pkt(7,3,0);               check(2,1024,1); // lost
        pkt(8,0,0); pkt(9,1,0);                           check(3,1024,2); // other picture
        pkt(10,0,0); pkt(10,1,1); pkt(10,2,0);            check(4,1024,3); // CRC
        pkt(11,0,0); pkt(11,1,0,500); pkt(11,1,0);        check(5,1024,4); // cut
        open=0;
        for(integer n=0;n<130;n=n+1) pkt(12,n,0);
        open=1;
        #2000000                                          check(6,127*1024,4); // full
        for(integer n=0;n<4;n=n+1) pkt(13,n,0);           check(7,4096,4);
        $display("PASS: bytes, loss, CRC, cut packet, full buffer, recovery");
        $finish;
    end
endmodule
