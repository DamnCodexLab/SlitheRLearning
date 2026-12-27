// Store pictures through a slow memory and check the 1080p timing and every pixel. An
// incomplete picture must not show.
`timescale 1ns/1ps
module vga_tb;
    reg clk=0, pixel_clk=0, reset=1;
    always #6.154 clk=!clk;
    always #3.367 pixel_clk=!pixel_clk;
    reg valid=0, done=0;
    reg [7:0] word=0;
    reg [10:0] line=0;
    reg [95:0] pixels;
    wire ready, app_read, app_en, wren, hs, vs;
    wire [26:0] addr;
    wire [127:0] wdata;
    wire [11:0] rgb;
    reg rdy=0, wrdy=0, rvalid=0;
    reg [127:0] rdata;
    vga dut(clk,reset,valid,word,line,pixels,done,ready,addr,app_read,app_en,rdy,wdata,wren,wrdy,
        rdata,rvalid,pixel_clk,hs,vs,rgb);

    // Memory: data before its command, answers in order 25 cycles after the command.
    reg [127:0] memory [0:(1<<21)-1];
    reg [127:0] data[$], answer[$];
    reg [24:0] due=0;
    always @(posedge clk) begin
        rdy<=$urandom_range(3)!=0;
        wrdy<=$urandom_range(3)!=0;
        due<={due[23:0],app_en && rdy && app_read};
        if(wren && wrdy) data.push_back(wdata);
        if(app_en && rdy) begin
            if(app_read) answer.push_back(memory[addr[23:3]]);
            else begin
                if(data.size()==0) $fatal(1,"command before its data");
                memory[addr[23:3]]=data.pop_front();
            end
        end
        rvalid<=due[24];
        if(due[24]) rdata<=answer.pop_front();
    end

    function automatic [11:0] colour(input integer picture, x, y);
        colour = 12'(x*7+y*13+picture*1000);
    endfunction
    task automatic store(input integer picture, lines);
        for(integer y=0;y<lines;y=y+1) for(integer w=0;w<240;w=w+1) begin
            while(!ready) @(negedge clk);
            valid=1; word=w; line=y;
            for(integer i=0;i<8;i=i+1) pixels[12*i +: 12]=colour(picture,8*w+i,y);
            @(negedge clk);
            valid=0;
            @(negedge clk);
        end
    endtask
    task automatic frame(input integer picture); // from the start of a vertical sync
        integer x, y;
        begin
            @(posedge vs);
            for(integer n=0;n<2200*1125;n=n+1) begin
                @(negedge pixel_clk);
                x=n%2200;
                y=(1084+n/2200)%1125;
                if(hs!==(x>=2008 && x<2052)) $fatal(1,"hsync %d",n);
                if(vs!==(y>=1084 && y<1089)) $fatal(1,"vsync %d",n);
                if(rgb!==(x<1920 && y<1080 ? colour(picture,x,y) : 12'd0))
                    $fatal(1,"pixel %d %d: %h",x,y,rgb);
            end
        end
    endtask
    initial begin
        repeat(10) @(negedge clk);
        reset=0;
        store(1,1080);
        done=1; @(negedge clk); done=0;
        store(2,100);                 // never complete
        frame(1);
        $display("PASS: 1080p timing, one picture, incomplete picture hidden");
        $finish;
    end
endmodule
