// Keep the latest 640x360 picture and show it on VGA at 1280x720, 60 Hz.
// Every pixel is drawn 2x2. Two pictures do not fit in the block RAM, so a new
// one replaces the old one while it is on the screen.
module vga(
    input wire wclk, we,
    input wire [9:0] wx,
    input wire [8:0] wy,
    input wire [11:0] wrgb,
    input wire clk, // 74.25 MHz
    (* IOB = "TRUE" *) output reg hsync=0, vsync=0,
    (* IOB = "TRUE" *) output reg [11:0] rgb=0
);
    (* ram_style = "block" *) reg [11:0] memory [0:640*360-1];

    reg write=0;
    reg [17:0] waddr;
    reg [11:0] wdata;
    always @(posedge wclk) begin
        write<=we;
        waddr<=wy*18'd640+wx;
        wdata<=wrgb;
        if (write) memory[waddr]<=wdata;
    end

    // CEA-861 720p: 1650 x 750 in total, both sync pulses high.
    reg [10:0] h=0;
    reg [9:0] v=0;
    reg [17:0] raddr;
    reg [11:0] read, pixel;
    reg [2:0] hs=0, vs=0, active=0; // as late as the picture from the memory
    always @(posedge clk) begin
        h<=h==1649 ? 11'd0 : h+1'b1;
        if (h==1649) v<=v==749 ? 10'd0 : v+1'b1;
        raddr<=v[9:1]*18'd640+h[10:1];
        read<=memory[raddr];
        pixel<=read;
        hs<={hs[1:0],h>=1390 && h<1430};
        vs<={vs[1:0],v>=725 && v<730};
        active<={active[1:0],h<1280 && v<720};
        hsync<=hs[2];
        vsync<=vs[2];
        rgb<=active[2] ? pixel : 12'd0;
    end
endmodule
