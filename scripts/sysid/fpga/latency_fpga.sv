// Time the camera route into the FPGA: ethernet_test without any change, and around it a light
// that switches at random times and a report on every decoded picture. One clock times both
// ends. scripts/sysid/latency_fpga.py is the other end of the cable and explains the result.
//
// Message, 1 Mbaud, 8N1, little-endian, after every complete picture, or after 0.4 s
// without one:
//   "LED!", time now, time of the last switch (uint32, clock cycles), {picture, light on},
//   the green of 17 rows of 32 tiles (uint16), the byte that makes the sum of all bytes zero
// A tile is the sum over 64 x 64 pixels of 4 bits. The last two of a row are not in the picture.
module latency_fpga #(parameter BIT = 81, HOLD = 26, QUIET = 25) (  // 81.25 MHz / 1 Mbaud
    input wire clk, crs, rxerr, input wire [1:0] rxd,
    output wire refclk, rstn, txen, output wire [1:0] txd, output wire [3:0] led,
    output wire hsync, vsync, output wire [3:0] red, green, blue,
    output wire [12:0] ddr2_addr, output wire [2:0] ddr2_ba,
    output wire ddr2_ras_n, ddr2_cas_n, ddr2_we_n,
    output wire [0:0] ddr2_ck_p, ddr2_ck_n, ddr2_cke, ddr2_cs_n, ddr2_odt,
    output wire [1:0] ddr2_dm, inout wire [15:0] ddr2_dq, inout wire [1:0] ddr2_dqs_p, ddr2_dqs_n,
    output wire [5:0] light, output reg tx = 1);
    ethernet_test route(.*);
    wire ui_clk = route.ui_clk;
    wire valid = route.valid, done = route.done;
    wire [7:0] word = route.word;
    wire [10:0] line = route.line;
    wire [95:0] pixels = route.pixels;

    // ------------------------------------------------ the light, on or off for 0.8 to 1.7 s
    reg [31:0] now = 0, switched = 0;
    reg [30:0] noise = 1;
    reg [HOLD:0] left = 0;
    reg on = 0;
    assign light = {6{on}};
    always @(posedge ui_clk) begin
        now <= now+1'b1;
        noise <= {noise[29:0], noise[30]^noise[27]};
        left <= left-1'b1;
        if (left == 0) begin
            left <= {1'b1, noise[HOLD-1:0]};
            on <= !on;
            switched <= now;
        end
    end

    // ------------------------------------------------ brightness, one bank fills, one is sent
    (* ram_style = "block" *) reg [15:0] tiles [0:2047];
    initial for (integer i = 0; i < 2048; i = i+1) tiles[i] = 0;
    reg bank = 0, add = 0, first;
    reg [9:0] tile;
    reg [6:0] eight;                      // pixels
    reg [15:0] read, send;
    reg [10:0] place = 0;                 // {tile, high byte} to send
    always @(posedge ui_clk) begin
        add <= valid;                     // at most every fourth cycle
        tile <= {line[10:6], word[7:3]};
        first <= line[5:0] == 0 && word[2:0] == 0;
        eight <= pixels[4+:4] + pixels[16+:4] + pixels[28+:4] + pixels[40+:4]
               + pixels[52+:4] + pixels[64+:4] + pixels[76+:4] + pixels[88+:4];
        read <= tiles[valid ? {bank, line[10:6], word[7:3]} : {!bank, place[10:1]}];
        if (add) tiles[{bank, tile}] <= (first ? 16'd0 : read) + eight;
        else send <= read;
        if (done) bank <= !bank;
    end

    // ------------------------------------------------ the message
    localparam HEADER = 13, SIZE = HEADER + 2*17*32 + 1;
    reg [QUIET-1:0] quiet = 0;
    reg [8*HEADER-1:0] header;
    reg [10:0] n = SIZE;
    reg [7:0] sum;
    reg [8:0] shift;
    reg [3:0] bits = 0;
    reg [6:0] clocks = 0;
    wire [7:0] data = n < HEADER ? header[7:0] : n == SIZE-1 ? -sum : place[0] ? send[15:8] : send[7:0];
    always @(posedge ui_clk) begin
        quiet <= quiet+1'b1;
        if (done || &quiet) begin         // a picture cuts off a message without one
            quiet <= 0;
            header <= {6'd0, done, on, switched, now, "!DEL"};
            n <= 0;
            place <= 0;
            sum <= 0;
            tx <= 1;
            shift <= '1;
            bits <= 10;                   // a pause, so that the start bit is found
            clocks <= 0;
        end else if (bits != 0) begin
            clocks <= clocks == BIT-1 ? 7'd0 : clocks+1'b1;
            if (clocks == BIT-1) begin
                {shift, tx} <= {1'b1, shift};
                bits <= bits-1'b1;
            end
        end else if (n != SIZE) begin
            tx <= 0;
            shift <= {1'b1, data};
            bits <= 10;
            sum <= sum+data;
            header <= header >> 8;
            n <= n+1'b1;
            if (n >= HEADER) place <= place+1'b1;
        end
    end
endmodule
