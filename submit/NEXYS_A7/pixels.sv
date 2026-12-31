// Camera pixels to cells of the floor, one pair of pixels per clock cycle.
//
// Two things happen to each pair at the same time: its colour is compared with the snake's
// green, the head's red and the envelope of the goal's disc, and its place on the floor is looked up. The place comes from a
// table with a node every 32 pixels, interpolated between the four around the pair. The table
// holds lens and perspective together, so nothing has to be straightened first and no picture
// has to be stored. export.py writes it.
module pixels(
    input wire clk,
    input wire valid,
    input wire [9:0] pair,
    input wire [10:0] line,
    input wire [7:0] red, green, blue,
    output reg is_green = 0, is_red = 0, is_disc = 0,
    output reg [8:0] x, y              // cell, y counted from the far border
);
    // ------------------------------------------------ colour: the HSV ranges of tracker.py
    // with the divisions multiplied out. Hue in OpenCV's half degrees.
    reg [7:0] r1, g1, b1, high, low, r2, g2, b2, high2;
    reg [7:0] range;
    reg signed [8:0] br, rg, gb;
    reg signed [14:0] d;
    reg green_hue, red_hue, disc_hue, green_grey, red_grey, disc_grey;
    always @(posedge clk) begin
        {r1, g1, b1} <= {red, green, blue};
        high <= red >= green ? (red >= blue ? red : blue) : (green >= blue ? green : blue);
        low <= red <= green ? (red <= blue ? red : blue) : (green <= blue ? green : blue);

        range <= high - low;
        high2 <= high;
        br <= $signed({1'b0, b1}) - $signed({1'b0, r1});
        rg <= $signed({1'b0, r1}) - $signed({1'b0, g1});
        gb <= $signed({1'b0, g1}) - $signed({1'b0, b1});
        {r2, g2, b2} <= {r1, g1, b1};

        // Hue 38-100: green is the largest and hue >= 38, or blue is and hue <= 100.
        green_hue <= r2 != high2 && (g2 == high2 ? 15*br >= -11*$signed({7'd0, range})
                                                 : 3*rg <= -2*$signed({7'd0, range}));
        // Hue 164-179 and 0-10: red is the largest.
        red_hue <= r2 == high2 && 20*gb <= 7*$signed({7'd0, range}) && 20*gb >= -11*$signed({7'd0, range});
        // Hue 12-24, as inference/vision.py takes the disc: red is the largest.
        disc_hue <= r2 == high2 && 5*gb >= 2*$signed({7'd0, range}) && 5*gb <= 4*$signed({7'd0, range});
        green_grey <= 17*range < 4*high2 || high2 < 30;     // saturation 60, value 30
        red_grey <= 17*range < 5*high2 || high2 < 140;      // saturation 75, value 140
        disc_grey <= 17*range < 6*high2 || high2 < 120;     // saturation 90, value 120
    end

    // ------------------------------------------------ place
    // Four memories: nodes with even and odd column and row. So all four are read at once.
    wire [5:0] i = pair[9:4], j = line[10:5];
    reg signed [15:0] node_x [0:3], node_y [0:3];    // cells * 32
    for (genvar b = 0; b < 4; b = b+1) begin : bank
        localparam [0:0] B0 = b % 2, B1 = b / 2;
        (* ram_style = "block" *) reg [31:0] memory [0:1023];
        initial $readmemh(b == 0 ? "map0.hex" : b == 1 ? "map1.hex" : b == 2 ? "map2.hex" : "map3.hex", memory);
        wire [5:0] column = i + (i[0] != B0), row = j + (j[0] != B1);
        always @(posedge clk) {node_x[b], node_y[b]} <= memory[{row[5:1], column[5:1]}];
    end
    function automatic signed [15:0] between(input signed [15:0] a, b, input [4:0] part); // of 32
        reg signed [22:0] step;
        begin
            step = (b - a) * $signed({1'b0, part});
            between = a + ((step + 16) >>> 5);
        end
    endfunction
    reg [4:0] part_i, part_j, part_j2;
    reg odd_i, odd_j, odd_j2;
    reg signed [15:0] x_top, x_bottom, y_top, y_bottom, x3, y3;
    reg [3:0] on = 0;
    always @(posedge clk) begin
        part_i <= {pair[3:0], 1'b0};
        part_j <= line[4:0];
        {odd_i, odd_j} <= {i[0], j[0]};
        // Row j is in the odd memories if j is odd, and so on.
        x_top    <= between(node_x[{odd_j, odd_i}], node_x[{odd_j, !odd_i}], part_i);
        x_bottom <= between(node_x[{!odd_j, odd_i}], node_x[{!odd_j, !odd_i}], part_i);
        y_top    <= between(node_y[{odd_j, odd_i}], node_y[{odd_j, !odd_i}], part_i);
        y_bottom <= between(node_y[{!odd_j, odd_i}], node_y[{!odd_j, !odd_i}], part_i);
        part_j2 <= part_j;
        x3 <= between(x_top, x_bottom, part_j2);
        y3 <= between(y_top, y_bottom, part_j2);

        on <= {on[2:0], valid};
        x <= x3[13:5];
        y <= y3[13:5];
        is_green <= on[2] && green_hue && !green_grey && x3[15:14] == 0 && y3 >= 0 && y3 < 320*32;
        is_red <= on[2] && red_hue && !red_grey && x3[15:14] == 0 && y3 >= 0 && y3 < 320*32;
        is_disc <= on[2] && disc_hue && !disc_grey && x3[15:14] == 0 && y3 >= 0 && y3 < 320*32;
    end
endmodule
