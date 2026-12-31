// What the circuit sees and what the program made of it, on a screen at the VGA plug: 800 x 600
// points at 60 Hz, a point every second cycle of the 80 MHz. Nothing here is needed to walk.
//
//   The floor from above, three points for two cells of 5 mm: the cells in the snake's green,
//   the head's red and the disc's colour as the last whole picture gave them, on the floor and
//   its strips. The camera's own picture is not kept anywhere, so it cannot be shown.
//   On it up to 24 marks, discs and rings, which the program places. A later one covers an
//   earlier one.
//
// The program writes words, see firmware/main.cpp:
//   0-23      a mark: colour {red, green, blue} << 27 | ring << 26 | radius << 20 | y << 10 | x,
//             in points of the screen; colour 0 is no mark
//   32-47     eight rectangles of two words: y << 10 | x of the corner top left, then of the
//             one bottom right. The first is the floor, the others are strips.
module display(
    input wire clk,
    input wire showing,                    // planes.sv reads a row of the colours for a command
    input wire [8:0] show_row,
    input wire [511:0] show_green, show_red, show_disc,
    input wire draw,                       // processor.sv
    input wire [5:0] draw_at,
    input wire [31:0] draw_data,
    (* IOB = "TRUE" *) output reg [3:0] red = 0, green = 0, blue = 0,
    (* IOB = "TRUE" *) output reg hsync = 0, vsync = 0
);
    localparam LEFT = 20, TOP = 60, WIDTH = 759, HEIGHT = 480;        // the floor's window: 506 x 320 cells
    localparam [11:0] SNAKE = 12'h080, HEAD = 12'hF22, DISC = 12'hFC0, STRIP = 12'hB85, FLOOR = 12'h223;

    // ------------------------------------------------ where the beam is
    // VESA 800 x 600 at 60 Hz: 1056 x 628 points with the pauses, both pulses positive.
    reg tick = 0;
    reg [10:0] h = 0;
    reg [9:0] v = 0;
    reg [8:0] cell_x = 0, cell_y = 0;      // of the point: 0 0 1, 2 2 3, ...
    reg [1:0] third_x = 0, third_y = 0;
    always @(posedge clk) begin
        tick <= !tick;
        if (tick) begin
            h <= h == 1055 ? 11'd0 : h + 1'b1;
            third_x <= h == LEFT-1 || third_x == 2 ? 2'd0 : third_x + 1'b1;
            if (h == LEFT-1) cell_x <= 0;
            else if (third_x != 0) cell_x <= cell_x + 1'b1;
            if (h == 1055) begin
                v <= v == 627 ? 10'd0 : v + 1'b1;
                third_y <= v == TOP-1 || third_y == 2 ? 2'd0 : third_y + 1'b1;
                if (v == TOP-1) cell_y <= 0;
                else if (third_y != 0) cell_y <= cell_y + 1'b1;
            end
        end
    end
    // Every part below takes five cycles from here to the colour of its point.
    reg [5:1] on = 0, line_pulse = 0, picture_pulse = 0, window = 0;
    always @(posedge clk) begin
        on <= {on[4:1], h < 800 && v < 600};
        line_pulse <= {line_pulse[4:1], h >= 840 && h < 968};
        picture_pulse <= {picture_pulse[4:1], v >= 601 && v < 605};
        window <= {window[4:1], h >= LEFT && h < LEFT + WIDTH && v >= TOP && v < TOP + HEIGHT};
    end

    // ------------------------------------------------ the colours of the last picture
    // A cell is 1 for green, 2 for red and 3 for the disc. Every command of the program passes
    // over all rows once, after the picture is whole: that is when they are copied, a row per
    // cycle. The screen reads the row of its line and takes one cell of it.
    (* ram_style = "block" *) reg [1023:0] kept [0:511];
    initial for (integer i = 0; i < 512; i = i+1) kept[i] = 0;
    reg store = 0;
    reg [8:0] store_row;
    reg [1023:0] passing, row;
    reg [3:0] part;
    reg [4:0] place1, place2;
    reg [31:0] low, high;
    reg [1:0] cell3, cell4, cell5;
    always @(posedge clk) begin
        store <= showing;
        store_row <= show_row;
        passing <= {show_red | show_disc, (show_green & ~show_red) | show_disc};
        if (store) kept[store_row] <= passing;
        row <= kept[cell_y];
        {part, place1, place2} <= {cell_x, place1};
        low <= row[32*part +: 32];
        high <= row[512 + 32*part +: 32];
        cell3 <= {high[place2], low[place2]};
        {cell4, cell5} <= {cell3, cell4};
    end

    // ------------------------------------------------ marks
    // A point belongs to a mark if the square of its distance lies between two bounds.
    wire [5:0] radius = draw_data[25:20];
    wire [11:0] smaller = (radius - 1'b1) * (radius - 1'b1), larger = (radius + 1'b1) * (radius + 1'b1);
    wire [11:0] filled = radius * radius + radius;
    wire [2:0] marks [0:24];               // the colour of the marks before this one; the last has all
    assign marks[0] = 0;
    for (genvar m = 0; m < 24; m = m+1) begin : mark
        reg [9:0] x = 0, y = 0;
        reg [11:0] least = 0, most = 0;
        reg [2:0] colour = 0;
        always @(posedge clk) if (draw && draw_at == m) begin
            {colour, y, x} <= {draw_data[29:27], draw_data[19:0]};
            {least, most} <= draw_data[26] ? {smaller, larger} : {12'd0, filled};
        end
        reg signed [11:0] dx, dy;
        reg [4:0] ax, ay;
        reg near2, near3, hit;
        reg [10:0] distance;
        wire [11:0] wide = dx < 0 ? -dx : dx, tall = dy < 0 ? -dy : dy;
        always @(posedge clk) begin
            dx <= $signed({1'b0, h}) - $signed({2'b0, x});
            dy <= $signed({2'b0, v}) - $signed({2'b0, y});
            {ax, ay} <= {wide[4:0], tall[4:0]};
            near2 <= wide < 32 && tall < 32;
            distance <= ax * ax + ay * ay;
            near3 <= near2;
            hit <= near3 && colour != 0 && distance >= least && distance <= most;
        end
        assign marks[m+1] = hit ? colour : marks[m];
    end
    reg [2:0] mark5;
    always @(posedge clk) mark5 <= marks[24];

    // ------------------------------------------------ the floor and its strips
    reg [7:0] covered = 0;
    for (genvar r = 0; r < 8; r = r+1) begin : rectangle
        reg [9:0] x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        always @(posedge clk) begin
            if (draw && draw_at == 32 + 2*r) {y0, x0} <= draw_data[19:0];
            if (draw && draw_at == 33 + 2*r) {y1, x1} <= draw_data[19:0];
            covered[r] <= h >= x0 && h < x1 && v >= y0 && v < y1;
        end
    end
    reg [5:2] on_floor = 0, on_strip = 0;
    always @(posedge clk) begin
        on_floor <= {on_floor[4:2], covered[0]};
        on_strip <= {on_strip[4:2], |covered[7:1]};
    end

    // ------------------------------------------------ what lies on top
    always @(posedge clk) begin
        {red, green, blue} <= !on[5] ? 12'd0
            : mark5 != 0 ? {{4{mark5[2]}}, {4{mark5[1]}}, {4{mark5[0]}}}
            : window[5] && cell5 != 0 ? (cell5 == 1 ? SNAKE : cell5 == 2 ? HEAD : DISC)
            : on_strip[5] ? STRIP : on_floor[5] ? FLOOR : 12'd0;
        hsync <= line_pulse[5];
        vsync <= picture_pulse[5];
    end
endmodule
