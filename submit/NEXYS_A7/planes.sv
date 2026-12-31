// Pictures of the floor, 512 x 320 cells of 5 mm with one bit each, and a machine that works
// on 512 cells at once: a whole row per clock cycle, 4 us for a picture at 80 MHz.
//
// Planes 0-2 are for working, 3 is the snake's green, 4 the head's red and 5 the goal's disc
// as pixels.sv finds them. One command does, for every cell:
//
//   out = (cell of `from`, or any of its 4 or 8 neighbours) and (cell of `with`)
//
// with a "not" possible at every input and at the output. That is enough for growing and
// shrinking, for taking one spot out of many and for walking along the body step by step.
// It also counts the cells it has set and adds up their coordinates, so the middle of a cross
// section of the snake costs no time of its own.
module planes(
    input wire clk,
    input wire is_green, is_red, is_disc,   // from pixels.sv
    input wire [8:0] px, py,
    input wire clear,                  // forget planes 3 to 5; `busy` until done
    input wire start,
    input wire [15:0] command,         // see below
    input wire [17:0] point,           // {y, x} for a command with bit 15
    output wire busy,
    output reg [17:0] count = 0,
    output reg [26:0] sum_x = 0, sum_y = 0,
    output reg [17:0] some = 0,        // {y, x} of one of the cells counted
    input wire [15:0] address,         // while not busy: {plane, y, 32 cells}
    output reg [31:0] data,            // two cycles later
    output wire showing,               // for display.sv: a command reads row `show_row` of the colours
    output wire [8:0] show_row,
    output wire [511:0] show_green, show_red, show_disc
);
    localparam ROWS = 320;
    reg [15:0] c = 0;
    wire [1:0] into = c[1:0];
    wire [2:0] from = c[4:2], with_ = c[7:5];
    wire use_with = c[8], not_with = c[9], near4 = c[10], near8 = c[11];
    wire not_from = c[12], not_grown = c[13], only_new = c[14], one_cell = c[15];

    // ------------------------------------------------ memories
    reg running = 0;
    reg [8:0] row = 0;
    wire [8:0] read_row = running ? row : address[12:4];
    wire [511:0] q [0:7];
    reg [511:0] result;
    reg write = 0;
    reg [8:0] write_row;
    for (genvar p = 0; p < 3; p = p+1) begin : work
        (* ram_style = "block" *) reg [511:0] memory [0:511];
        initial for (integer i = 0; i < 512; i = i+1) memory[i] = 0;
        reg [511:0] out;
        always @(posedge clk) begin
            if (write && into == p) memory[write_row] <= result;
            out <= memory[read_row];
        end
        assign q[p] = out;
    end
    // The colours are written bit by bit and read 32 bits at a time: 16 memories, side by side.
    reg [13:0] wipe = 0;
    reg wiping = 1;
    for (genvar p = 0; p < 3; p = p+1) begin : seen
        wire set = p == 0 ? is_green : p == 1 ? is_red : is_disc;
        for (genvar b = 0; b < 16; b = b+1) begin : strip
            wire hit = wiping || (set && px[8:5] == b);
            wire [31:0] out;
            strip_memory memory(clk, hit, wiping ? wipe : {py, px[4:0]}, !wiping, read_row, out);
            assign q[3+p][32*b +: 32] = out;
        end
    end
    assign {q[6], q[7]} = 0;
    always @(posedge clk) begin
        if (wiping) {wiping, wipe} <= {wipe != 14'h3fff, wipe + 14'd1};
        if (clear) {wiping, wipe} <= {1'b1, 14'd0};
    end
    reg [6:0] pick;
    always @(posedge clk) begin
        pick <= {address[15:13], address[3:0]};
        data <= q[pick[6:4]][32*pick[3:0] +: 32];
    end

    // ------------------------------------------------ three rows and what becomes of them
    // Outside the picture is "not set", after `not_from`.
    reg [511:0] above, here, below, mask, mask_next;
    reg reading = 0, on0 = 0, on1 = 0;
    reg [8:0] at, at0, at1;
    wire [511:0] around = here | here << 1 | here >> 1;
    wire [511:0] sides = above | below;
    wire [511:0] grown = (near4 | near8 ? around | sides : here)
                       | (near8 ? sides << 1 | sides >> 1 : 512'd0);
    wire [511:0] kept = ({512{not_grown}} ^ grown) & (use_with ? {512{not_with}} ^ mask : {512{1'b1}});
    reg [511:0] counted;
    always @(posedge clk) begin
        if (start) begin
            c <= command;
            running <= 1;
            row <= 0;
        end else if (running) begin
            row <= row + 1'b1;
            if (row == ROWS) running <= 0;             // one row more, to push the last one through
        end
        reading <= running;
        at <= row;
        // The row that arrives now lies below the one worked on next.
        if (reading) begin
            below <= at < ROWS ? q[from] ^ {512{not_from}} : 512'd0;
            here <= below;
            above <= at < 2 ? 512'd0 : here;
            mask_next <= q[with_];
            mask <= mask_next;
        end
        on0 <= reading && at != 0;
        at0 <= at - 1'b1;
        write <= on0;
        write_row <= at0;
        result <= one_cell ? (at0 == point[17:9] ? 512'd1 << point[8:0] : 512'd0) : kept;
        counted <= one_cell ? 512'd0 : kept & ~(only_new ? here : 512'd0);
        on1 <= on0;
        at1 <= at0;
    end

    // ------------------------------------------------ count, sum of x and one x of a row
    // A tree: each knot adds two halves. Registers after every third level.
    wire [9:0] n;
    wire [17:0] s;
    wire [8:0] first;
    wire any;
    row_sum tree(clk, counted, n, s, first, any);
    reg [2:0] on = 0;
    reg [8:0] at2, at3, at4;
    reg begun = 0;
    always @(posedge clk) begin
        on <= {on[1:0], on1};
        {at2, at3, at4} <= {at1, at2, at3};
        begun <= start;
        if (begun) {count, sum_x, sum_y} <= 0;
        else if (on[2]) begin
            count <= count + n;
            sum_x <= sum_x + s;
            sum_y <= sum_y + n * at4;
            if (any) some <= {at4, first};
        end
    end
    assign busy = start || running || reading || on0 || on1 || on != 0 || wiping;
    assign showing = reading && at < ROWS;
    assign show_row = at;
    assign {show_green, show_red, show_disc} = {q[3], q[4], q[5]};
endmodule

// 16384 x 1 to write and 512 x 32 to read: one block RAM of 18 Kbit.
module strip_memory(input wire clk, write, input wire [13:0] a, input wire d,
                    input wire [8:0] row, output reg [31:0] q);
    (* ram_style = "block" *) reg memory [0:16383];
    initial for (integer i = 0; i < 16384; i = i+1) memory[i] = 0;
    always @(posedge clk) if (write) memory[a] <= d;
    always @(posedge clk) for (integer i = 0; i < 32; i = i+1) q[i] <= memory[{row, i[4:0]}];
endmodule

// How many bits are set, the sum of their places and the lowest place, three cycles later.
module row_sum(input wire clk, input wire [511:0] bits,
               output wire [9:0] n, output wire [17:0] s, output wire [8:0] first, output wire any);
    for (genvar level = 0; level <= 9; level = level+1) begin : l
        localparam KNOTS = 512 >> level;
        wire [9:0] n [0:KNOTS-1];
        wire [17:0] s [0:KNOTS-1];
        wire [8:0] f [0:KNOTS-1];
        for (genvar k = 0; k < KNOTS; k = k+1) begin : knot
            if (level == 0) begin
                assign n[k] = bits[k];
                assign s[k] = 0;
                assign f[k] = 0;
            end else begin
                localparam HALF = 1 << (level-1);
                // As wide as this level needs, so that the rest of the bits disappears.
                wire [level:0] count = l[level-1].n[2*k] + l[level-1].n[2*k+1];
                wire [2*level-1:0] sum = l[level-1].s[2*k] + l[level-1].s[2*k+1] + (l[level-1].n[2*k+1] << (level-1));
                wire [level-1:0] low = l[level-1].n[2*k] != 0 ? l[level-1].f[2*k] : l[level-1].f[2*k+1] + HALF;
                if (level % 3 == 0) begin
                    reg [level:0] count_r;
                    reg [2*level-1:0] sum_r;
                    reg [level-1:0] low_r;
                    always @(posedge clk) {count_r, sum_r, low_r} <= {count, sum, low};
                    assign n[k] = count_r;
                    assign s[k] = sum_r;
                    assign f[k] = low_r;
                end else begin
                    assign n[k] = count;
                    assign s[k] = sum;
                    assign f[k] = low;
                end
            end
        end
    end
    assign n = l[9].n[0];
    assign s = l[9].s[0];
    assign first = l[9].f[0];
    assign any = n != 0;
endmodule
