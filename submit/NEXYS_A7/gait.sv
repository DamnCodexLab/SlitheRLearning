// Moves eight servos: the gait generator of the snake, its safety rules and the pulses.
//
// This replaces the Arduino. Instead of a circuit per joint, one multiplier runs a fixed
// list of instructions from a block RAM again and again, once per 20 ms:
//
//   p = (nothing, p, p if negative or p if not) + (word[x] - word[y]) * factor
//
// fpga/dwc/gait.py writes and explains the list. It never branches. Two instructions
// count p down to zero and so make the pulse of a servo and the pause after it; that is
// why no timer is needed and why the servos take turns.
//
// The same block RAM holds a sine table (words 0-511), the instructions (512-959) and the
// variables (960-1023). Its second port belongs to dwc_usb.sv, which writes the actions
// of the policy and reads the state of the gait there, byte by byte.
module gait (
    input wire clk,
    input wire [7:0] switches,            // up: turn this joint 20 degrees left, to check the wiring
    output reg [7:0] servo = 0,           // servo[0] is joint 1, at the head
    input wire read, write,
    input wire [6:0] address,
    input wire [7:0] data,
    output wire [8:0] code
);
    // A variable has 25 bits. Bit 8 of a byte is a marker for dwc_usb.sv, never part of it.
    wire [9:0] a;
    wire [35:0] q;
    reg signed [47:0] p = 0;
    wire [35:0] result = {1'b0, p[40:33], 1'b0, p[32:25], 1'b0, p[24:17], 1'b0, p[16], 7'b0};
    wire signed [24:0] word = {q[34:27], q[25:18], q[16:9], q[7]};
    wire save;
    gait_memory memory(.clk(clk), .save(save), .a(a), .result(result), .q(q),
                       .read(read), .write(write), .address({5'b11111, address}), .data({1'b0, data}), .code(code));

    // ------------------------------------------------ eight clock cycles per instruction
    localparam SINE = 1, PAUSE = 2, PULSE = 3, SWITCH = 4, LAST = 5;   // what; 0: nothing special
    reg [2:0] cycle = 0;
    reg [8:0] pc = 0;
    reg [1:0] keep = 0;                   // of p: 0 nothing, 1 all, 2 if negative, 3 if not
    reg store = 0;                        // afterwards, in word y
    reg [2:0] what = 0;
    reg [5:0] y = 0;                      // its low bits also name the servo or switch
    reg signed [17:0] factor = 0;
    reg signed [24:0] left = 0, right = 0, difference = 0;
    reg signed [42:0] product = 0;
    reg [1:0] up = 0;                     // the switch, synchronized

    wire counting = what[2:1] == PAUSE / 2 && !p[47];
    wire kept = keep[1] ? p[47] ^ keep[0] : keep[0];
    assign save = cycle == 7 && store;

    // After SINE comes an instruction of the table: its factor is the sine of p.
    assign a = cycle == 0 ? (what == SINE ? {1'b0, p[40:32]} : {1'b1, pc})
             : {4'b1111, cycle == 1 ? q[29:24] : y};                   // x, then y

    integer joint;
    always @(posedge clk) begin
        if (cycle != 6 || !counting) cycle <= cycle + 1'b1;
        if (cycle == 0 && what != SINE) pc <= pc + 1'b1;
        if (cycle == 7 && what == LAST) pc <= 0;

        if (cycle == 1) {keep, store, what} <= q[35:30];
        if (cycle == 1) y <= q[23:18];
        if (cycle == 1) factor <= q[17:0];
        if (cycle == 2) left <= word;
        if (cycle == 3) right <= word;
        difference <= left - right;
        product <= difference * factor;
        if (cycle == 6 && (what != SWITCH || up[1])) p <= (kept ? p : 48'sd0) + product;

        up <= {up[0], switches[y[2:0]]};
        for (joint = 0; joint < 8; joint = joint + 1)
            servo[joint] <= cycle == 6 && what == PULSE && !p[47] && y[2:0] == joint;
    end
endmodule

// 1024 x 36 on one side and the same bits as 4096 x 9 on the other. Vivado only finds the
// block RAM as long as it does not see which inputs are constant, hence keep_hierarchy.
(* keep_hierarchy = "yes" *) module gait_memory (
    input wire clk, save, read, write,
    input wire [9:0] a,
    input wire [35:0] result,
    output reg [35:0] q,
    input wire [11:0] address,
    input wire [8:0] data,
    output reg [8:0] code
);
    (* ram_style = "block" *) reg [8:0] memory [0:4095];
    initial $readmemh("gait.hex", memory);
    integer i;
    reg [1:0] lane;
    always @(posedge clk)
        for (i = 0; i < 4; i = i + 1) begin
            lane = i;
            q[9*i +: 9] <= memory[{a, lane}];
            if (save) memory[{a, lane}] <= result[9*i +: 9];
        end
    always @(posedge clk) if (read) begin
        code <= memory[address];
        if (write) memory[address] <= data;
    end
endmodule
