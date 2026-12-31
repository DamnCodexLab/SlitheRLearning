// The small processor (AMD MicroBlaze V, RISC-V with float) and what it can reach. It never
// touches a pixel: it gives commands to planes.sv, turns about 200 numbers per picture into
// the eight joints and the 80 values of the observation, and hands these to the policy.
//
//   0x00000000  64 KB of memory for the program and its data
//   0x80000000  registers, one per word:
//               0 w: command for planes.sv        r: bit 0 busy
//               1 w: point {y, x}                 r: cells counted
//               2 w: wait for the next picture    r: sum of x
//               3 w: LEDs                         r: sum of y
//               4 w: byte to the policy           r: {y, x} of one of the cells
//               5 w: byte to the computer         r: microseconds
//               6                                 r: {left button, centre button, sending to the
//                  computer, sending to the policy, broken, complete, picture arriving}
//               7                                 r: {new, byte} from the policy; reading takes it
//   0x90000000  the planes, 32 cells per word: plane << 15 | y << 6 | word << 2
//   0xA0000000  w: the words of display.sv
module processor #(parameter MHZ = 80) (
    input wire clk, reset,
    output reg start = 0,
    output reg [15:0] command,
    output reg [17:0] point,
    input wire busy,
    input wire [17:0] count, some,
    input wire [26:0] sum_x, sum_y,
    output wire [15:0] address,
    input wire [31:0] cells,
    output reg next_picture = 0,
    input wire arriving, complete, broken,
    input wire [1:0] buttons,
    output reg [7:0] leds = 0,
    output wire to_policy, to_computer,
    input wire from_policy,
    output reg draw = 0,
    output reg [5:0] draw_at,
    output reg [31:0] draw_data
);
    wire [31:0] instruction_address, data_address, data_write;
    reg [31:0] instruction, loaded;
    wire instruction_strobe, data_strobe, reads, writes;
    wire [3:0] lanes;
    reg instruction_ready = 0, data_ready = 0, data_wait = 0;
    core core(.Clk(clk), .Reset(reset), .Interrupt(1'b0), .Interrupt_Address(32'd0), .Interrupt_Ack(),
        .Instr_Addr(instruction_address), .Instr(instruction), .IFetch(), .I_AS(instruction_strobe),
        .IReady(instruction_ready), .IWAIT(1'b0), .ICE(1'b0), .IUE(1'b0),
        .Data_Addr(data_address), .Data_Read(loaded), .Data_Write(data_write), .D_AS(data_strobe),
        .Read_Strobe(reads), .Write_Strobe(writes), .DReady(data_ready), .DWait(data_wait),
        .DCE(1'b0), .DUE(1'b0), .Byte_Enable(lanes));

    // ------------------------------------------------ memory
    (* ram_style = "block" *) reg [31:0] memory [0:16383];
    initial $readmemh("firmware.hex", memory);
    reg [31:0] from_memory, from_outside;
    reg outside = 0;
    always @* loaded = outside ? from_outside : from_memory;
    always @(posedge clk) if (instruction_strobe) instruction <= memory[instruction_address[15:2]];
    wire near = data_strobe && !data_address[31];
    always @(posedge clk) if (near) begin
        for (integer i = 0; i < 4; i = i+1)
            if (writes && lanes[i]) memory[data_address[15:2]][8*i +: 8] <= data_write[8*i +: 8];
        from_memory <= memory[data_address[15:2]];
    end

    // ------------------------------------------------ registers and planes
    reg [16:0] at = 0;                    // {plane, word}, or the register in the low bits
    assign address = at[15:0];
    reg [4:0] coming = 0;                 // a read takes five cycles, as the planes need some
    wire write_register = data_strobe && writes && data_address[31:28] == 8;
    wire [2:0] register = data_address[4:2];
    reg [31:0] now = 0;
    reg [6:0] cycle = 0;
    wire sending_policy, sending_computer, fresh;
    wire [7:0] heard;
    reg unread = 0;
    reg [7:0] letter;
    wire take = coming[3] && at[16] && at[2:0] == 7;
    always @(posedge clk) begin
        instruction_ready <= instruction_strobe && !reset;
        data_ready <= (near && !reset) || (data_strobe && writes && data_address[31]) || coming[3];
        data_wait <= (data_strobe && reads && data_address[31]) || (coming != 0 && !coming[3]);
        coming <= {coming[3:0], data_strobe && reads && data_address[31]};
        if (data_strobe) outside <= data_address[31];
        if (data_strobe) at <= data_address[28] ? {1'b0, data_address[17:2]} : {14'h2000, register};
        if (!at[16]) from_outside <= cells;
        else case (at[2:0])
            0: from_outside <= busy;
            1: from_outside <= count;
            2: from_outside <= sum_x;
            3: from_outside <= sum_y;
            4: from_outside <= some;
            5: from_outside <= now;
            6: from_outside <= {buttons, sending_computer, sending_policy, broken, complete, arriving};
            7: from_outside <= {unread, letter};
        endcase
        start <= write_register && register == 0;
        next_picture <= write_register && register == 2;
        if (write_register && register == 0) command <= data_write[15:0];
        if (write_register && register == 1) point <= data_write[17:0];
        if (write_register && register == 3) leds <= data_write[7:0];
        draw <= data_strobe && writes && data_address[31:28] == 4'hA;
        if (data_strobe) {draw_at, draw_data} <= {data_address[7:2], data_write};
        cycle <= cycle == MHZ-1 ? 7'd0 : cycle + 1'b1;
        if (cycle == MHZ-1) now <= now + 1'b1;
        if (take) unread <= 0;
        if (fresh) {unread, letter} <= {1'b1, heard};
    end

    // Both at 1 Mbaud. The policy circuit has its own serial port and is used as it is.
    send #(MHZ) policy_out(clk, write_register && register == 4, data_write[7:0], sending_policy, to_policy);
    send #(MHZ) computer_out(clk, write_register && register == 5, data_write[7:0], sending_computer, to_computer);
    receive #(MHZ) policy_in(clk, from_policy, fresh, heard);
endmodule

module send #(parameter BIT = 80) (
    input wire clk, start, input wire [7:0] data, output wire busy, output wire line);
    reg [9:0] bits = '1;
    reg [3:0] left = 0;
    reg [6:0] clocks = 0;
    assign busy = left != 0;
    assign line = bits[0];
    always @(posedge clk)
        if (start) begin
            bits <= {1'b1, data, 1'b0};
            left <= 10;
            clocks <= 0;
        end else if (busy) begin
            clocks <= clocks == BIT-1 ? 7'd0 : clocks + 1'b1;
            if (clocks == BIT-1) begin
                bits <= {1'b1, bits[9:1]};
                left <= left - 1'b1;
            end
        end
endmodule

module receive #(parameter BIT = 80) (
    input wire clk, line, output reg fresh = 0, output reg [7:0] data);
    (* ASYNC_REG = "TRUE" *) reg [1:0] sync = 2'b11;
    reg [3:0] left = 0;
    reg [6:0] clocks = 0;
    always @(posedge clk) begin
        sync <= {sync[0], line};
        fresh <= 0;
        if (left == 0) begin
            clocks <= BIT/2;               // so that a bit is read in its middle
            if (!sync[1]) left <= 10;
        end else begin
            clocks <= clocks == BIT-1 ? 7'd0 : clocks + 1'b1;
            if (clocks == BIT-1) begin
                left <= left - 1'b1;
                if (left > 1 && left < 10) data <= {sync[1], data[7:1]};
                if (left == 1) fresh <= sync[1];
            end
        end
    end
endmodule
