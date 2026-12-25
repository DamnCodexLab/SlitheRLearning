// The whole snake behind the USB cable of a Nexys A7, as small as we could make it: this
// file runs the DWC policy, gait.sv turns its actions into the movement of eight servos.
//
// A gait lasts 0.5 s, so there is time to work through the policy with one comparator
// instead of building all of it side by side. All tables sit in three block RAMs, in the
// order they are used, so that one counter (pc) walks through observation, both LUT layers
// and action tables. fpga/dwc/usb_board.py writes and describes them. The tables end where
// the memory of gait.sv begins, so pc then walks on through the state of the gait.
//
// Messages, 1 Mbaud, 8N1. fpga/dwc/usb_link.py is the other end.
//   computer: command, 256 observations, check byte that makes the sum of all bytes zero
//             command 0xA4 only answers, 0xA5 also stops the snake, 0xA6 also walks with
//             the actions. Without 0xA6 for a second the snake stops by itself.
//   FPGA:     4 actions (int16), a zero, 12 words of the gait (gait.py: STATE), a zero,
//             the sum of all these bytes
// Numbers are little-endian. An observation is its quantized value + 32768; a model with
// fewer than 256 uses the last ones.
// A message with a wrong sum gets no answer. After a broken one the computer sends zeros
// until this side must be waiting for a command again; there is no timeout here.
module dwc_usb #(parameter BIT = 100) (   // clock cycles per bit
    input wire clk, rx,
    output reg tx = 1,
    input wire [7:0] switches,
    output wire [7:0] servo, led
);
    localparam IDLE = 0, RECEIVE = 1, CHECK = 2, FETCH = 3, INPUT = 4, WAIT = 5, LOW = 6,
               HIGH = 7, TABLE = 8, ACTION_LOW = 9, ACTION_HIGH = 10, STATE = 11, SUM = 12, DONE = 13;
    reg [3:0] state = IDLE;

    // ------------------------------------------------ memory: port A walks, port B looks up
    // One array per block RAM. Written as a single one, Vivado needs half as many again.
    (* ram_style = "block" *) reg [8:0] memory0 [0:4095], memory1 [0:4095], memory2 [0:4095];
    initial begin
        $readmemh("program0.hex", memory0);
        $readmemh("program1.hex", memory1);
        $readmemh("program2.hex", memory2);
    end
    reg [13:0] pc = 0;
    reg [8:0] code0, code1, code2;
    wire [8:0] code3;                     // of the gait
    reg [1:0] block = 0;
    reg [8:0] value;                      // a byte of the observation
    reg [7:0] which;                      // the observation the current input looks at
    wire go;                              // nothing is being sent or received
    wire rx_now;
    wire [7:0] received;
    wire read = go && state != WAIT, write = state == RECEIVE;
    // Bit 8 is a marker, see usb_board.py.
    wire [8:0] code = block[1] ? (block[0] ? code3 : code2) : block[0] ? code1 : code0;

    always @(posedge clk) if (read) begin
        if (write) begin
            memory0[pc[11:0]] <= {1'b0, received};
            code0 <= {1'b0, received};
        end else code0 <= memory0[pc[11:0]];
    end
    always @(posedge clk) if (read) begin
        code1 <= memory1[pc[11:0]];
        code2 <= memory2[pc[11:0]];
        block <= pc[13:12];
    end
    always @(posedge clk) value <= memory0[{3'b0, which, state == LOW}];

    // ------------------------------------------------ the policy
    reg hunting = 1;                      // for a command
    reg walk = 0, stop = 0;               // the command
    reg second = 0;                       // layer
    reg [2:0] actions = 0;                // found so far
    reg [2:0] n = 0;                      // input 0..5 or table byte 0..7 of a LUT
    reg [5:0] address = 0;                // of the LUT
    reg [6:0] count = 0;                  // ones in the group, then steps through its table
    reg low_greater = 0;
    reg [255:0] first = 0;                // outputs of the first layer, newest at 0
    reg [7:0] sum = 0;

    wire greater = {value[7:0], low_greater} > {code[7:0], 1'b0};
    wire [7:0] total = (state == CHECK && hunting ? 8'd0 : sum) + code[7:0];
    wire out = code[address[2:0]];
    wire found = state == TABLE && n == address[5:3];
    wire action = (state == ACTION_LOW || state == ACTION_HIGH) && count == 64;
    wire answer = action || state == STATE;
    wire shift = state == HIGH || (state == INPUT && code[8]);
    wire restart = state == DONE || (state == CHECK && (hunting || (pc[9] && total != 0)));

    always @(posedge clk) if (go) begin
        if (restart) pc <= 0;
        else if (state != IDLE && state != RECEIVE && state != WAIT) pc <= pc + 1'b1;

        if (state == CHECK || answer) sum <= total;
        if (state == CHECK) hunting <= hunting ? code[7:2] != 6'b101001 : pc[9];
        if (state == CHECK && hunting) {walk, stop} <= code[1:0];

        if (state == INPUT) begin
            which <= code[7:0];
            second <= code[8];
        end
        low_greater <= state == LOW && greater;
        if (shift) address <= {state == HIGH ? greater : first[code[7:0]], address[5:1]};
        if (shift || state == TABLE) n <= shift && n == 5 ? 3'd0 : n + 1'b1;
        if (found && !second) first <= {first[254:0], out};

        if (state == FETCH) actions <= 0;
        else if (state == ACTION_HIGH && action) actions <= actions + 1'b1;
        if (state == ACTION_HIGH && code[8]) count <= 0;
        else if (state == ACTION_HIGH || (found && second && out)) count <= count + 1'b1;

        case (state)
            IDLE:        if (!rx_now) state <= RECEIVE;
            RECEIVE:     state <= CHECK;
            CHECK:       state <= !hunting && pc[9] && total == 0 ? FETCH : IDLE;
            FETCH:       state <= INPUT;
            INPUT:       state <= !code[8] ? WAIT : n == 5 ? TABLE : INPUT;
            WAIT:        state <= LOW;
            LOW:         state <= HIGH;
            HIGH:        state <= n == 5 ? TABLE : INPUT;
            TABLE:       if (n == 7) state <= code[8] ? ACTION_LOW : INPUT;
            ACTION_LOW:  state <= ACTION_HIGH;
            ACTION_HIGH: state <= !code[8] ? ACTION_LOW : actions[2] ? STATE : INPUT;
            STATE:       if (code[8]) state <= SUM;
            SUM:         state <= DONE;
            default:     state <= IDLE;
        endcase
    end

    // ------------------------------------------------ the gait
    // Actions go to words 12-15 behind the start of its state, and the time left to walk to
    // word 28: the byte with the marker is 0, the one after it 0x7F. See gait.py.
    wire tell = go && (walk && (action || state == SUM) || stop && state == STATE && code[8]);
    gait gait(.clk(clk), .switches(switches), .servo(servo), .read(read), .write(tell),
              .address(tell ? {actions[2], 2'b11, actions[1:0], 1'b1, state != ACTION_LOW} : pc[6:0]),
              .data(code[7:0]), .code(code3));
    assign led = servo;

    // ------------------------------------------------ one bit counter for both directions
    (* ASYNC_REG = "TRUE" *) reg [1:0] rx_sync = 2'b11;
    assign rx_now = rx_sync[1];
    reg [$clog2(BIT)-1:0] clocks = 0;
    reg [3:0] bits = 0;                   // left to send or receive
    reg [8:0] data = 0;                   // least significant bit first
    wire listening = state == IDLE || state == RECEIVE;
    wire send = go && (answer || state == SUM);
    wire tick = clocks == BIT - 1;
    assign go = bits == 0;
    assign received = data[7:0];

    always @(posedge clk) begin
        rx_sync <= {rx_sync[0], rx};
        // Half a bit ahead while waiting for a start bit, to read bits in their middle.
        if (go) clocks <= state == IDLE ? BIT / 2 : 0;
        else clocks <= tick ? 0 : clocks + 1'b1;

        if (send || (state == IDLE && go && !rx_now)) bits <= 10;
        else if (!go && tick) bits <= bits - 1'b1;

        if (send) data <= {1'b1, state == SUM ? sum : code[7:0]};
        else if (!go && tick) data <= {rx_now, data[8:1]};

        if (listening) tx <= 1;
        else if (send) tx <= 0;
        else if (!go && tick) tx <= data[0];
    end
endmodule
