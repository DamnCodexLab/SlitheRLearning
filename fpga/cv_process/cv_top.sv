// The whole snake on one FPGA: camera pictures from the Pi come in over Ethernet, eight servo
// signals go out. No computer.
//
//   ethernet_rx -> jpeg -> pixels -> planes <-> processor <-> dwc_usb -> servos
//   packets        decode  colour,   512 cells   joints,      policy and
//                          place     at once     observation  gait (fpga/dwc)
//                                        \_________/
//                                          display -> a screen at the VGA plug, for people
module cv_top(
    input wire clk, crs, rxerr, input wire [1:0] rxd,
    output wire refclk, rstn, txen, output wire [1:0] txd,
    input wire go, swap,                   // buttons: centre, left
    input wire [7:0] switches,
    output wire [7:0] servo,
    output wire [15:0] led,
    output wire tx,                        // what was found, as text for a computer that may listen
    output wire [3:0] red, green, blue,    // the same for people: display.sv
    output wire hsync, vsync
);
    // 100 MHz to 50 MHz for Ethernet, twice as in fpga/ethernet, and 80 MHz for everything here.
    wire clk100, feedback, raw, early_raw, fast_raw, rmii, early, fast, locked;
    BUFG buf100(.I(clk), .O(clk100));
    PLLE2_BASE #(.CLKIN1_PERIOD(10.0), .CLKFBOUT_MULT(12), .CLKOUT0_DIVIDE(24), .CLKOUT1_DIVIDE(24),
        .CLKOUT1_PHASE(-45.0), .CLKOUT2_DIVIDE(15))
        pll(.CLKIN1(clk100), .CLKFBIN(feedback), .CLKFBOUT(feedback), .CLKOUT0(raw), .CLKOUT1(early_raw),
            .CLKOUT2(fast_raw), .LOCKED(locked), .PWRDWN(1'b0), .RST(1'b0));
    BUFG buf50(.I(raw), .O(rmii));
    BUFG buf_early(.I(early_raw), .O(early));
    BUFG buf_fast(.I(fast_raw), .O(fast));
    ODDR #(.DDR_CLK_EDGE("SAME_EDGE")) forward(.C(early), .CE(1'b1), .D1(1'b1), .D2(1'b0), .Q(refclk),
        .R(1'b0), .S(1'b0));
    reg [19:0] delay_count = 0;
    assign rstn = delay_count[19];
    always @(posedge rmii)
        if (!locked) delay_count <= 0;
        else if (!rstn) delay_count <= delay_count + 1'b1;
    assign txen = 0;
    assign txd = 0;
    (* IOB = "TRUE" *) reg crs_in = 0, rxerr_in = 0;
    (* IOB = "TRUE" *) reg [1:0] rxd_in = 0;
    always @(posedge rmii) {crs_in, rxerr_in, rxd_in} <= {crs, rxerr, rxd};
    (* ASYNC_REG = "TRUE" *) reg [2:0] ready = 0;
    always @(posedge fast) ready <= {ready[1:0], locked};

    wire head_valid, take;
    wire [8:0] head;
    ethernet_rx rx(rmii, crs_in, rxerr_in, rxd_in, , fast, head, head_valid, take);
    wire policy_in, policy_out;
    vision vision(fast, !ready[2], head, head_valid, take, {swap, go}, led[15:8], policy_in, policy_out, tx,
        red, green, blue, hsync, vsync);
    dwc_usb policy(.clk(clk100), .rx(policy_in), .tx(policy_out), .switches, .servo, .led(led[7:0]));
endmodule

// From the JPEG bytes to the messages for the policy.
module vision(
    input wire clk, reset,
    input wire [8:0] head, input wire head_valid, output wire take,
    input wire [1:0] buttons_raw, output wire [7:0] leds,
    output wire to_policy, input wire from_policy, output wire to_computer,
    output wire [3:0] screen_red, screen_green, screen_blue, output wire hsync, vsync);
    wire valid, done, failed;
    wire [9:0] pair;
    wire [10:0] line;
    wire [7:0] red, green, blue;
    jpeg decoder(clk, reset, head, head_valid, take, valid, pair, line, red, green, blue, done, failed);

    // One picture at a time: those that come while the last one is worked on are left out.
    reg armed = 0, arriving = 0, complete = 0, broken = 0;
    wire next_picture;
    always @(posedge clk) begin
        if (take && head[8] && armed) {armed, arriving} <= 2'b01;
        if (arriving && done) {arriving, complete} <= 2'b01;
        if (arriving && failed) {arriving, broken} <= 2'b01;
        if (next_picture || reset) {armed, arriving, complete, broken} <= {!reset, 3'b000};
    end
    wire is_green, is_red, is_disc;
    wire [8:0] x, y;
    pixels place(clk, valid && arriving, pair, line, red, green, blue, is_green, is_red, is_disc, x, y);

    wire start, busy;
    wire [15:0] command, address;
    wire [17:0] point, count, some;
    wire [26:0] sum_x, sum_y;
    wire [31:0] cells;
    wire showing, draw;
    wire [8:0] show_row;
    wire [511:0] show_green, show_red, show_disc;
    wire [5:0] draw_at;
    wire [31:0] draw_data;
    planes planes(clk, is_green, is_red, is_disc, x, y, next_picture, start, command, point, busy, count,
        sum_x, sum_y, some, address, cells, showing, show_row, show_green, show_red, show_disc);
    (* ASYNC_REG = "TRUE" *) reg [1:0] sync1 = 0, buttons = 0;
    always @(posedge clk) {buttons, sync1} <= {sync1, buttons_raw};
    processor processor(clk, reset, start, command, point, busy, count, some, sum_x, sum_y, address,
        cells, next_picture, arriving, complete, broken, buttons, leds, to_policy, to_computer, from_policy,
        draw, draw_at, draw_data);
    display display(clk, showing, show_row, show_green, show_red, show_disc, draw, draw_at, draw_data,
        screen_red, screen_green, screen_blue, hsync, vsync);
endmodule
