// LED0 toggles every eight frames. LED1 checks timing, LED2 checks RGB.
// LED3 latches any failure after the first complete frame until reprogramming.
module dpi_test(
    input wire pclk, hsync, vsync, de,
    input wire [7:0] r, g, b,
    output wire [3:0] led
);
    wire valid, sync_start;
    wire [10:0] x, y;
    wire [23:0] rgb;
    dpi_rx rx(pclk, de, vsync, r, g, b, valid, x, y, rgb, sync_start);

    reg [3:0] frames = 0;
    reg locked = 0, timing_ok = 0, pattern_ok = 0, failed = 0;
    reg bad_line = 0, bad_rgb = 0, prev_valid = 0, prev_hs = 0;
    reg [21:0] ticks = 0;
    reg [11:0] line_ticks = 0;
    reg [10:0] lines = 0, pulses = 0;
    reg [10:0] last_x = 0;
    wire good = !bad_line && lines == 1080 && pulses == 1125 && ticks == 2474999;
    assign led = {failed, pattern_ok, timing_ok, frames[3]};

    always @(negedge pclk) begin
        prev_valid <= valid;
        prev_hs <= hsync;
        line_ticks <= line_ticks + 1'b1;
        if (hsync && !prev_hs) line_ticks <= 0;
        if (sync_start) begin
            if (locked) begin
                frames <= frames + 1'b1;
                timing_ok <= good;
                pattern_ok <= good && !bad_rgb;
                failed <= failed || !good || bad_rgb;
            end
            locked <= 1;
            ticks <= 0;
            pulses <= 0;
            lines <= 0;
            bad_line <= 0;
            bad_rgb <= 0;
        end else begin
            ticks <= ticks + 1'b1;
            if (hsync && !prev_hs) begin
                pulses <= pulses + 1'b1;
                if (pulses != 0 && line_ticks != 2199) bad_line <= 1;
            end
            if (valid) begin
                last_x <= x;
                if (rgb != {x[7:0], y[7:0], x[7:0] ^ y[7:0]}) bad_rgb <= 1;
            end
            if (prev_valid && !valid) begin
                lines <= lines + 1'b1;
                if (last_x != 1919) bad_line <= 1;
            end
        end
    end
endmodule
