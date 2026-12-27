// Keep the pictures in the DDR2 memory and show the latest one on VGA at 1920x1080, 60 Hz.
// Three pictures: one on the screen, the latest complete one and the one being received. A
// new picture shows from the top of the screen, and one that never completes never shows.
module vga(
    input wire clk, reset,            // of the memory controller
    input wire valid,                 // eight pixels from the decoder
    input wire [7:0] word,
    input wire [10:0] line,
    input wire [95:0] pixels,
    input wire done,
    output wire ready,
    output reg [26:0] app_addr,       // memory controller, 128 bits per command
    output reg app_read, app_en = 0,
    input wire app_rdy,
    output reg [127:0] app_wdf_data,
    output reg app_wdf_wren = 0,
    input wire app_wdf_rdy,
    input wire [127:0] app_rd_data,
    input wire app_rd_data_valid,
    input wire pixel_clk,             // 148.5 MHz
    (* IOB = "TRUE" *) output reg hsync = 0, vsync = 0,
    (* IOB = "TRUE" *) output reg [11:0] rgb = 0
);
    // ------------------------------------------------------- from the decoder to the memory
    (* ram_style = "distributed" *) reg [115:0] waiting [0:31]; // {end of picture, line, word, pixels}
    reg [4:0] in = 0, out = 0;
    wire [4:0] level = in - out;
    wire [115:0] next = waiting[out];
    assign ready = level < 28;
    reg [1:0] step = 0;               // hand over the data, wait, then the command

    reg [1:0] filling = 1, latest = 0, shown = 0;
    reg any = 0;                      // a picture has arrived

    // The screen asks for a line while it draws the one before.
    reg ask = 0;
    reg [10:0] ask_line = 0;
    (* ASYNC_REG = "TRUE" *) reg [2:0] asked = 0;
    wire fetch = asked[2] != asked[1];
    wire [1:0] shown_next = fetch && ask_line == 0 ? latest : shown;
    reg [10:0] fetch_line;
    reg [7:0] left = 0, arrived = 0;  // commands to give, words that came back
    (* ram_style = "block" *) reg [95:0] lines [0:511];

    always @(posedge clk) begin
        if (valid || done) begin
            waiting[in] <= {done, line, word, pixels};
            in <= in+1'b1;
        end
        if (app_wdf_rdy) app_wdf_wren <= 0;
        if (app_rdy) app_en <= 0;
        if (step == 0 && in != out) begin
            if (next[115]) begin
                latest <= filling;
                filling <= 2'd3 - filling - shown_next; // the third one
                any <= 1;
                out <= out+1'b1;
            end else begin
                app_wdf_data <= {32'd0, next[95:0]};
                app_wdf_wren <= 1;
                step <= 1;
            end
        end
        if (step == 1 && app_wdf_rdy) step <= 2;
        if (!app_en || app_rdy) begin
            if (left != 0) begin
                app_en <= 1;
                app_read <= 1;
                app_addr <= {3'd0, shown, fetch_line, 8'd240-left, 3'd0};
                left <= left-1'b1;
            end else if (step == 2) begin
                app_en <= 1;
                app_read <= 0;
                app_addr <= {3'd0, filling, next[114:96], 3'd0};
                out <= out+1'b1;
                step <= 0;
            end
        end
        if (app_rd_data_valid) begin
            lines[{fetch_line[0], arrived}] <= app_rd_data[95:0];
            arrived <= arrived+1'b1;
        end
        asked <= {asked[1:0], ask};
        shown <= shown_next;
        if (fetch) begin
            fetch_line <= ask_line;
            left <= 240;
            arrived <= 0;
        end
        if (reset) begin
            in <= 0;
            out <= 0;
            step <= 0;
            left <= 0;
            app_en <= 0;
            app_wdf_wren <= 0;
            any <= 0;
        end
    end

    // CEA-861 1080p: 2200 x 1125 in total, both sync pulses high.
    reg [11:0] h = 0;
    reg [10:0] v = 0;
    reg [95:0] read1, read2;
    reg [2:0] at1, at2;
    reg [11:0] pixel;
    reg [2:0] hs = 0, vs = 0, active = 0; // as late as the picture from the memory
    (* ASYNC_REG = "TRUE" *) reg [1:0] on = 0;
    always @(posedge pixel_clk) begin
        h <= h == 2199 ? 12'd0 : h+1'b1;
        if (h == 2199) v <= v == 1124 ? 11'd0 : v+1'b1;
        if (h == 0 && (v < 1079 || v == 1124)) begin
            ask <= !ask;
            ask_line <= v == 1124 ? 11'd0 : v+1'b1;
        end
        on <= {on[0], any};
        read1 <= lines[{v[0], h[10:3]}];
        read2 <= read1;
        at1 <= h[2:0];
        at2 <= at1;
        pixel <= read2[12*at2 +: 12];
        hs <= {hs[1:0], h >= 2008 && h < 2052};
        vs <= {vs[1:0], v >= 1084 && v < 1089};
        active <= {active[1:0], h < 1920 && v < 1080 && on[1]};
        hsync <= hs[2];
        vsync <= vs[2];
        rgb <= active[2] ? pixel : 12'd0;
    end
endmodule
