// Sample DPI on the falling edge. VSYNC starts blanking, DE selects active pixels.
// The first active pixel after VSYNC is (0,0).
module dpi_rx(
    input wire pclk, de, vsync,
    input wire [7:0] r, g, b,
    output reg valid = 0,
    output reg [10:0] x = 0, y = 0,
    output reg [23:0] rgb,
    output reg sync_start = 0
);
    reg prev_vs = 0;
    always @(negedge pclk) begin
        prev_vs <= vsync;
        sync_start <= vsync && !prev_vs;
        valid <= de;
        rgb <= {r,g,b};
        if (vsync) begin
            x <= 0;
            y <= 0;
        end else if (de) begin
            x <= valid ? x + 1'b1 : 0;
        end else if (valid) begin
            y <= y + 1'b1;
        end
    end
endmodule
