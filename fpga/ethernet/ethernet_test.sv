// Show the pictures from the Pi on VGA and check the link. No motor outputs.
module ethernet_test(input wire clk, crs, rxerr, input wire [1:0] rxd,
    output wire refclk, rstn, txen, output wire [1:0] txd, output wire [3:0] led,
    output wire hsync, vsync, output wire [3:0] red, green, blue);
    wire feedback, raw, rmii, early_raw, early, locked;
    PLLE2_BASE #(.CLKIN1_PERIOD(10.0), .CLKFBOUT_MULT(10), .CLKOUT0_DIVIDE(20),
        .CLKOUT1_DIVIDE(20), .CLKOUT1_PHASE(-45.0))
        pll(.CLKIN1(clk), .CLKFBIN(feedback), .CLKFBOUT(feedback),
            .CLKOUT0(raw), .CLKOUT1(early_raw), .LOCKED(locked), .PWRDWN(1'b0), .RST(1'b0));
    BUFG buf50(.I(raw),.O(rmii));
    // The PHY answers up to 15 ns after its clock. Sent 2.5 ns early, the answer is
    // stable at the rising edge of rmii.
    BUFG buf_early(.I(early_raw),.O(early));
    ODDR #(.DDR_CLK_EDGE("SAME_EDGE")) forward(.C(early),.CE(1'b1),.D1(1'b1),
        .D2(1'b0),.Q(refclk),.R(1'b0),.S(1'b0));
    reg [19:0] delay_count=0;
    assign rstn=delay_count[19];
    always @(posedge rmii)
        if (!locked) delay_count<=0;
        else if (!rstn) delay_count<=delay_count+1'b1;
    assign txen=0;
    assign txd=0;
    (* IOB = "TRUE" *) reg crs_in=0, rxerr_in=0;
    (* IOB = "TRUE" *) reg [1:0] rxd_in=0;
    always @(posedge rmii) {crs_in,rxerr_in,rxd_in}<={crs,rxerr,rxd};
    wire valid, start, done, error;
    wire [9:0] x;
    wire [8:0] y;
    wire [23:0] rgb;
    ethernet_rx rx(rmii,crs_in,rxerr_in,rxd_in,valid,start,done,error,rgb,x,y);

    // 100 MHz / 5 * 37.125 / 10 = 74.25 MHz. The PLL above cannot make it.
    wire pixel_feedback, pixel_raw, pixel_clk;
    MMCME2_BASE #(.CLKIN1_PERIOD(10.0), .DIVCLK_DIVIDE(5), .CLKFBOUT_MULT_F(37.125),
        .CLKOUT0_DIVIDE_F(10.0))
        mmcm(.CLKIN1(clk), .CLKFBIN(pixel_feedback), .CLKFBOUT(pixel_feedback),
            .CLKOUT0(pixel_raw), .PWRDWN(1'b0), .RST(1'b0));
    BUFG pixel_buf(.I(pixel_raw),.O(pixel_clk));
    vga screen(rmii,valid,x,y,{rgb[23:20],rgb[15:12],rgb[7:4]},
        pixel_clk,hsync,vsync,{red,green,blue});

    reg [3:0] frames=0;
    reg mismatch=0, pattern_ok=0, failed=0;
    always @(posedge rmii) begin
        if (start) mismatch<=0;
        if (valid && rgb!={x[7:0],y[7:0],x[7:0]^y[7:0]}) mismatch<=1;
        if (error) failed<=1;
        if (done) begin
            frames<=frames+1'b1;
            pattern_ok<=!mismatch;
        end
    end
    assign led={failed,pattern_ok,rstn,frames[3]};
endmodule
