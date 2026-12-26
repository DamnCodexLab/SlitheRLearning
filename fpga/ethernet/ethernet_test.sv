// Standalone link check. No motor outputs.
module ethernet_test(input wire clk, crs, rxerr, input wire [1:0] rxd,
    output wire refclk, rstn, txen, output wire [1:0] txd, output wire [3:0] led);
    wire feedback, raw, rmii, locked;
    PLLE2_BASE #(.CLKIN1_PERIOD(10.0), .CLKFBOUT_MULT(10), .CLKOUT0_DIVIDE(20))
        pll(.CLKIN1(clk), .CLKFBIN(feedback), .CLKFBOUT(feedback),
            .CLKOUT0(raw), .LOCKED(locked), .PWRDWN(1'b0), .RST(1'b0));
    BUFG buf50(.I(raw),.O(rmii));
    ODDR #(.DDR_CLK_EDGE("SAME_EDGE")) forward(.C(rmii),.CE(1'b1),.D1(1'b1),
        .D2(1'b0),.Q(refclk),.R(1'b0),.S(1'b0));
    reg [19:0] delay_count=0;
    assign rstn=delay_count[19];
    always @(posedge rmii)
        if (!locked) delay_count<=0;
        else if (!rstn) delay_count<=delay_count+1'b1;
    assign txen=0;
    assign txd=0;
    wire valid, start, done, error;
    wire [9:0] x;
    wire [8:0] y;
    wire [23:0] rgb;
    ethernet_rx rx(rmii,crs,rxerr,rxd,valid,start,done,error,rgb,x,y);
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
