// Show the camera pictures of the Pi on VGA. No motor outputs.
module ethernet_test(input wire clk, crs, rxerr, input wire [1:0] rxd,
    output wire refclk, rstn, txen, output wire [1:0] txd, output wire [3:0] led,
    output wire hsync, vsync, output wire [3:0] red, green, blue,
    output wire [12:0] ddr2_addr, output wire [2:0] ddr2_ba,
    output wire ddr2_ras_n, ddr2_cas_n, ddr2_we_n,
    output wire [0:0] ddr2_ck_p, ddr2_ck_n, ddr2_cke, ddr2_cs_n, ddr2_odt,
    output wire [1:0] ddr2_dm, inout wire [15:0] ddr2_dq, inout wire [1:0] ddr2_dqs_p, ddr2_dqs_n);
    wire clk100, feedback, raw, rmii, early_raw, early, ref_raw, ref200, locked;
    BUFG buf100(.I(clk),.O(clk100));
    PLLE2_BASE #(.CLKIN1_PERIOD(10.0), .CLKFBOUT_MULT(10), .CLKOUT0_DIVIDE(20),
        .CLKOUT1_DIVIDE(20), .CLKOUT1_PHASE(-45.0), .CLKOUT2_DIVIDE(5))
        pll(.CLKIN1(clk100), .CLKFBIN(feedback), .CLKFBOUT(feedback), .CLKOUT0(raw),
            .CLKOUT1(early_raw), .CLKOUT2(ref_raw), .LOCKED(locked), .PWRDWN(1'b0), .RST(1'b0));
    BUFG buf50(.I(raw),.O(rmii));
    BUFG buf200(.I(ref_raw),.O(ref200));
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

    // The memory controller makes the clock of the decoder, 81.25 MHz.
    wire ui_clk, ui_reset, calibrated;
    wire error, head_valid, take, valid, ready, done, broken;
    wire [8:0] head;
    wire [7:0] word;
    wire [10:0] line;
    wire [95:0] pixels;
    ethernet_rx rx(rmii,crs_in,rxerr_in,rxd_in,error,ui_clk,head,head_valid,take);
    jpeg decoder(ui_clk,ui_reset,head,head_valid,take,
        valid,word,line,pixels,ready,done,broken);

    // 100 MHz / 5 * 37.125 / 5 = 148.5 MHz. The PLL above cannot make it.
    wire pixel_feedback, pixel_raw, pixel_clk;
    MMCME2_BASE #(.CLKIN1_PERIOD(10.0), .DIVCLK_DIVIDE(5), .CLKFBOUT_MULT_F(37.125),
        .CLKOUT0_DIVIDE_F(5.0))
        mmcm(.CLKIN1(clk100), .CLKFBIN(pixel_feedback), .CLKFBOUT(pixel_feedback),
            .CLKOUT0(pixel_raw), .PWRDWN(1'b0), .RST(1'b0));
    BUFG pixel_buf(.I(pixel_raw),.O(pixel_clk));

    wire [26:0] app_addr;
    wire app_read, app_en, app_rdy, app_wdf_wren, app_wdf_rdy, app_rd_data_valid;
    wire [127:0] app_wdf_data, app_rd_data;
    vga screen(ui_clk,ui_reset,valid,word,line,pixels,done,ready,
        app_addr,app_read,app_en,app_rdy,app_wdf_data,app_wdf_wren,app_wdf_rdy,
        app_rd_data,app_rd_data_valid,pixel_clk,hsync,vsync,{red,green,blue});
    ddr2 memory(.ddr2_addr, .ddr2_ba, .ddr2_cas_n, .ddr2_ck_n, .ddr2_ck_p, .ddr2_cke,
        .ddr2_ras_n, .ddr2_we_n, .ddr2_dq, .ddr2_dqs_n, .ddr2_dqs_p, .ddr2_cs_n, .ddr2_dm,
        .ddr2_odt, .init_calib_complete(calibrated), .app_addr, .app_cmd({2'b00,app_read}),
        .app_en, .app_wdf_data, .app_wdf_end(app_wdf_wren), .app_wdf_mask(16'd0),
        .app_wdf_wren, .app_rd_data, .app_rd_data_end(), .app_rd_data_valid, .app_rdy,
        .app_wdf_rdy, .app_sr_req(1'b0), .app_ref_req(1'b0), .app_zq_req(1'b0),
        .app_sr_active(), .app_ref_ack(), .app_zq_ack(), .ui_clk, .ui_clk_sync_rst(ui_reset),
        .sys_clk_i(clk100), .clk_ref_i(ref200), .sys_rst(locked));

    reg [3:0] pictures=0;
    reg lost=0, failed=0;
    always @(posedge rmii) if (error) lost<=1;
    always @(posedge ui_clk) begin
        if (done) pictures<=pictures+1'b1;
        if (broken) failed<=1;
    end
    assign led={lost|failed,calibrated,rstn,pictures[3]};
endmodule
