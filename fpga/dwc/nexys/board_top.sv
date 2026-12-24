module board_top(input wire clk, btnc, sw0, output wire pass_led, fail_led);
    `include "dimensions.svh"

    // Divide the board oscillator by 16 for the single-stage policy datapath.
    reg [2:0] divider = 0;
    reg policy_clk = 0;
    always @(posedge clk) begin
        divider <= divider + 1'b1;
        if (&divider) policy_clk <= ~policy_clk;
    end

    (* ASYNC_REG = "TRUE" *) reg [1:0] reset_sync = 2'b11, fault_sync = 0;
    always @(posedge policy_clk) begin
        reset_sync <= {reset_sync[0], btnc};
        fault_sync <= {fault_sync[0], sw0};
    end

    reg [OBS_BITS-1:0] inputs [0:VECTORS-1];
    reg [ACTION_BITS-1:0] expected [0:VECTORS-1];
    initial begin
        $readmemh("inputs.hex", inputs);
        $readmemh("outputs.hex", expected);
    end
    localparam LOAD=0, SEND=1, CHECK=2, PASS=3, FAIL=4;
    reg [2:0] state;
    reg [$clog2(VECTORS)-1:0] index;
    reg [OBS_BITS-1:0] obs;
    reg [ACTION_BITS-1:0] reference;
    wire [ACTION_BITS-1:0] action;
    wire valid;
    (* DONT_TOUCH = "yes" *) dwc_policy policy(
        .clk(policy_clk), .rst(reset_sync[1]), .in_valid(state == SEND),
        .obs(obs), .action(action), .out_valid(valid)
    );

    assign pass_led = state == PASS;
    assign fail_led = state == FAIL;
    always @(posedge policy_clk) begin
        if (reset_sync[1]) begin
            index <= 0;
            state <= LOAD;
        end else case (state)
            LOAD: begin
                obs <= inputs[index];
                // SW0 flips only bit zero of the last reference for the negative control.
                reference <= expected[index] ^ (fault_sync[1] && index == VECTORS-1);
                state <= SEND;
            end
            SEND: state <= CHECK;
            CHECK: begin
                if (!valid || action != reference) state <= FAIL;
                else if (index == VECTORS-1) state <= PASS;
                else begin
                    index <= index + 1'b1;
                    state <= LOAD;
                end
            end
            PASS, FAIL: state <= state;
            default: state <= FAIL;
        endcase
    end
endmodule
