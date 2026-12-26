// RMII 100 Mb/s only. Pixels are speculative until frame_ok pulses.
// A new packet zero resets accumulation even after a missing packet.
module ethernet_rx #(parameter [15:0] PACKETS=720)(
    input wire clk, crs, rxerr,
    input wire [1:0] rxd,
    output reg valid=0, frame_start=0, frame_ok=0, error=0,
    output reg [23:0] rgb,
    output reg [9:0] x,
    output reg [8:0] y
);
    reg [7:0] shift=0;
    wire [7:0] octet = {rxd,shift[7:2]};
    reg busy=0, bad=0, ours=0, active=0;
    reg [1:0] phase=0, channel=0;
    reg [9:0] pos=0;
    reg [15:0] id, seq, current, expected=0;
    reg [31:0] crc;
    reg [15:0] rg;
    reg [9:0] col;
    reg [2:0] idle=0;
    function automatic [31:0] update(input [31:0] c, input [7:0] data);
        integer i;
        begin
            update=c;
            for(i=0;i<8;i=i+1)
                update=(update>>1) ^ ((update[0]^data[i]) ? 32'hedb88320 : 0);
        end
    endfunction
    wire [31:0] next_crc=update(crc,octet);
    wire [15:0] number={seq[15:8],octet};
    always @(posedge clk) begin
        shift <= octet;
        valid <= 0;
        frame_start <= 0;
        frame_ok <= 0;
        error <= 0;
        // CRS_DV may toggle on the trailing dibits of a buffered packet.
        if (crs) idle <= 0;
        else if (idle < 4) idle <= idle+1'b1;
        if (!busy) begin
            // Search at dibit resolution because CRS may precede the preamble.
            if (crs && octet==8'hd5) begin
                busy<=1;
                phase<=0;
                pos<=0;
                crc<='1;
                bad<=0;
                ours<=0;
            end
        end else if (idle==4 && !crs) begin
            busy<=0;
            if (ours) begin error<=1; active<=0; end
        end else begin
            if (rxerr) bad<=1;
            phase<=phase+1'b1;
            if (phase==3) begin
                pos<=pos+1'b1;
                crc<=next_crc;
                case(pos)
                    0: ours<=octet==2;
                    1,2,3,4: if (octet!=0) ours<=0;
                    5: if (octet!=1) ours<=0;
                    12: if (octet!=8'h88) ours<=0;
                    13: if (octet!=8'hb5) ours<=0;
                    14: id[15:8]<=octet;
                    15: id[7:0]<=octet;
                    16: seq[15:8]<=octet;
                    17: if (ours) begin
                        seq[7:0]<=octet;
                        col<=number[0] ? 320 : 0;
                        channel<=0;
                        if (number==0) begin
                            frame_start<=1;
                            error<=active;
                            active<=1;
                            current<=id;
                        end else if (!active || id!=current || number!=expected) begin
                            active<=0;
                            error<=1;
                        end
                    end
                    981: begin
                        busy<=0;
                        if (ours && active) begin
                            if (bad || rxerr || next_crc!=32'hdebb20e3) begin
                                active<=0;
                                error<=1;
                            end else if (seq==PACKETS-16'd1) begin
                                active<=0;
                                frame_ok<=1;
                            end else expected<=seq+1'b1;
                        end
                    end
                    default: if (pos>=18 && pos<978 && ours && active) begin
                        if (channel==2) begin
                            valid<=1;
                            rgb<={rg,octet};
                            x<=col;
                            y<=seq[9:1];
                            col<=col+1'b1;
                            channel<=0;
                        end else begin
                            rg<={rg[7:0],octet};
                            channel<=channel+1'b1;
                        end
                    end
                endcase
            end
        end
    end
endmodule
