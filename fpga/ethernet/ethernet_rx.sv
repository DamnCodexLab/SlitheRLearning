// Receive JPEG pictures over RMII, 100 Mb/s only, and buffer them for the decoder.
//
// Payload: picture number and packet number (big endian uint16), then 1024 bytes. A picture
// starts with packet 0. Bytes reach the decoder only after the check sum of their packet
// was right. After a lost or broken packet the rest of the picture is dropped, and the
// decoder finds the mark of the next one too early.
module ethernet_rx(
    input wire clk, crs, rxerr,       // 50 MHz
    input wire [1:0] rxd,
    output reg error = 0,
    input wire out_clk,               // of the decoder, faster than clk
    output reg [8:0] head,            // {mark, byte}
    output reg head_valid = 0,
    input wire take
);
    localparam DATA = 0, MARK = 1, KEEP = 2, DROP = 3;
    reg [1:0] kind;
    reg [7:0] value;
    reg strobe = 0;                   // changes with each new kind and value

    reg [7:0] shift=0;
    wire [7:0] octet = {rxd,shift[7:2]};
    reg busy=0, bad=0, ours=0, active=0;
    reg [1:0] phase=0;
    reg [10:0] pos=0;
    reg [15:0] id, seq, current, expected=0;
    reg [31:0] crc;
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
            if (ours && active) begin
                error<=1;
                active<=0;
                kind<=DROP;
                strobe<=!strobe;
            end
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
                        if (number==0) begin
                            active<=1;
                            current<=id;
                            kind<=MARK;
                            strobe<=!strobe;
                        end else if (id!=current || number!=expected) begin
                            active<=0;
                            error<=active;
                        end
                    end
                    1045: begin
                        busy<=0;
                        if (ours && active) begin
                            strobe<=!strobe;
                            if (bad || rxerr || next_crc!=32'hdebb20e3) begin
                                active<=0;
                                error<=1;
                                kind<=DROP;
                            end else begin
                                expected<=seq+1'b1;
                                kind<=KEEP;
                            end
                        end
                    end
                    default: if (pos>=18 && pos<1042 && ours && active) begin
                        kind<=DATA;
                        value<=octet;
                        strobe<=!strobe;
                    end
                endcase
            end
        end
    end

    // A new item comes every 80 ns at most, so it is stable when its strobe has crossed.
    (* ASYNC_REG = "TRUE" *) reg [2:0] sync = 0;
    wire item = sync[2] != sync[1];
    (* ram_style = "block" *) reg [8:0] memory [0:131071];
    reg [16:0] write = 0, kept = 0, read = 0;
    reg lost = 0;                     // no room: drop the rest of the picture
    wire room = write + 1'b1 != read;
    wire [16:0] read_next = read + take;
    always @(posedge out_clk) begin
        sync <= {sync[1:0], strobe};
        if (item) case (kind)
            KEEP: if (!lost) kept <= write;
            DROP: write <= kept;
            default: if (room && (kind == MARK || !lost)) begin
                memory[write] <= {kind == MARK, value};
                write <= write+1'b1;
                lost <= 0;
            end else begin
                lost <= 1;
                write <= kept;
            end
        endcase
        head <= memory[read_next];
        head_valid <= read_next != kept;
        read <= read_next;
    end
endmodule
