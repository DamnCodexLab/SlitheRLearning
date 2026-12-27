// Decode the JPEG pictures of the camera: baseline, 4:2:2, standard Huffman tables.
//
// The stream starts every picture with a mark, then 128 bytes of quantization tables and
// the entropy coded data. sender.cpp removes the headers and the stuffed zero bytes, and
// adds a few zeros behind, so that the last code is always followed by 27 more bits.
//
// Blocks come as Y left, Y right, Cb, Cr: one MCU of 16 x 8 pixels. Three stages with two
// buffers between each work at the same time: Huffman codes -> coefficients -> samples ->
// pixels. The last two take 32 cycles per block, the first 3 cycles per symbol.
module jpeg #(parameter COLUMNS = 120, ROWS = 135) (   // size in MCUs
    input wire clk, reset,
    input wire [8:0] head,            // {mark, byte}
    input wire head_valid,
    output reg take,
    output reg valid = 0,             // eight pixels, the leftmost in the lowest bits
    output reg [7:0] word,
    output reg [10:0] line,
    output reg [95:0] pixels,
    input wire ready,                 // room for this word and one more
    output reg done = 0, broken = 0   // a complete picture; one that ended too early
);
    // ------------------------------------------------------------------- Huffman tables
    // ITU T.81 annex K.3. Table 0: DC luma, 1: AC luma, 2: DC chroma, 3: AC chroma.
    function automatic integer codes(input integer t, n); // how many codes have n bits
        reg [127:0] list;
        begin
            case (t)
                0: list = 128'h00010501010101010100000000000000;
                1: list = 128'h0002010303020403050504040000017d;
                2: list = 128'h00030101010101010101010000000000;
                default: list = 128'h00020102040403040705040400010277;
            endcase
            codes = list[8*(16-n) +: 8];
        end
    endfunction
    function automatic integer behind(input integer t, n); // first n-bit number after them
        integer i;
        begin
            behind = 0;
            for (i = 1; i <= n; i = i+1) behind = 2*behind + codes(t, i);
        end
    endfunction
    function automatic integer offset(input integer t, n); // symbol address - code
        integer i;
        begin
            offset = t == 0 ? 0 : t == 1 ? 12 : t == 2 ? 174 : 186;
            for (i = 1; i < n; i = i+1) offset = offset + codes(t, i);
            offset = offset - 2*behind(t, n-1);
        end
    endfunction
    localparam [0:348*8-1] SYMBOLS = {
        96'h000102030405060708090a0b,
        256'h01020300041105122131410613516107227114328191a1082342b1c11552d1f0,
        256'h2433627282090a161718191a25262728292a3435363738393a43444546474849,
        256'h4a535455565758595a636465666768696a737475767778797a83848586878889,
        256'h8a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5,
        256'hc6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8,
        16'hf9fa,
        96'h000102030405060708090a0b,
        256'h000102031104052131061241510761711322328108144291a1b1c109233352f0,
        256'h156272d10a162434e125f11718191a262728292a35363738393a434445464748,
        256'h494a535455565758595a636465666768696a737475767778797a828384858687,
        256'h88898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3,
        256'hc4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8,
        16'hf9fa};
    reg [7:0] symbols [0:347];
    initial for (integer i = 0; i < 348; i = i+1) symbols[i] = SYMBOLS[8*i +: 8];
    wire [16:0] limit [0:3][1:16];
    wire [8:0] start [0:3][1:16];
    for (genvar t = 0; t < 4; t = t+1)
        for (genvar n = 1; n <= 16; n = n+1) begin
            assign limit[t][n] = behind(t, n) << (16-n);
            assign start[t][n] = offset(t, n);
        end

    localparam [0:64*6-1] ZIGZAG = { // {row, column} of the k-th coefficient
        48'o0001102011020312, 48'o2130403122130405, 48'o1423324150605142,
        48'o3324150607162534, 48'o4352617071625344, 48'o3526172736455463,
        48'o7273645546374756, 48'o6574756657677677};

    // ------------------------------------------------------------ codes to coefficients
    localparam IDLE = 0, QUANT = 1, CODE = 2, SYMBOL = 3, VALUE = 4, FINISH = 5;
    reg [2:0] state = IDLE;
    reg [47:0] bits;                  // the next one on the left
    reg [5:0] count = 0;
    reg [6:0] q;
    (* ram_style = "distributed" *) reg [7:0] quant [0:127];
    reg [1:0] block;                  // Y, Y, Cb, Cr
    reg [5:0] k;                      // coefficient, 0 is DC
    reg [6:0] column;
    reg [7:0] row;
    reg signed [11:0] last_dc [0:2];   // DC of the last block of Y, Cb, Cr
    reg [4:0] length;
    reg [7:0] symbol;
    reg [10:0] tail;                  // the bits behind the code

    wire fill = (state == CODE || state == SYMBOL) && count <= 40 && head_valid && !head[8];
    always @* case (state)
        IDLE: take = head_valid;
        QUANT: take = head_valid && !head[8];
        default: take = fill;
    endcase
    wire clear = state == IDLE && head_valid && head[8];

    wire [1:0] table_now = {block[1], k != 0};
    reg [4:0] found;
    always @* begin
        found = 16;
        for (integer n = 15; n > 0; n = n-1)
            if ({1'b0, bits[47:32]} < limit[table_now][n]) found = n;
    end
    wire [15:0] code = bits[47:32] >> (16-length);
    wire [8:0] address = code[8:0] + start[table_now][length];
    wire [47:0] rest = bits << length;

    wire [3:0] run = symbol[7:4], size = symbol[3:0];
    wire [4:0] used = length + size;
    wire [11:0] ones = (12'd1 << size) - 1'b1;
    wire signed [11:0] number = (tail >> (11-size)) - (tail[10] ? 12'd0 : ones);
    wire [1:0] component = block[1] ? block-1'b1 : 2'd0;
    wire signed [11:0] dc = last_dc[component] + number;
    wire [5:0] position = k == 0 ? 6'd0 : k + run;
    wire write = k == 0 || size != 0;
    wire last = k != 0 && (size == 0 ? run != 15 : position == 63);

    // Two buffers of 64 coefficients, a memory per row. A coefficient without its bit in
    // `present` is zero, so that nothing has to be erased.
    reg [1:0] full = 0;
    reg fill_bank = 0, use_bank = 0;
    reg [63:0] present [0:1];
    reg write1 = 0, last1 = 0, bank1, write2 = 0, last2 = 0, bank2;
    reg [6:0] place1;
    reg [5:0] place2;
    reg signed [11:0] value1;
    reg signed [15:0] value2;
    wire signed [8:0] scale = {1'b0, quant[place1]};

    always @(posedge clk) begin
        broken <= 0;
        if (fill) begin
            bits <= bits | ({head[7:0], 40'd0} >> count);
            count <= count + 4'd8;
        end
        write1 <= 0;
        last1 <= 0;
        case (state)
            IDLE: if (clear) begin
                state <= QUANT;
                q <= 0;
                bits <= 0;
                count <= 0;
                block <= 0;
                k <= 0;
                column <= 0;
                row <= 0;
                fill_bank <= 0;
                for (integer i = 0; i < 3; i = i+1) last_dc[i] <= 0;
            end
            QUANT: if (head_valid) begin
                if (head[8]) begin state <= IDLE; broken <= 1; end
                else begin
                    quant[q] <= head[7:0];
                    q <= q+1'b1;
                    if (q == 127) state <= CODE;
                end
            end
            CODE: begin
                length <= found;
                if (count >= 27) begin
                    if (!full[fill_bank]) state <= SYMBOL;
                end else if (head_valid && head[8]) begin state <= IDLE; broken <= 1; end
            end
            SYMBOL: begin
                symbol <= symbols[address];
                tail <= rest[47:37];
                state <= VALUE;
            end
            VALUE: begin
                bits <= bits << used;
                count <= count - used;
                write1 <= write;
                last1 <= last;
                bank1 <= fill_bank;
                place1 <= {block[1], position};
                value1 <= k == 0 ? dc : number;
                if (k == 0) last_dc[component] <= dc;
                k <= k == 0 ? 6'd1 : k + run + 1'b1;
                state <= CODE;
                if (last) begin
                    k <= 0;
                    fill_bank <= !fill_bank;
                    block <= block+1'b1;
                    if (block == 3) begin
                        column <= column+1'b1;
                        if (column == COLUMNS-1) begin
                            column <= 0;
                            row <= row+1'b1;
                            if (row == ROWS-1) state <= FINISH;
                        end
                    end
                end
            end
            FINISH: if (done) state <= IDLE;
        endcase
        write2 <= write1;
        last2 <= last1;
        bank2 <= bank1;
        place2 <= ZIGZAG[6*place1[5:0] +: 6];
        value2 <= value1 * scale;
        if (reset) state <= IDLE;
    end

    // --------------------------------------------- coefficients to samples, columns first
    reg [4:0] step1 = 0;              // {column, pair of rows}
    reg [1:0] half_full = 0;
    reg half_fill = 0, half_use = 0;
    wire run1 = full[use_bank] && !half_full[half_fill];
    wire signed [15:0] vertical [0:7];
    reg signed [15:0] in1 [0:7];
    for (genvar u = 0; u < 8; u = u+1) begin
        (* ram_style = "distributed" *) reg signed [15:0] memory [0:15];
        always @(posedge clk)
            if (write2 && place2[5:3] == u) memory[{bank2, place2[2:0]}] <= value2;
        assign vertical[u] = present[use_bank][8*u + step1[4:2]] ?
                             memory[{use_bank, step1[4:2]}] : 16'sd0;
    end
    always @(posedge clk) for (integer u = 0; u < 8; u = u+1) in1[u] <= vertical[u];

    reg [6:0] tag1 [0:3];             // {valid, buffer, column, pair}, along with the sums
    wire signed [17:0] upper, lower;
    idct_1d #(.IN(16), .SHIFT(11)) down(clk, in1, tag1[0][1:0], upper, lower);
    wire [6:0] at1 = tag1[3];

    // Rows y and 7-y are written together, so each half has its own memories.
    reg [4:0] step2 = 0;              // {row, pair of columns}
    reg [1:0] samples_full = 0;
    reg samples_fill = 0, samples_use = 0;
    reg [1:0] block2 = 0;
    wire run2 = half_full[half_use] && !samples_full[samples_fill];
    reg signed [17:0] in2 [0:7];
    for (genvar v = 0; v < 8; v = v+1) begin
        (* ram_style = "distributed" *) reg signed [17:0] top [0:7], bottom [0:7];
        always @(posedge clk) begin
            if (at1[6] && at1[4:2] == v) begin
                top[{at1[5], at1[1:0]}] <= upper;
                bottom[{at1[5], at1[1:0]}] <= lower;
            end
            in2[v] <= step2[4] ? bottom[{half_use, ~step2[3:2]}] : top[{half_use, step2[3:2]}];
        end
    end
    reg [8:0] tag2 [0:3];             // {valid, buffer, block, row, pair}
    wire signed [17:0] left, right;
    idct_1d #(.IN(18), .SHIFT(19)) across(clk, in2, tag2[0][1:0], left, right);
    wire [8:0] at2 = tag2[3];

    function automatic [7:0] sample(input signed [17:0] s);
        sample = s < -128 ? 8'd0 : s > 127 ? 8'd255 : s[7:0] ^ 8'h80;
    endfunction
    reg [23:0] lefts, rights;
    wire [63:0] samples = {rights[7:0], rights[15:8], rights[23:16], sample(right),
                           sample(left), lefts}; // the leftmost in the lowest bits
    (* ram_style = "distributed" *) reg [63:0] luma [0:31];
    (* ram_style = "distributed" *) reg [63:0] blue [0:15], red [0:15];
    wire keep = at2[8] && at2[1:0] == 3;
    always @(posedge clk) begin
        lefts <= {sample(left), lefts[23:8]};
        rights <= {sample(right), rights[23:8]};
        if (keep && !at2[6]) luma[{at2[7], at2[5], at2[4:2]}] <= samples;
        if (keep && at2[6] && !at2[5]) blue[{at2[7], at2[4:2]}] <= samples;
        if (keep && at2[6] && at2[5]) red[{at2[7], at2[4:2]}] <= samples;
    end

    // ---------------------------------------------- samples to pixels, two in each cycle
    reg [5:0] step3 = 0;              // {row, right block, pair}
    wire run3 = samples_full[samples_use] && (step3[1:0] != 0 || ready);
    wire [63:0] y8 = luma[{samples_use, step3[2], step3[5:3]}];
    wire [63:0] b8 = blue[{samples_use, step3[5:3]}], r8 = red[{samples_use, step3[5:3]}];
    reg [15:0] y1, y2;
    reg signed [7:0] cb, cr;
    reg signed [24:0] to_red, to_green, to_blue; // * 2^14
    reg [5:0] step31, step32;
    reg go1 = 0, go2 = 0;
    function automatic [3:0] shade(input [7:0] luminance, input signed [24:0] add);
        reg signed [11:0] s;
        begin
            s = $signed({4'd0, luminance}) + ((add + 25'sd8192) >>> 14);
            shade = s < 0 ? 4'd0 : s > 255 ? 4'd15 : s[7:4]; // VGA has 4 bits per colour
        end
    endfunction
    reg [6:0] column3 = 0;
    reg [7:0] row3 = 0;
    always @(posedge clk) begin
        y1 <= y8[16*step3[1:0] +: 16];
        cb <= b8[8*step3[2:0] +: 8] ^ 8'h80;
        cr <= r8[8*step3[2:0] +: 8] ^ 8'h80;
        y2 <= y1;
        to_red <= cr * 25'sd22970;                        // 1.402
        to_green <= -(cb * 25'sd5638 + cr * 25'sd11700);  // 0.344, 0.714
        to_blue <= cb * 25'sd29032;                       // 1.772
        pixels <= {shade(y2[15:8], to_red), shade(y2[15:8], to_green), shade(y2[15:8], to_blue),
                   shade(y2[7:0], to_red), shade(y2[7:0], to_green), shade(y2[7:0], to_blue),
                   pixels[95:24]};
        go1 <= run3;
        step31 <= step3;
        go2 <= go1;
        step32 <= step31;
        valid <= go2 && step32[1:0] == 3;
        word <= {column3, step32[2]};
        line <= {row3, step32[5:3]};
        done <= 0;
        if (go2 && step32 == 63) begin
            column3 <= column3+1'b1;
            if (column3 == COLUMNS-1) begin
                column3 <= 0;
                row3 <= row3+1'b1;
            end
        end
        if (valid && column3 == 0 && row3 == ROWS) begin
            done <= 1;
            row3 <= 0;
        end
        if (clear || reset) begin
            go1 <= 0;
            go2 <= 0;
            valid <= 0;
            column3 <= 0;
            row3 <= 0;
        end
    end

    // --------------------------------------------------------- who may use which buffer
    always @(posedge clk) begin
        if (write2) present[bank2][place2] <= 1;
        if (last2) full[bank2] <= 1;
        tag1[0] <= {run1, half_fill, step1};
        tag2[0] <= {run2, samples_fill, block2, step2};
        for (integer i = 1; i < 4; i = i+1) begin
            tag1[i] <= tag1[i-1];
            tag2[i] <= tag2[i-1];
        end
        if (run1) begin
            step1 <= step1+1'b1;
            if (step1 == 31) begin
                full[use_bank] <= 0;
                present[use_bank] <= 0;
                use_bank <= !use_bank;
                half_fill <= !half_fill;
            end
        end
        if (at1[6] && at1[4:0] == 31) half_full[at1[5]] <= 1;
        if (run2) begin
            step2 <= step2+1'b1;
            if (step2 == 31) begin
                half_full[half_use] <= 0;
                half_use <= !half_use;
                block2 <= block2+1'b1;
                if (block2 == 3) samples_fill <= !samples_fill;
            end
        end
        if (at2[8] && at2[6:0] == 127) samples_full[at2[7]] <= 1;
        if (run3) begin
            step3 <= step3+1'b1;
            if (step3 == 63) begin
                samples_full[samples_use] <= 0;
                samples_use <= !samples_use;
            end
        end
        if (clear || reset) begin
            full <= 0;
            half_full <= 0;
            samples_full <= 0;
            {use_bank, half_fill, half_use, samples_fill, samples_use} <= 0;
            step1 <= 0;
            step2 <= 0;
            step3 <= 0;
            block2 <= 0;
            present[0] <= 0;
            present[1] <= 0;
            for (integer i = 0; i < 4; i = i+1) begin
                tag1[i] <= 0;
                tag2[i] <= 0;
            end
        end
    end
endmodule

// Samples y and 7-y of an inverse DCT of length 8, three cycles after its inputs. They
// share all products: the even ones are added in both, the odd ones subtracted in one.
module idct_1d #(parameter IN = 16, SHIFT = 11) (
    input wire clk,
    input wire signed [IN-1:0] f [0:7],
    input wire [1:0] y,
    output reg signed [17:0] first, second
);
    function automatic signed [15:0] cosine(input integer u, y); // 2^15 / 2 * cos
        integer n;
        begin
            n = ((2*y+1)*u) % 32;
            if (n > 16) n = 32-n;
            case (n > 8 ? 16-n : n)
                0: cosine = 11585;    // only for u = 0, which has the factor 1/sqrt(2)
                1: cosine = 16069;
                2: cosine = 15137;
                3: cosine = 13623;
                4: cosine = 11585;
                5: cosine = 9102;
                6: cosine = 6270;
                7: cosine = 3196;
                default: cosine = 0;
            endcase
            if (n > 8) cosine = -cosine;
        end
    endfunction
    reg signed [33:0] product [0:7];
    reg signed [35:0] even, odd;
    for (genvar u = 0; u < 8; u = u+1) begin
        wire signed [15:0] factor [0:3];
        for (genvar i = 0; i < 4; i = i+1) assign factor[i] = cosine(u, i);
        always @(posedge clk) product[u] <= f[u] * factor[y];
    end
    localparam signed [35:0] ROUND = 36'sd1 << (SHIFT-1);
    always @(posedge clk) begin
        even <= product[0] + product[2] + product[4] + product[6];
        odd <= product[1] + product[3] + product[5] + product[7];
        first <= (even + odd + ROUND) >>> SHIFT;
        second <= (even - odd + ROUND) >>> SHIFT;
    end
endmodule
