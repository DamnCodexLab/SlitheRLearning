// Decode a 32x16 picture and compare each colour with a floating point decoder, one step of
// 16 allowed. Before it comes the same picture cut short, which must be reported.
// The picture: red = 8x, green = 16y, blue = 255-8x, with noise, saved by Pillow, quality 75.
`timescale 1ns/1ps
module jpeg_tb;
    localparam BYTES = 294, CUT = 196;
    localparam [0:BYTES*8-1] STREAM = {
        320'h080606070605080707070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e272022,
        320'h2c231c1c2837292c30313434341f27393d38323c2e3334320909090c0b0c180d0d1832211c213232,
        320'h32323232323232323232323232323232323232323232323232323232323232323232323232323232,
        320'h3232323232323232e0a2d101763b594f27e618c8cf3d7b8abb0e889b400ce4b60e48ce4035f7b9ae,
        320'h2b739f2cc6ec5d8b41050ee4c6382a0633ec31ee3ad5d1a38ce593a649edce3ae33debf33cd715b9,
        320'hfa0e598dd8e8a2f0fb171804107b83f5cff9e6ae43a006909d819c75041ebf857d366b8bdcfc3b2c,
        320'hc76da9763d0d76baa229723380c4803d07f9ef57934108554458c0190c738e3a0c9e95f99e6d8bdc,
        112'hfd0b2cc76da90000000000000000};
    localparam [0:32*16*12-1] PICTURE = { // one line of the picture each
        384'h11f00f00e00e20d20d30c30c40c41c50a40a71a71a607708706706806906904b16a03b04d15b03c02e24e01d00f01f00,
        384'h01f00e11e00e10c31e41d31c30a30b40a40a71a71a608719818928917916904b16a03903d25d24c02d13e01d00f10f10,
        384'h12f01f12f12f10c21d31c21b30a31b51a51a62a619607729827827815927a25a25b24c25c24e35e23d23f22f22f21f21,
        384'h13f02e12e13f23d22d22c43d43c43c53b53b73a639617739727837826a47a36914b34c45b12c34d33d32e31e31f31f20,
        384'h14f04f03e14e35e24e23b44d44c44c54b64b75a75a748859736958947947a45a45c55a34d54c44d43d53d31e31f52f41,
        384'h04f05f04e03d25d36e24b34c45c35b55b55a65965a758759746757846856b66b66c65a43c54b42c42d53d40d40f51e40,
        384'h04e04e05e04d15c37e47d36c35b35b56b45a558659758758978756856966b76a65a53a54c63b63c62e73e62e61f61e50,
        384'h28f06f27f27f15c26d47d25b35a36b67b56b558669769769978767a77966a76a65b64c75c74d75c62c62e61e61f60e50,
        384'h18f07e17e18e27d27c27b49d48c47b47947a578578678778776887a87876a85a85b84a73a62d94e93d82e70e71f80e70,
        384'h07e08f19f07d07c29d38c38c49c49b48a48a588588688788887787775886a85a96b84a83a72b72b71c82e92e81f91f91,
        384'h0af09f09e1ae19d19d29b3ad39b39b49a49a6996aa8b98ba9b98a87959b7ba6bb7b94ba4db5cb4c92db3fb3e91f90fa1,
        384'h0af0bf1be0ae1ac1ad2ab2ab3ab4bb5ba4aa5a96a96a86a88b88b78a6ac8ab6ab5aa3aa4ba3dc5db3db2da1da0ea0fa0,
        384'h0cf0cf1be1ce2bd2bd3bc3bc3bb4cb5cb5ba6b96b97b86b77a67b69c79c6ac5ab5ab3aa3ba2dd5ed3dc2eb1eb1fc1fc0,
        384'h1df0ce0bd2ef3ee1cc3cc4ed3cb4cb5ca5da6d97da8d97d98d89d8ad78c6ad5ad5cd4ac3bc3cd4cc2cc2ec0dc0ec0ec0,
        384'h0de0ef0dd0dd1dc2ed4ed2dc4eb3db4d94da5d96d96d86d88e88e89e68d59d4ae5be4ad3ce4ce4cd2de2fe2ee1fe1fe1,
        384'h0ff0ff0ee1ff2fd2ed3fd3fd4fc3eb3d94ea6f96fa7f98f97e67e77d58e68d4af6bf4bf5cf4df5df2ce2de1de1ee0ee0};
    reg clk=0, reset=1, slow=0;
    always #5 clk=!clk;
    integer place=0, words=0, cuts=0;
    localparam SECOND = CUT+1;        // where the complete one starts
    wire [8:0] head = place==0 || place==SECOND ? 9'h100 :
        {1'b0, STREAM[8*(place<SECOND ? place-1 : place-SECOND-1) +: 8]};
    wire head_valid = !reset && !slow && place<SECOND+1+BYTES;
    wire take, valid, done, broken;
    wire [7:0] word;
    wire [10:0] line;
    wire [95:0] pixels;
    jpeg #(.COLUMNS(2),.ROWS(2)) dut(clk,reset,head,head_valid,take,valid,word,line,pixels,
        !slow,done,broken);
    integer want, got;
    always @(posedge clk) begin
        slow<=$urandom_range(3)==0;
        if(take) place<=place+1;
        if(broken) begin cuts=cuts+1; words=0; end
        if(valid) begin
            words=words+1;
            for(integer i=0;i<8;i=i+1) for(integer c=0;c<12;c=c+4) begin
                want=PICTURE[12*(32*line+8*word+i)+c +: 4];
                got=pixels[12*i+8-c +: 4];
                if(got>want+1 || got<want-1) $fatal(1,"line %d word %d: %h",line,word,pixels);
            end
        end
        if(done) begin
            if(words!=64 || cuts!=1) $fatal(1,"words %d, cuts %d",words,cuts);
            $display("PASS: picture, cut picture");
            $finish;
        end
    end
    initial begin
        #100 reset=0;
        #1000000 $fatal(1,"no picture");
    end
endmodule
