// =============================================================================
// Module: weight_buffer
// Description: Single-port SRAM model for weight storage.
//              Stores pre-quantized Q8.8 fixed-point weights.
//              Synchronous read and write on clock edge.
//
// Parameters:
//   DATA_WIDTH - Bit width of each entry
//   DEPTH      - Number of entries
//   ADDR_WIDTH - Address bit width (log2 of DEPTH)
// =============================================================================

module weight_buffer #(
    parameter DATA_WIDTH = 16,
    parameter DEPTH      = 4096,
    parameter ADDR_WIDTH = 12
)(
    input  wire                      clk,
    input  wire                      we,
    input  wire  [ADDR_WIDTH-1:0]    addr,
    input  wire signed [DATA_WIDTH-1:0] din,
    output reg  signed [DATA_WIDTH-1:0] dout
);

    // SRAM storage
    reg signed [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we)
            mem[addr] <= din;
        dout <= mem[addr];
    end

endmodule
