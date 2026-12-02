// =============================================================================
// Module: mac_pe
// Description: Multiply-Accumulate Processing Element for systolic array.
//              Performs fixed-point (Q8.8) multiply-accumulate operations.
//              Weights flow top-to-bottom, activations flow left-to-right.
//
// Parameters:
//   DATA_WIDTH - Bit width of operands (default 16 for Q8.8)
//   FRAC_BITS  - Number of fractional bits (default 8)
//
// Operation:
//   acc_out += (weight_in * act_in) >>> FRAC_BITS
//   weight_out <= weight_in  (pass south)
//   act_out    <= act_in     (pass east)
// =============================================================================

module mac_pe #(
    parameter DATA_WIDTH = 16,
    parameter FRAC_BITS  = 8
)(
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          enable,
    input  wire                          clear_acc,

    // Data inputs
    input  wire signed [DATA_WIDTH-1:0]  weight_in,   // From north
    input  wire signed [DATA_WIDTH-1:0]  act_in,      // From west

    // Data outputs (forwarded to neighbors)
    output reg  signed [DATA_WIDTH-1:0]  weight_out,  // To south
    output reg  signed [DATA_WIDTH-1:0]  act_out,     // To east

    // Accumulator output
    output reg  signed [2*DATA_WIDTH-1:0] acc_out
);

    // Full-precision product: DATA_WIDTH * DATA_WIDTH = 2*DATA_WIDTH bits
    wire signed [2*DATA_WIDTH-1:0] product;
    assign product = weight_in * act_in;

    // Truncated product: arithmetic right shift to realign fixed-point
    wire signed [2*DATA_WIDTH-1:0] product_scaled;
    assign product_scaled = product >>> FRAC_BITS;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_out <= {DATA_WIDTH{1'b0}};
            act_out    <= {DATA_WIDTH{1'b0}};
            acc_out    <= {(2*DATA_WIDTH){1'b0}};
        end else if (enable) begin
            // Forward data to neighbors
            weight_out <= weight_in;
            act_out    <= act_in;

            // Accumulate or clear
            if (clear_acc)
                acc_out <= product_scaled;
            else
                acc_out <= acc_out + product_scaled;
        end
    end

endmodule
