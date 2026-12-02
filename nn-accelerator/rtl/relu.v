// =============================================================================
// Module: relu
// Description: ReLU (Rectified Linear Unit) activation function.
//              Purely combinational: output = max(0, input)
//              Works with signed fixed-point values of any width.
//
// Parameters:
//   DATA_WIDTH - Bit width of input/output data
// =============================================================================

module relu #(
    parameter DATA_WIDTH = 16
)(
    input  wire signed [DATA_WIDTH-1:0] data_in,
    output wire signed [DATA_WIDTH-1:0] data_out
);

    // If sign bit is set (negative), output zero; otherwise pass through
    assign data_out = data_in[DATA_WIDTH-1] ? {DATA_WIDTH{1'b0}} : data_in;

endmodule
