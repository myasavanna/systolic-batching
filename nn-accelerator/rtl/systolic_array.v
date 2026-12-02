// =============================================================================
// Module: systolic_array
// Description: NxN grid of MAC processing elements implementing a
//              weight-stationary systolic array for matrix multiplication.
//
//              Weights flow top-to-bottom through columns.
//              Activations flow left-to-right through rows.
//              Accumulator results are read from the bottom row.
//
//              Data skewing (staggering) is handled EXTERNALLY by the
//              data_feeder module, not inside this array.
//
// Parameters:
//   ARRAY_SIZE - Number of PEs per dimension (NxN)
//   DATA_WIDTH - Operand bit width (default 16 for Q8.8)
//   FRAC_BITS  - Fractional bit count
// =============================================================================

module systolic_array #(
    parameter ARRAY_SIZE = 4,
    parameter DATA_WIDTH = 16,
    parameter FRAC_BITS  = 8
)(
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          enable,
    input  wire                          clear_acc,

    // Top-edge inputs: one weight per column
    input  wire signed [ARRAY_SIZE*DATA_WIDTH-1:0] weight_in,

    // Left-edge inputs: one activation per row
    input  wire signed [ARRAY_SIZE*DATA_WIDTH-1:0] act_in,

    // Bottom-edge outputs: accumulator from each column of bottom row
    output wire signed [ARRAY_SIZE*2*DATA_WIDTH-1:0] acc_out,

    // NEW: read any row of accumulators (combinational mux, backward compatible
    // with acc_out above). Lets the testbench/DMA use all ARRAY_SIZE^2 PEs.
    input  wire [$clog2(ARRAY_SIZE)-1:0]             row_sel,
    output wire signed [ARRAY_SIZE*2*DATA_WIDTH-1:0] acc_row_out
);

    // Internal wires for PE interconnections
    // Weights flow vertically (top to bottom): [row][col]
    wire signed [DATA_WIDTH-1:0] weight_wire [0:ARRAY_SIZE][0:ARRAY_SIZE-1];

    // Activations flow horizontally (left to right): [row][col]
    wire signed [DATA_WIDTH-1:0] act_wire [0:ARRAY_SIZE-1][0:ARRAY_SIZE];

    // Accumulator outputs from each PE
    wire signed [2*DATA_WIDTH-1:0] pe_acc [0:ARRAY_SIZE-1][0:ARRAY_SIZE-1];

    // Connect top-edge weight inputs
    genvar c;
    generate
        for (c = 0; c < ARRAY_SIZE; c = c + 1) begin : top_weight_conn
            assign weight_wire[0][c] = weight_in[c*DATA_WIDTH +: DATA_WIDTH];
        end
    endgenerate

    // Connect left-edge activation inputs
    genvar r;
    generate
        for (r = 0; r < ARRAY_SIZE; r = r + 1) begin : left_act_conn
            assign act_wire[r][0] = act_in[r*DATA_WIDTH +: DATA_WIDTH];
        end
    endgenerate

    // Generate NxN PE grid
    genvar i, j;
    generate
        for (i = 0; i < ARRAY_SIZE; i = i + 1) begin : pe_row
            for (j = 0; j < ARRAY_SIZE; j = j + 1) begin : pe_col
                mac_pe #(
                    .DATA_WIDTH(DATA_WIDTH),
                    .FRAC_BITS(FRAC_BITS)
                ) pe_inst (
                    .clk        (clk),
                    .rst_n      (rst_n),
                    .enable     (enable),
                    .clear_acc  (clear_acc),
                    .weight_in  (weight_wire[i][j]),
                    .act_in     (act_wire[i][j]),
                    .weight_out (weight_wire[i+1][j]),
                    .act_out    (act_wire[i][j+1]),
                    .acc_out    (pe_acc[i][j])
                );
            end
        end
    endgenerate

    // Connect bottom-row accumulator outputs
    generate
        for (c = 0; c < ARRAY_SIZE; c = c + 1) begin : bottom_acc_conn
            assign acc_out[c*2*DATA_WIDTH +: 2*DATA_WIDTH] = pe_acc[ARRAY_SIZE-1][c];
        end
    endgenerate

    // NEW: selectable row read-out
    generate
        for (c = 0; c < ARRAY_SIZE; c = c + 1) begin : row_sel_conn
            assign acc_row_out[c*2*DATA_WIDTH +: 2*DATA_WIDTH] = pe_acc[row_sel][c];
        end
    endgenerate

endmodule
