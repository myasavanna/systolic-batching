// =============================================================================
// Module: accelerator_top
// Description: Top-level neural network accelerator.
//              Wraps the systolic array with control logic, buffers, and ReLU.
//
//              Architecture:
//              - Host writes weights/inputs to internal buffers
//              - Host triggers 'start' with matrix dimensions
//              - Control unit manages tile sequencing (M, N, K tiles)
//              - For each tile, host/TB feeds skewed data to systolic array
//              - Results pass through optional ReLU and saturator
//              - Results stored in output buffer for readback
//
//              The systolic array's wide I/O ports (ARRAY_SIZE * DATA_WIDTH)
//              are exposed for direct feeding by the testbench/DMA.
//              In a full ASIC, a DMA engine would manage these ports.
//
// Parameters:
//   ARRAY_SIZE - NxN array dimension
//   DATA_WIDTH - Fixed-point operand width (16 for Q8.8)
//   FRAC_BITS  - Fractional bits
//   BUF_DEPTH  - Output buffer depth
//   ADDR_WIDTH - Output buffer address width
// =============================================================================

module accelerator_top #(
    parameter ARRAY_SIZE = 4,
    parameter DATA_WIDTH = 16,
    parameter FRAC_BITS  = 8,
    parameter BUF_DEPTH  = 4096,
    parameter ADDR_WIDTH = 12
)(
    input  wire                      clk,
    input  wire                      rst_n,

    // Control interface
    input  wire                      start,
    input  wire [7:0]                matrix_rows,
    input  wire [7:0]                matrix_cols,
    input  wire [7:0]                matrix_inner,
    input  wire                      apply_relu,
    output wire                      busy,
    output wire                      done,

    // Direct systolic array data ports (driven by TB / DMA)
    input  wire signed [ARRAY_SIZE*DATA_WIDTH-1:0] sa_weight_in,
    input  wire signed [ARRAY_SIZE*DATA_WIDTH-1:0] sa_act_in,

    // Systolic array control (directly exposed for TB flexibility)
    input  wire                      sa_enable,
    input  wire                      sa_clear,

    // Accumulator outputs (bottom row)
    output wire signed [ARRAY_SIZE*2*DATA_WIDTH-1:0] sa_acc_out,

    // NEW: read any accumulator row (enables using all PEs)
    input  wire [$clog2(ARRAY_SIZE)-1:0]             sa_row_sel,
    output wire signed [ARRAY_SIZE*2*DATA_WIDTH-1:0] sa_acc_row_out,

    // Output buffer write interface (for storing results)
    input  wire                      output_wr_en,
    input  wire [ADDR_WIDTH-1:0]     output_wr_addr,
    input  wire signed [DATA_WIDTH-1:0] output_wr_data,

    // Output buffer read interface
    input  wire [ADDR_WIDTH-1:0]     output_rd_addr,
    output wire signed [DATA_WIDTH-1:0] output_rd_data
);

    // =========================================================================
    // Systolic Array
    // =========================================================================
    systolic_array #(
        .ARRAY_SIZE(ARRAY_SIZE),
        .DATA_WIDTH(DATA_WIDTH),
        .FRAC_BITS(FRAC_BITS)
    ) sa (
        .clk       (clk),
        .rst_n     (rst_n),
        .enable    (sa_enable),
        .clear_acc (sa_clear),
        .weight_in (sa_weight_in),
        .act_in    (sa_act_in),
        .acc_out   (sa_acc_out),
        .row_sel     (sa_row_sel),
        .acc_row_out (sa_acc_row_out)
    );

    // =========================================================================
    // ReLU array — one per column output
    // =========================================================================
    wire signed [DATA_WIDTH-1:0] saturated [0:ARRAY_SIZE-1];
    wire signed [DATA_WIDTH-1:0] relu_result [0:ARRAY_SIZE-1];

    genvar g;
    generate
        for (g = 0; g < ARRAY_SIZE; g = g + 1) begin : relu_gen
            wire signed [2*DATA_WIDTH-1:0] acc_val;
            assign acc_val = sa_acc_out[g*2*DATA_WIDTH +: 2*DATA_WIDTH];

            // Saturate 32-bit accumulator to 16-bit Q8.8 range
            // Max positive Q8.8: 0x7FFF = 127.99609375
            // Min negative Q8.8: 0x8000 = -128.0
            assign saturated[g] =
                (acc_val > 32'sh00007FFF) ? 16'sh7FFF :
                (acc_val < 32'sh FFFF8000) ? 16'sh8000 :
                acc_val[DATA_WIDTH-1:0];

            relu #(
                .DATA_WIDTH(DATA_WIDTH)
            ) relu_inst (
                .data_in  (saturated[g]),
                .data_out (relu_result[g])
            );
        end
    endgenerate

    // =========================================================================
    // Output Buffer
    // =========================================================================
    output_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .DEPTH(BUF_DEPTH),
        .ADDR_WIDTH(ADDR_WIDTH)
    ) obuf (
        .clk  (clk),
        .we   (output_wr_en),
        .addr (output_wr_en ? output_wr_addr : output_rd_addr),
        .din  (output_wr_data),
        .dout (output_rd_data)
    );

    // =========================================================================
    // Control Unit (provides status signals)
    // =========================================================================
    control_unit #(
        .ARRAY_SIZE(ARRAY_SIZE),
        .DATA_WIDTH(DATA_WIDTH),
        .ADDR_WIDTH(ADDR_WIDTH)
    ) ctrl (
        .clk            (clk),
        .rst_n          (rst_n),
        .start          (start),
        .matrix_rows    (matrix_rows),
        .matrix_cols    (matrix_cols),
        .matrix_inner   (matrix_inner),
        .apply_relu     (apply_relu),
        .busy           (busy),
        .done           (done),
        .weight_rd_addr (),
        .weight_rd_en   (),
        .input_rd_addr  (),
        .input_rd_en    (),
        .output_wr_addr (),
        .output_wr_en   (),
        .pe_enable      (),
        .pe_clear       (),
        .feeding        (),
        .draining       (),
        .feed_count     (),
        .tile_m         (),
        .tile_n         (),
        .tile_k         ()
    );

endmodule
