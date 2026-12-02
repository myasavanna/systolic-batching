// =============================================================================
// Module: control_unit
// Description: FSM controller for the neural network accelerator.
//              Orchestrates tiled matrix multiplication through the systolic
//              array, managing weight/input buffer reads, PE control signals,
//              and output buffer writes.
//
//              Supports matrices larger than ARRAY_SIZE via tiling:
//              - M x K input matrix tiled in ARRAY_SIZE blocks
//              - K x N weight matrix tiled in ARRAY_SIZE blocks
//              - Partial sums accumulated across K-dimension tiles
//
// Parameters:
//   ARRAY_SIZE - Systolic array dimension (NxN)
//   DATA_WIDTH - Operand bit width
//   ADDR_WIDTH - Buffer address width
// =============================================================================

module control_unit #(
    parameter ARRAY_SIZE = 4,
    parameter DATA_WIDTH = 16,
    parameter ADDR_WIDTH = 12
)(
    input  wire                      clk,
    input  wire                      rst_n,

    // Host interface
    input  wire                      start,
    input  wire [7:0]                matrix_rows,   // M: rows of output
    input  wire [7:0]                matrix_cols,   // N: cols of output
    input  wire [7:0]                matrix_inner,  // K: inner dimension
    input  wire                      apply_relu,    // Apply ReLU to output

    // Status
    output reg                       busy,
    output reg                       done,

    // Weight buffer interface
    output reg  [ADDR_WIDTH-1:0]     weight_rd_addr,
    output reg                       weight_rd_en,

    // Input buffer interface
    output reg  [ADDR_WIDTH-1:0]     input_rd_addr,
    output reg                       input_rd_en,

    // Output buffer interface
    output reg  [ADDR_WIDTH-1:0]     output_wr_addr,
    output reg                       output_wr_en,

    // Systolic array control
    output reg                       pe_enable,
    output reg                       pe_clear,

    // Data flow control
    output reg                       feeding,        // Feeding data to array
    output reg                       draining,       // Reading results from array
    output reg  [7:0]                feed_count,     // Current feed cycle within tile
    output reg  [7:0]                tile_m,         // Current M tile index
    output reg  [7:0]                tile_n,         // Current N tile index
    output reg  [7:0]                tile_k          // Current K tile index
);

    // FSM states
    localparam [2:0]
        S_IDLE         = 3'd0,
        S_TILE_SETUP   = 3'd1,
        S_FEED         = 3'd2,
        S_DRAIN        = 3'd3,
        S_STORE        = 3'd4,
        S_DONE         = 3'd5;

    reg [2:0] state, next_state;

    // Tile counters
    reg [7:0] num_m_tiles;   // ceil(M / ARRAY_SIZE)
    reg [7:0] num_n_tiles;   // ceil(N / ARRAY_SIZE)
    reg [7:0] num_k_tiles;   // ceil(K / ARRAY_SIZE)

    // Internal counters
    reg [7:0] cycle_count;   // Cycle counter within current phase
    reg [7:0] store_count;   // Counter for storing results

    // Saved configuration
    reg [7:0] saved_rows, saved_cols, saved_inner;
    reg       saved_relu;

    // Compute number of tiles (ceiling division)
    function [7:0] ceil_div;
        input [7:0] dividend;
        input [7:0] divisor;
        begin
            ceil_div = (dividend + divisor - 1) / divisor;
        end
    endfunction

    // Feed phase length: 2*ARRAY_SIZE - 1 input cycles + ARRAY_SIZE - 1 drain
    localparam [7:0] FEED_CYCLES = 2 * ARRAY_SIZE - 1;
    localparam [7:0] TOTAL_COMPUTE_CYCLES = 3 * ARRAY_SIZE - 2;

    // State register
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= S_IDLE;
        else
            state <= next_state;
    end

    // Next state logic
    always @(*) begin
        next_state = state;
        case (state)
            S_IDLE: begin
                if (start)
                    next_state = S_TILE_SETUP;
            end

            S_TILE_SETUP: begin
                next_state = S_FEED;
            end

            S_FEED: begin
                if (cycle_count >= TOTAL_COMPUTE_CYCLES - 1)
                    next_state = S_STORE;
            end

            S_STORE: begin
                if (store_count >= ARRAY_SIZE - 1) begin
                    // Check if more tiles
                    if (tile_k + 1 < num_k_tiles)
                        next_state = S_TILE_SETUP;
                    else if (tile_n + 1 < num_n_tiles)
                        next_state = S_TILE_SETUP;
                    else if (tile_m + 1 < num_m_tiles)
                        next_state = S_TILE_SETUP;
                    else
                        next_state = S_DONE;
                end
            end

            S_DONE: begin
                next_state = S_IDLE;
            end

            default: next_state = S_IDLE;
        endcase
    end

    // Datapath control
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy          <= 1'b0;
            done          <= 1'b0;
            pe_enable     <= 1'b0;
            pe_clear      <= 1'b0;
            feeding       <= 1'b0;
            draining      <= 1'b0;
            weight_rd_en  <= 1'b0;
            input_rd_en   <= 1'b0;
            output_wr_en  <= 1'b0;
            weight_rd_addr<= 0;
            input_rd_addr <= 0;
            output_wr_addr<= 0;
            feed_count    <= 0;
            cycle_count   <= 0;
            store_count   <= 0;
            tile_m        <= 0;
            tile_n        <= 0;
            tile_k        <= 0;
            num_m_tiles   <= 0;
            num_n_tiles   <= 0;
            num_k_tiles   <= 0;
            saved_rows    <= 0;
            saved_cols    <= 0;
            saved_inner   <= 0;
            saved_relu    <= 0;
        end else begin
            // Default de-assertions
            done         <= 1'b0;
            output_wr_en <= 1'b0;

            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    pe_enable <= 1'b0;
                    feeding <= 1'b0;
                    draining <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        saved_rows  <= matrix_rows;
                        saved_cols  <= matrix_cols;
                        saved_inner <= matrix_inner;
                        saved_relu  <= apply_relu;
                        num_m_tiles <= ceil_div(matrix_rows, ARRAY_SIZE);
                        num_n_tiles <= ceil_div(matrix_cols, ARRAY_SIZE);
                        num_k_tiles <= ceil_div(matrix_inner, ARRAY_SIZE);
                        tile_m <= 0;
                        tile_n <= 0;
                        tile_k <= 0;
                    end
                end

                S_TILE_SETUP: begin
                    cycle_count <= 0;
                    store_count <= 0;
                    feed_count  <= 0;
                    feeding     <= 1'b1;
                    pe_enable   <= 1'b1;
                    pe_clear    <= (tile_k == 0) ? 1'b1 : 1'b0;
                    weight_rd_en <= 1'b1;
                    input_rd_en  <= 1'b1;
                end

                S_FEED: begin
                    pe_enable <= 1'b1;
                    feeding   <= 1'b1;

                    // Clear acc only on first cycle of first K tile
                    if (cycle_count == 0 && tile_k == 0)
                        pe_clear <= 1'b1;
                    else
                        pe_clear <= 1'b0;

                    // Compute buffer addresses for skewed data feeding
                    // Weight: B[tile_k*AS + k][tile_n*AS + j]
                    //   At cycle c, column j needs k = c - j
                    // Input:  A[tile_m*AS + i][tile_k*AS + k]
                    //   At cycle c, row i needs k = c - i

                    feed_count  <= cycle_count[7:0];
                    cycle_count <= cycle_count + 1;

                    if (cycle_count >= TOTAL_COMPUTE_CYCLES - 1) begin
                        feeding  <= 1'b0;
                        draining <= 1'b0;
                    end
                end

                S_STORE: begin
                    pe_enable <= 1'b0;
                    feeding   <= 1'b0;
                    draining  <= 1'b1;

                    // Write results to output buffer
                    // Address: tile_m * AS * saved_cols + store_count * saved_cols + tile_n * AS
                    output_wr_en <= 1'b1;
                    output_wr_addr <= tile_m * ARRAY_SIZE * saved_cols
                                   + store_count * saved_cols
                                   + tile_n * ARRAY_SIZE;

                    store_count <= store_count + 1;

                    if (store_count >= ARRAY_SIZE - 1) begin
                        draining <= 1'b0;
                        output_wr_en <= 1'b0;

                        // Advance tile counters
                        if (tile_k + 1 < num_k_tiles) begin
                            tile_k <= tile_k + 1;
                        end else begin
                            tile_k <= 0;
                            if (tile_n + 1 < num_n_tiles) begin
                                tile_n <= tile_n + 1;
                            end else begin
                                tile_n <= 0;
                                tile_m <= tile_m + 1;
                            end
                        end
                    end
                end

                S_DONE: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    pe_enable <= 1'b0;
                end
            endcase
        end
    end

endmodule
