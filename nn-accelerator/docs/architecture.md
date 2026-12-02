# Neural Network Accelerator Architecture Document

## 1. Overview

This document specifies the architecture of a systolic array-based neural network
accelerator designed for MNIST inference. The accelerator performs matrix multiplication
using a weight-stationary dataflow through a parameterized NxN grid of MAC processing
elements.

**Target Application:** MNIST digit classification (784 -> 128 -> 64 -> 10)
**Arithmetic:** Q8.8 signed fixed-point (16-bit, 8 integer + 8 fractional bits)
**Array Size:** 4x4 (parameterizable to 8x8)
**Simulator:** Verilator 5.x (C++ testbenches)

## 2. Design Decisions

### 2.1 Weight-Stationary Dataflow

We use weight-stationary dataflow where weights are pre-loaded into PEs and remain
fixed while activations stream through. This was chosen over alternatives because:

- **vs Output-Stationary:** Output-stationary keeps partial sums in place but requires
  bidirectional data movement and PEs are only active ~50% of the time. Weight-stationary
  achieves higher PE utilization for dense layers.
- **vs Row-Stationary (Eyeriss):** Row-stationary optimizes for data reuse across all
  data types (weights, activations, partial sums) and is more energy-efficient for
  convolutions. However, it adds significant control complexity. For our fully-connected
  MNIST workload, weight-stationary is simpler and equally efficient.
- **Google TPU v1 precedent:** The TPU uses a 256x256 weight-stationary systolic array,
  validating this approach for production neural network inference.

### 2.2 Fixed-Point Format: Q8.8

- 16-bit total width: 1 sign + 7 integer + 8 fractional bits
- Range: [-128.0, +127.99609375]
- Resolution: 1/256 = 0.00390625
- Multiplication product: 32 bits (Q16.16), truncated back to Q8.8 via arithmetic
  right shift by 8
- **Why Q8.8 over Q4.12:** Q4.12 provides more fractional precision but only [-8, +8)
  integer range. Neural network weights and activations after ReLU can exceed this range.
  Q8.8 provides sufficient dynamic range for MNIST FC layers with <1% accuracy loss.

### 2.3 Overflow Handling

- Accumulator uses 32-bit width (2x DATA_WIDTH) to prevent overflow during MAC operations
- For a 4x4 array computing dot products of length 4: max accumulation is
  4 * 127 * 127 = 64,516, well within 32-bit signed range
- For tiled operations (128-element dot products): max is 128 * 127 * 127 = 2,064,512,
  still within 32-bit range
- Final output is saturated to Q8.8 range when written to output buffer

### 2.4 Array Size: 4x4

- 16 PEs provide sufficient parallelism for MNIST FC layers
- Manageable for simulation and debugging
- Parameterized design allows scaling to 8x8 (64 PEs) with a single parameter change
- Tiling handles matrix dimensions larger than array size (e.g., 784x128 tiled as
  multiple 4x4 blocks)

## 3. Module Specifications

### 3.1 mac_pe — Multiply-Accumulate Processing Element

```
Module: mac_pe
Parameters:
  DATA_WIDTH = 16        // Operand bit width (Q8.8)
  FRAC_BITS  = 8         // Number of fractional bits

Ports:
  Input:
    clk                          : wire              // System clock
    rst_n                        : wire              // Active-low async reset
    enable                       : wire              // Computation enable
    clear_acc                    : wire              // Clear accumulator (start new MAC)
    weight_in  [DATA_WIDTH-1:0]  : wire signed       // Weight from north neighbor
    act_in     [DATA_WIDTH-1:0]  : wire signed       // Activation from west neighbor

  Output:
    weight_out [DATA_WIDTH-1:0]  : reg signed        // Weight to south neighbor
    act_out    [DATA_WIDTH-1:0]  : reg signed        // Activation to east neighbor
    acc_out    [2*DATA_WIDTH-1:0]: reg signed        // Accumulated result

Behavior:
  On posedge clk (when enabled):
    1. Compute product = weight_in * act_in (full 32-bit result)
    2. Truncate product via arithmetic right shift: product >>> FRAC_BITS
    3. If clear_acc: acc_out = truncated_product
       Else:        acc_out = acc_out + truncated_product
    4. Pass through: weight_out <= weight_in, act_out <= act_in

Latency: 1 clock cycle
```

### 3.2 systolic_array — NxN Processing Element Grid

```
Module: systolic_array
Parameters:
  ARRAY_SIZE = 4
  DATA_WIDTH = 16
  FRAC_BITS  = 8

Ports:
  Input:
    clk                                           : wire
    rst_n                                         : wire
    enable                                        : wire
    clear_acc                                     : wire
    weight_in  [ARRAY_SIZE-1:0][DATA_WIDTH-1:0]   : wire signed  // N weights (top edge)
    act_in     [ARRAY_SIZE-1:0][DATA_WIDTH-1:0]   : wire signed  // N activations (left edge)

  Output:
    acc_out    [ARRAY_SIZE-1:0][2*DATA_WIDTH-1:0] : wire signed  // N results (bottom edge)

Interconnections:
  - PE[i][j].weight_in  connected to PE[i-1][j].weight_out (top to bottom)
  - PE[i][j].act_in     connected to PE[i][j-1].act_out    (left to right)
  - Top row:  PE[0][j].weight_in  = weight_in[j]
  - Left col: PE[i][0].act_in     = act_in[i]
  - Bottom:   acc_out[j]          = PE[ARRAY_SIZE-1][j].acc_out

Implementation: Nested generate blocks for i=[0,N-1], j=[0,N-1]

Data Skewing:
  - Activations for row i must be delayed by i cycles before entering
  - Weights for column j must be delayed by j cycles before entering
  - This skewing is handled EXTERNALLY by the data_feeder module,
    NOT inside the systolic array itself

Timing:
  - Weight loading: N cycles (one column per cycle)
  - Computation: 2N-1 cycles for NxN matrix multiply
  - Results available at bottom after N+i-1 cycles for column i
```

### 3.3 data_feeder — Staggered Input Shift Registers

```
Module: data_feeder
Parameters:
  ARRAY_SIZE = 4
  DATA_WIDTH = 16

Ports:
  Input:
    clk                                            : wire
    rst_n                                          : wire
    enable                                         : wire
    load                                           : wire
    row_data [ARRAY_SIZE-1:0][DATA_WIDTH-1:0]      : wire signed  // One column of activations

  Output:
    act_out  [ARRAY_SIZE-1:0][DATA_WIDTH-1:0]      : reg signed   // Skewed outputs to array

Behavior:
  - Contains ARRAY_SIZE shift register chains
  - Row i has a shift register of depth i (row 0 has no delay)
  - When 'load' is high, data enters the shift registers
  - Data exits with proper stagger: row 0 immediately, row 1 delayed 1 cycle, etc.
  - This implements the diagonal wavefront needed for correct matrix multiplication
```

### 3.4 weight_buffer — Weight SRAM Model

```
Module: weight_buffer
Parameters:
  DATA_WIDTH = 16
  DEPTH      = 1024     // Number of weight entries
  ADDR_WIDTH = 10       // log2(DEPTH)

Ports:
  Input:
    clk                          : wire
    we                           : wire              // Write enable
    addr     [ADDR_WIDTH-1:0]    : wire              // Address
    din      [DATA_WIDTH-1:0]    : wire signed       // Write data

  Output:
    dout     [DATA_WIDTH-1:0]    : reg signed        // Read data

Behavior:
  - Simple single-port SRAM model
  - Synchronous read and write
  - Stores pre-quantized Q8.8 weights
  - Organized as linear array; controller computes row/col addressing
```

### 3.5 input_buffer — Activation SRAM Model

```
Module: input_buffer
Parameters:
  DATA_WIDTH = 16
  DEPTH      = 1024
  ADDR_WIDTH = 10

Ports:
  Input:
    clk                          : wire
    we                           : wire
    addr     [ADDR_WIDTH-1:0]    : wire
    din      [DATA_WIDTH-1:0]    : wire signed

  Output:
    dout     [DATA_WIDTH-1:0]    : reg signed

Behavior:
  - Same interface as weight_buffer
  - Stores input activations (pixel values or intermediate results)
```

### 3.6 relu — ReLU Activation Function

```
Module: relu
Parameters:
  DATA_WIDTH = 16

Ports:
  Input:
    data_in  [DATA_WIDTH-1:0]    : wire signed

  Output:
    data_out [DATA_WIDTH-1:0]    : wire signed

Behavior:
  - Combinational logic (no clock needed)
  - data_out = (data_in[DATA_WIDTH-1]) ? 0 : data_in
  - If MSB (sign bit) is 1, output 0; otherwise pass through
  - Zero latency — purely combinational
```

### 3.7 control_unit — FSM Controller

```
Module: control_unit
Parameters:
  ARRAY_SIZE = 4
  ADDR_WIDTH = 10

Ports:
  Input:
    clk                          : wire
    rst_n                        : wire
    start                        : wire              // Begin computation
    matrix_rows   [7:0]          : wire              // M dimension
    matrix_cols   [7:0]          : wire              // N dimension
    matrix_inner  [7:0]          : wire              // K dimension (dot product length)

  Output:
    busy                         : reg               // Operation in progress
    done                         : reg               // Operation complete
    pe_enable                    : reg               // Enable PEs
    pe_clear                     : reg               // Clear accumulators
    weight_buf_addr [ADDR_WIDTH-1:0] : reg           // Weight buffer address
    weight_buf_re                : reg               // Weight buffer read enable
    input_buf_addr  [ADDR_WIDTH-1:0] : reg           // Input buffer address
    input_buf_re                 : reg               // Input buffer read enable
    output_buf_addr [ADDR_WIDTH-1:0] : reg           // Output buffer address
    output_buf_we                : reg               // Output buffer write enable
    relu_enable                  : reg               // Apply ReLU to output
    layer_done                   : reg               // Current layer complete

FSM States:
  IDLE         -> LOAD_WEIGHTS  : on 'start' assertion
  LOAD_WEIGHTS -> COMPUTE       : after all tile weights loaded
  COMPUTE      -> ACTIVATE      : after 2N-1 compute cycles per tile
  ACTIVATE     -> STORE         : after applying ReLU
  STORE        -> COMPUTE       : if more tiles remain
  STORE        -> DONE          : if all tiles complete
  DONE         -> IDLE          : after 'done' acknowledged

Tiling Logic:
  For matrices larger than ARRAY_SIZE:
  - Outer loop: tile across M dimension (rows of output)
  - Middle loop: tile across N dimension (cols of output)
  - Inner loop: accumulate across K dimension (dot product)
  - Each tile computes a partial ARRAY_SIZE x ARRAY_SIZE block
  - Partial sums accumulated across K tiles
```

### 3.8 accelerator_top — Top-Level Module

```
Module: accelerator_top
Parameters:
  ARRAY_SIZE = 4
  DATA_WIDTH = 16
  FRAC_BITS  = 8
  BUF_DEPTH  = 4096
  ADDR_WIDTH = 12

Ports:
  Input:
    clk                          : wire
    rst_n                        : wire

    // Control interface (simplified AXI-Lite style)
    ctrl_start                   : wire
    ctrl_layer_config [31:0]     : wire     // {matrix_rows, matrix_cols, matrix_inner, flags}

    // Weight loading interface
    weight_wr_en                 : wire
    weight_wr_addr [ADDR_WIDTH-1:0] : wire
    weight_wr_data [DATA_WIDTH-1:0] : wire signed

    // Input loading interface
    input_wr_en                  : wire
    input_wr_addr [ADDR_WIDTH-1:0]  : wire
    input_wr_data [DATA_WIDTH-1:0]  : wire signed

  Output:
    status_busy                  : wire
    status_done                  : wire

    // Result reading interface
    result_rd_addr [ADDR_WIDTH-1:0] : wire
    result_rd_data [DATA_WIDTH-1:0] : wire signed

Internal Connections:
  control_unit <-> weight_buffer : address + read enable
  control_unit <-> input_buffer  : address + read enable
  control_unit <-> systolic_array: enable + clear signals
  weight_buffer -> systolic_array: weight data (via column distribution)
  input_buffer  -> data_feeder   : activation data
  data_feeder   -> systolic_array: skewed activations
  systolic_array -> relu         : raw accumulator outputs
  relu -> output_buffer          : activated results
  control_unit <-> output_buffer : address + write enable
```

## 4. Data Flow for Matrix Multiply C = A * B

For A[M x K] * B[K x N] = C[M x N] on a 4x4 array:

### 4.1 Single Tile (4x4 * 4x4)

```
Cycle 0:   Load weights B[0..3][0..3] into PE grid (4 cycles)
Cycle 4:   Start streaming A rows with skew:
           Row 0: A[0][0], A[0][1], A[0][2], A[0][3], ...
           Row 1:    0   , A[1][0], A[1][1], A[1][2], A[1][3], ...
           Row 2:    0   ,    0   , A[2][0], A[2][1], A[2][2], A[2][3], ...
           Row 3:    0   ,    0   ,    0   , A[3][0], A[3][1], A[3][2], A[3][3]
Cycle 4+6: All results available at bottom (2*4-1 = 7 compute cycles)
Cycle 11:  Apply ReLU, store to output buffer
```

### 4.2 Tiled Operation (128x64 * 64x10)

```
For layer 2 (128 -> 64 -> 10): A[64x10] tiled as:
  - M tiles: ceil(64/4) = 16 row tiles
  - N tiles: ceil(10/4) = 3 col tiles (last padded)
  - K tiles: ceil(64/4) = 16 inner tiles (accumulated)
  - Total tiles: 16 * 3 * 16 = 768 tile operations
  - Each tile: ~11 cycles
  - Total: ~8,448 cycles for one layer
```

## 5. Tiling Strategy

When matrix dimensions exceed array size, we tile:

1. **K-dimension tiling (accumulation):** Multiple tiles contribute to the same
   output element. Partial sums must be accumulated across tiles. The accumulator
   is NOT cleared between K-tiles.

2. **M/N-dimension tiling (spatial):** Independent output blocks. Accumulator IS
   cleared when starting a new spatial tile.

3. **Padding:** When dimensions don't divide evenly by ARRAY_SIZE, we pad inputs
   with zeros. This is handled in the testbench/software, not in hardware.

## 6. MNIST Inference Pipeline

```
Layer 1: FC 784 -> 128, ReLU
  Input:  784 pixel values (Q8.8, normalized to [0, 1))
  Weight: 784 x 128 matrix (pre-loaded)
  Output: 128 activations

Layer 2: FC 128 -> 64, ReLU
  Input:  128 activations from Layer 1
  Weight: 128 x 64 matrix
  Output: 64 activations

Layer 3: FC 64 -> 10 (no ReLU — raw logits for argmax)
  Input:  64 activations from Layer 2
  Weight: 64 x 10 matrix
  Output: 10 class scores

Classification: argmax(output[0..9])
```

## 7. Performance Estimates

| Metric                | 4x4 Array      | 8x8 Array      |
|-----------------------|-----------------|-----------------|
| PEs                   | 16              | 64              |
| MACs per cycle        | 16              | 64              |
| Layer 1 tiles         | 196 * 32 * 196  | 98 * 16 * 98    |
| Layer 1 est. cycles   | ~135K           | ~18K            |
| Layer 2 tiles         | 32 * 16 * 32    | 16 * 8 * 8      |
| Layer 2 est. cycles   | ~18K            | ~2K             |
| Layer 3 tiles         | 16 * 3 * 16     | 8 * 2 * 8       |
| Layer 3 est. cycles   | ~8K             | ~1.5K           |
| Total est. cycles     | ~161K           | ~21.5K          |
| PE utilization (L3)   | 62.5% (10/16)   | 15.6% (10/64)   |

## 8. Verification Plan

### Unit Tests
1. **mac_pe:** Verify multiply-accumulate with known Q8.8 values, test overflow, test clear
2. **relu:** Verify positive passthrough, negative clamp to zero, zero handling
3. **systolic_array:** 4x4 identity matrix multiply, random matrix multiply vs NumPy
4. **data_feeder:** Verify correct skew timing with known input sequence
5. **buffers:** Write/read verification, boundary addresses

### Integration Tests
1. **End-to-end:** Load weights -> compute -> verify results for known matrix
2. **Multi-layer:** Chain layer 1 -> layer 2 -> layer 3 with known weights
3. **MNIST inference:** Full digit classification with trained weights
