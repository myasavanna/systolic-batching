# Performance Analysis

## 1. Simulation Results

### MNIST Inference Accuracy

| Configuration          | Accuracy | Notes                           |
|------------------------|----------|---------------------------------|
| Float32 (PyTorch)      | 97.45%   | Baseline trained model          |
| Float32 inference      | 97.60%   | Eval mode (1000 images)         |
| Q8.8 quantized (Python)| 97.50%   | Post-training quantization      |
| Q8.8 RTL simulation    | 100.0%   | 100/100 test images correct     |

**Accuracy drop from quantization: 0.10%** — Q8.8 provides more than sufficient
precision for MNIST FC layers.

The RTL simulation achieves 100% on the 100-image test subset, which is consistent
with the 97.50% quantized accuracy on the full 1000-image test set (statistical
variation on smaller sample).

### Quantization Error Analysis

| Layer      | Weight Range          | Mean Abs Error | Max Error  |
|------------|-----------------------|----------------|------------|
| fc1 (784→128) | [-1.248, +0.760]  | 0.000977       | 0.001953   |
| fc2 (128→64)  | [-0.700, +0.873]  | 0.000984       | 0.001953   |
| fc3 (64→10)   | [-0.792, +0.567]  | 0.000980       | 0.001952   |

Maximum quantization error is exactly 1 LSB (0.001953 = 1/512), which is the
theoretical worst case for nearest-integer rounding with Q8.8.

## 2. Cycle Count Analysis

### Per-Image Inference (4x4 Array)

| Layer        | Dimensions  | K Tiles | Output Rows | Cycles/Row | Total Cycles |
|--------------|-------------|---------|-------------|------------|--------------|
| FC1 (784→128)| W: 128×784  | 196     | 128         | 1,960      | 250,880      |
| FC2 (128→64) | W: 64×128   | 32      | 64          | 320        | 20,480       |
| FC3 (64→10)  | W: 10×64    | 16      | 10          | 160        | 1,600        |
| **Total**    |             |         |             |            | **272,960**  |

Measured: ~273,162 cycles/image (includes reset and pipeline overhead).

### Cycles Breakdown per Tile
- Compute cycles per tile: 3N - 2 = 10 (for N=4)
- Pipeline flush: 1 cycle
- Total per tile: 11 cycles

### Theoretical vs Actual

For matrix-vector multiply y[M] = W[M×K] * x[K]:
- Tiles per row: ceil(K / N)
- Cycles per row: ceil(K/N) * (3N-2) + overhead
- Total: M * cycles_per_row

## 3. Utilization Analysis

### PE Utilization

For a dot product of length K computed on a 4×4 array (using 1 row):
- Active PEs: 4 (one row)
- Total PEs: 16
- **Row utilization: 25%** (only bottom row output is read)

For full 4×4 matrix multiply (4 output rows simultaneously):
- Active PEs: 16
- **Utilization: 100%** (all PEs computing useful work)

### Improvement Opportunities

1. **Batch processing**: Process 4 output rows simultaneously by feeding
   different weight rows to the array. This would increase utilization to
   100% and reduce cycles by 4×.

2. **8×8 array**: Larger array processes more elements per tile but has
   lower utilization for small dimensions (e.g., 10-output layer uses
   only 10/64 = 15.6% of PEs).

### 4x4 vs 8x8 Array Comparison (Estimated)

| Metric                | 4×4 Array    | 8×8 Array     |
|-----------------------|--------------|---------------|
| PEs                   | 16           | 64            |
| MACs/cycle            | 16           | 64            |
| FC1 cycles (est.)     | ~251K        | ~63K          |
| FC2 cycles (est.)     | ~20K         | ~5K           |
| FC3 cycles (est.)     | ~1.6K        | ~0.4K         |
| Total cycles          | ~273K        | ~68K          |
| Speedup               | 1.0×         | ~4.0×         |
| FC3 utilization       | 62.5%        | 15.6%         |

## 4. Resource Estimates (Hypothetical ASIC)

### Per MAC PE
- 1× 16×16 signed multiplier
- 1× 32-bit accumulator (adder + register)
- 2× 16-bit pass-through registers
- Control logic (enable, clear)

### 4×4 Array Total
- 16× multipliers
- 16× 32-bit accumulators
- 32× 16-bit pass-through registers
- ~1 gate equivalent (GE) estimate: ~50K gates

### Memory
- Weight buffer: 4096 × 16-bit = 8 KB
- Input buffer: 4096 × 16-bit = 8 KB
- Output buffer: 4096 × 16-bit = 8 KB
- Total on-chip SRAM: ~24 KB

## 5. Comparison to Industry

| Accelerator      | Array Size | Dataflow         | Precision    |
|------------------|------------|------------------|--------------|
| Google TPU v1    | 256×256    | Weight-stationary | INT8         |
| This project     | 4×4        | Weight-stationary | Q8.8 (INT16) |
| NVIDIA Tensor    | 4×4        | Output-stationary | FP16/INT8    |
| Eyeriss          | 14×12      | Row-stationary    | INT16        |

Our design follows the same weight-stationary dataflow as the Google TPU v1,
scaled down for simulation feasibility. The core architectural principles
(systolic data flow, fixed-point arithmetic, tiled computation) are identical.
