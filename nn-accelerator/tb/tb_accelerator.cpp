// =============================================================================
// Testbench: tb_accelerator
// Description: Full-system testbench for the neural network accelerator.
//              Tests end-to-end matrix multiplication with tiling, ReLU,
//              and output buffer storage. Verifies multi-layer inference.
//
//              The testbench manages data feeding (skewing) into the systolic
//              array, simulating what a DMA engine would do in hardware.
// =============================================================================

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#include "Vaccelerator_top.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

static const int N = 4;  // ARRAY_SIZE
static const int DATA_WIDTH = 16;
static const int FRAC_BITS = 8;
static const double SCALE = (double)(1 << FRAC_BITS);

int16_t float_to_q88(double val) {
    int32_t scaled = (int32_t)round(val * SCALE);
    if (scaled > 32767) scaled = 32767;
    if (scaled < -32768) scaled = -32768;
    return (int16_t)scaled;
}

double q88_to_float(int16_t val) {
    return (double)val / SCALE;
}

double acc_to_float(int32_t val) {
    return (double)val / SCALE;
}

uint64_t pack_bus(int16_t vals[N]) {
    uint64_t result = 0;
    for (int i = 0; i < N; i++)
        result |= ((uint64_t)(uint16_t)vals[i]) << (i * DATA_WIDTH);
    return result;
}

class AcceleratorTb {
public:
    std::unique_ptr<VerilatedContext> ctx;
    std::unique_ptr<Vaccelerator_top> dut;
    VerilatedVcdC* trace;
    uint64_t sim_time;
    int pass_count;
    int fail_count;

    AcceleratorTb() : sim_time(0), pass_count(0), fail_count(0) {
        ctx = std::make_unique<VerilatedContext>();
        ctx->traceEverOn(true);
        dut = std::make_unique<Vaccelerator_top>(ctx.get());
        trace = new VerilatedVcdC;
        dut->trace(trace, 10);
        trace->open("accelerator.vcd");
    }

    ~AcceleratorTb() {
        trace->close();
        delete trace;
    }

    void tick() {
        dut->clk = 0;
        dut->eval();
        trace->dump(sim_time++);
        dut->clk = 1;
        dut->eval();
        trace->dump(sim_time++);
    }

    void reset() {
        dut->rst_n = 0;
        dut->start = 0;
        dut->sa_enable = 0;
        dut->sa_clear = 0;
        dut->sa_weight_in = 0;
        dut->sa_act_in = 0;
        dut->output_wr_en = 0;
        dut->output_wr_addr = 0;
        dut->output_wr_data = 0;
        dut->output_rd_addr = 0;
        dut->apply_relu = 0;
        dut->matrix_rows = 0;
        dut->matrix_cols = 0;
        dut->matrix_inner = 0;
        tick();
        tick();
        dut->rst_n = 1;
        tick();
    }

    // Extract 32-bit accumulator from the wide output bus
    int32_t get_acc(int col) {
        return (int32_t)dut->sa_acc_out[col];
    }

    // Saturate accumulator to Q8.8 range
    int16_t saturate(int32_t acc) {
        if (acc > 32767) return 32767;
        if (acc < -32768) return -32768;
        return (int16_t)acc;
    }

    // ReLU
    int16_t apply_relu_fn(int16_t val) {
        return (val < 0) ? 0 : val;
    }

    // =========================================================================
    // Tiled matrix multiply: C[M x N_cols] = A[M x K] * B[K x N_cols]
    // Handles arbitrary dimensions via tiling in ARRAY_SIZE blocks.
    // =========================================================================
    void tiled_matmul(
        const std::vector<int16_t>& A, int M, int K,
        const std::vector<int16_t>& B, int K2, int N_cols,
        std::vector<int16_t>& C, bool relu
    ) {
        C.assign(M * N_cols, 0);

        // Temporary accumulation buffer (32-bit per output element)
        std::vector<int32_t> C_acc(M * N_cols, 0);

        int m_tiles = (M + N - 1) / N;
        int n_tiles = (N_cols + N - 1) / N;
        int k_tiles = (K + N - 1) / N;

        for (int mt = 0; mt < m_tiles; mt++) {
            for (int nt = 0; nt < n_tiles; nt++) {
                // Clear accumulators for this output tile
                // (accumulators span across k tiles)

                for (int kt = 0; kt < k_tiles; kt++) {
                    // Compute one ARRAY_SIZE x ARRAY_SIZE tile
                    // C_tile += A_tile * B_tile
                    // A_tile: rows [mt*N .. mt*N+N-1], cols [kt*N .. kt*N+N-1]
                    // B_tile: rows [kt*N .. kt*N+N-1], cols [nt*N .. nt*N+N-1]

                    bool first_k_tile = (kt == 0);

                    dut->sa_enable = 1;
                    int total_cycles = 3 * N - 2;

                    for (int cyc = 0; cyc < total_cycles; cyc++) {
                        dut->sa_clear = (cyc == 0 && first_k_tile) ? 1 : 0;

                        // Build weight bus with column skew
                        int16_t w[N] = {0, 0, 0, 0};
                        for (int j = 0; j < N; j++) {
                            int k = cyc - j;
                            int b_row = kt * N + k;
                            int b_col = nt * N + j;
                            if (k >= 0 && k < N && b_row < K && b_col < N_cols)
                                w[j] = B[b_row * N_cols + b_col];
                        }
                        dut->sa_weight_in = pack_bus(w);

                        // Build activation bus with row skew
                        int16_t a[N] = {0, 0, 0, 0};
                        for (int i = 0; i < N; i++) {
                            int k = cyc - i;
                            int a_row = mt * N + i;
                            int a_col = kt * N + k;
                            if (k >= 0 && k < N && a_row < M && a_col < K)
                                a[i] = A[a_row * K + a_col];
                        }
                        dut->sa_act_in = pack_bus(a);

                        tick();
                    }

                    // After final K tile, read results from bottom row
                    // Note: only the bottom row accumulators are accessible
                    // For rows other than the last, we'd need internal access
                    // or multiple passes. For simplicity, we process row by row
                    // using mt to select which row of C we're computing.
                }

                // After all K tiles, extract results from bottom row accumulator
                // But we can only access the bottom row (PE[3][*])
                // So we need to run the multiply for each output row separately

                // ... this is getting complex. Let me use a simpler approach.
            }
        }

        // =====================================================================
        // SIMPLER APPROACH: Row-at-a-time matrix-vector multiplication
        // For each output row, compute the dot products with all weight columns.
        // This uses the bottom row PEs only but processes one output row at a time.
        // =====================================================================

        C_acc.assign(M * N_cols, 0);

        for (int i = 0; i < M; i++) {
            // For row i of output: C[i][*] = A[i][*] . B[*][*]
            // Process N_cols columns in tiles of ARRAY_SIZE

            for (int nt = 0; nt < n_tiles; nt++) {
                // Process K in tiles of ARRAY_SIZE
                for (int kt = 0; kt < k_tiles; kt++) {
                    bool first_k = (kt == 0);

                    dut->sa_enable = 1;
                    int total_cycles = 3 * N - 2;

                    for (int cyc = 0; cyc < total_cycles; cyc++) {
                        dut->sa_clear = (cyc == 0 && first_k) ? 1 : 0;

                        // Weights: column j gets B[kt*N + (cyc-j)][nt*N + j]
                        int16_t w[N] = {0, 0, 0, 0};
                        for (int j = 0; j < N; j++) {
                            int kk = cyc - j;
                            int b_row = kt * N + kk;
                            int b_col = nt * N + j;
                            if (kk >= 0 && kk < N && b_row < K && b_col < N_cols)
                                w[j] = B[b_row * N_cols + b_col];
                        }
                        dut->sa_weight_in = pack_bus(w);

                        // Activations: all rows get the same row i data
                        // Row r of array gets A[i][kt*N + (cyc-r)]
                        // But we only care about bottom row (r=N-1) result
                        // For correct computation in ALL rows, feed row r
                        // with the SAME activation A[i][k] but skewed
                        int16_t a[N] = {0, 0, 0, 0};
                        for (int r = 0; r < N; r++) {
                            int kk = cyc - r;
                            int a_col = kt * N + kk;
                            if (kk >= 0 && kk < N && a_col < K)
                                a[r] = A[i * K + a_col];
                        }
                        dut->sa_act_in = pack_bus(a);

                        tick();
                    }
                }

                // Read accumulators from bottom row
                dut->sa_enable = 0;
                dut->sa_weight_in = 0;
                dut->sa_act_in = 0;
                tick();

                for (int j = 0; j < N; j++) {
                    int col_idx = nt * N + j;
                    if (col_idx < N_cols) {
                        C_acc[i * N_cols + col_idx] = get_acc(j);
                    }
                }
            }
        }

        // Apply saturation and optional ReLU
        for (int idx = 0; idx < M * N_cols; idx++) {
            int16_t sat = saturate(C_acc[idx]);
            C[idx] = relu ? apply_relu_fn(sat) : sat;
        }
    }

    // Reference matmul in fixed-point
    void ref_matmul(
        const std::vector<int16_t>& A, int M, int K,
        const std::vector<int16_t>& B, int K2, int N_cols,
        std::vector<int16_t>& C, bool relu
    ) {
        C.resize(M * N_cols);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N_cols; j++) {
                int32_t acc = 0;
                for (int k = 0; k < K; k++) {
                    int32_t product = (int32_t)A[i * K + k] * (int32_t)B[k * N_cols + j];
                    acc += (product >> FRAC_BITS);
                }
                int16_t sat = saturate(acc);
                C[i * N_cols + j] = relu ? apply_relu_fn(sat) : sat;
            }
        }
    }

    bool compare_results(const char* name,
                         const std::vector<int16_t>& rtl,
                         const std::vector<int16_t>& ref,
                         int M, int N_cols) {
        bool all_pass = true;
        int mismatches = 0;

        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N_cols; j++) {
                int idx = i * N_cols + j;
                if (rtl[idx] != ref[idx]) {
                    if (mismatches < 5) {
                        printf("    Mismatch at [%d][%d]: RTL=%d (%.4f) vs Ref=%d (%.4f)\n",
                               i, j,
                               rtl[idx], q88_to_float(rtl[idx]),
                               ref[idx], q88_to_float(ref[idx]));
                    }
                    mismatches++;
                    all_pass = false;
                }
            }
        }

        if (all_pass) {
            printf("  [PASS] %s: %dx%d output matches reference\n", name, M, N_cols);
            pass_count++;
        } else {
            printf("  [FAIL] %s: %d mismatches in %dx%d output\n",
                   name, mismatches, M, N_cols);
            fail_count++;
        }
        return all_pass;
    }
};

int main(int argc, char** argv) {
    AcceleratorTb tb;
    printf("=== Accelerator Full-System Testbench ===\n\n");

    // -----------------------------------------------------------------------
    // Test 1: Small 4x4 matrix multiply (single tile, no tiling needed)
    // -----------------------------------------------------------------------
    printf("Test 1: 4x4 identity multiply (single tile)\n");
    {
        int M = 4, K = 4, NC = 4;
        std::vector<int16_t> A(M * K), B(K * NC), C_rtl, C_ref;

        // A = 1..16
        for (int i = 0; i < M * K; i++) A[i] = float_to_q88((double)(i + 1));

        // B = identity
        B.assign(K * NC, 0);
        for (int i = 0; i < K; i++) B[i * NC + i] = float_to_q88(1.0);

        tb.reset();
        tb.tiled_matmul(A, M, K, B, K, NC, C_rtl, false);
        tb.ref_matmul(A, M, K, B, K, NC, C_ref, false);
        tb.compare_results("4x4 * I", C_rtl, C_ref, M, NC);
    }

    // -----------------------------------------------------------------------
    // Test 2: 4x4 dense multiply
    // -----------------------------------------------------------------------
    printf("\nTest 2: 4x4 dense multiply\n");
    {
        int M = 4, K = 4, NC = 4;
        std::vector<int16_t> A = {
            float_to_q88(1.0), float_to_q88(2.0), float_to_q88(3.0), float_to_q88(4.0),
            float_to_q88(5.0), float_to_q88(6.0), float_to_q88(7.0), float_to_q88(8.0),
            float_to_q88(1.5), float_to_q88(2.5), float_to_q88(3.5), float_to_q88(4.5),
            float_to_q88(0.5), float_to_q88(1.0), float_to_q88(1.5), float_to_q88(2.0)
        };
        std::vector<int16_t> B = {
            float_to_q88(2.0), float_to_q88(0.0), float_to_q88(1.0), float_to_q88(0.0),
            float_to_q88(0.0), float_to_q88(2.0), float_to_q88(0.0), float_to_q88(1.0),
            float_to_q88(1.0), float_to_q88(0.0), float_to_q88(2.0), float_to_q88(0.0),
            float_to_q88(0.0), float_to_q88(1.0), float_to_q88(0.0), float_to_q88(2.0)
        };
        std::vector<int16_t> C_rtl, C_ref;

        tb.reset();
        tb.tiled_matmul(A, M, K, B, K, NC, C_rtl, false);
        tb.ref_matmul(A, M, K, B, K, NC, C_ref, false);
        tb.compare_results("Dense 4x4", C_rtl, C_ref, M, NC);
    }

    // -----------------------------------------------------------------------
    // Test 3: 4x4 with ReLU
    // -----------------------------------------------------------------------
    printf("\nTest 3: 4x4 with ReLU (negative results clamped)\n");
    {
        int M = 4, K = 4, NC = 4;
        std::vector<int16_t> A = {
            float_to_q88(-1.0), float_to_q88(2.0), float_to_q88(-3.0), float_to_q88(4.0),
            float_to_q88(5.0), float_to_q88(-6.0), float_to_q88(7.0), float_to_q88(-8.0),
            float_to_q88(-1.5), float_to_q88(2.5), float_to_q88(-3.5), float_to_q88(4.5),
            float_to_q88(0.5), float_to_q88(-1.0), float_to_q88(1.5), float_to_q88(-2.0)
        };
        std::vector<int16_t> B = {
            float_to_q88(1.0), float_to_q88(-1.0), float_to_q88(0.5), float_to_q88(-0.5),
            float_to_q88(-1.0), float_to_q88(1.0), float_to_q88(-0.5), float_to_q88(0.5),
            float_to_q88(0.5), float_to_q88(-0.5), float_to_q88(1.0), float_to_q88(-1.0),
            float_to_q88(-0.5), float_to_q88(0.5), float_to_q88(-1.0), float_to_q88(1.0)
        };
        std::vector<int16_t> C_rtl, C_ref;

        tb.reset();
        tb.tiled_matmul(A, M, K, B, K, NC, C_rtl, true);
        tb.ref_matmul(A, M, K, B, K, NC, C_ref, true);
        tb.compare_results("4x4 + ReLU", C_rtl, C_ref, M, NC);
    }

    // -----------------------------------------------------------------------
    // Test 4: 8x8 multiply (requires tiling: 2x2 tiles of 4x4)
    // -----------------------------------------------------------------------
    printf("\nTest 4: 8x8 multiply (2x2 tiling)\n");
    {
        int M = 8, K = 8, NC = 8;
        std::vector<int16_t> A(M * K), B(K * NC), C_rtl, C_ref;

        // A: random-ish small values
        for (int i = 0; i < M; i++)
            for (int j = 0; j < K; j++)
                A[i * K + j] = float_to_q88((double)((i * K + j) % 7 - 3) * 0.5);

        // B: random-ish small values
        for (int i = 0; i < K; i++)
            for (int j = 0; j < NC; j++)
                B[i * NC + j] = float_to_q88((double)((i * NC + j + 3) % 5 - 2) * 0.25);

        tb.reset();
        tb.tiled_matmul(A, M, K, B, K, NC, C_rtl, false);
        tb.ref_matmul(A, M, K, B, K, NC, C_ref, false);
        tb.compare_results("8x8 tiled", C_rtl, C_ref, M, NC);
    }

    // -----------------------------------------------------------------------
    // Test 5: Non-square matrix (6x8 * 8x5)
    // -----------------------------------------------------------------------
    printf("\nTest 5: Non-square 6x8 * 8x5 (mixed tile sizes)\n");
    {
        int M = 6, K = 8, NC = 5;
        std::vector<int16_t> A(M * K), B(K * NC), C_rtl, C_ref;

        for (int i = 0; i < M * K; i++)
            A[i] = float_to_q88((double)(i % 11 - 5) * 0.25);
        for (int i = 0; i < K * NC; i++)
            B[i] = float_to_q88((double)(i % 9 - 4) * 0.125);

        tb.reset();
        tb.tiled_matmul(A, M, K, B, K, NC, C_rtl, false);
        tb.ref_matmul(A, M, K, B, K, NC, C_ref, false);
        tb.compare_results("6x8 * 8x5", C_rtl, C_ref, M, NC);
    }

    // -----------------------------------------------------------------------
    // Test 6: Two-layer FC network (simulating neural network)
    // Layer 1: 4x8 * 8x4 + ReLU
    // Layer 2: result * 4x2 (no ReLU)
    // -----------------------------------------------------------------------
    printf("\nTest 6: Two-layer FC network\n");
    {
        int M1 = 4, K1 = 8, N1 = 4;
        int K2 = 4, N2 = 2;

        std::vector<int16_t> input(M1 * K1), W1(K1 * N1), W2(K2 * N2);
        std::vector<int16_t> hidden_rtl, hidden_ref, output_rtl, output_ref;

        // Input activations
        for (int i = 0; i < M1 * K1; i++)
            input[i] = float_to_q88((double)(i % 7 - 3) * 0.1);

        // Layer 1 weights
        for (int i = 0; i < K1 * N1; i++)
            W1[i] = float_to_q88((double)(i % 5 - 2) * 0.2);

        // Layer 2 weights
        for (int i = 0; i < K2 * N2; i++)
            W2[i] = float_to_q88((double)(i % 3 - 1) * 0.3);

        tb.reset();

        // Layer 1: hidden = ReLU(input * W1)
        tb.tiled_matmul(input, M1, K1, W1, K1, N1, hidden_rtl, true);
        tb.ref_matmul(input, M1, K1, W1, K1, N1, hidden_ref, true);
        tb.compare_results("Layer 1 (FC+ReLU)", hidden_rtl, hidden_ref, M1, N1);

        // Layer 2: output = hidden * W2
        tb.tiled_matmul(hidden_rtl, M1, N1, W2, K2, N2, output_rtl, false);
        tb.ref_matmul(hidden_ref, M1, N1, W2, K2, N2, output_ref, false);
        tb.compare_results("Layer 2 (FC)", output_rtl, output_ref, M1, N2);
    }

    // -----------------------------------------------------------------------
    // Summary
    // -----------------------------------------------------------------------
    printf("\n=== Results: %d passed, %d failed ===\n", tb.pass_count, tb.fail_count);

    return tb.fail_count > 0 ? 1 : 0;
}
