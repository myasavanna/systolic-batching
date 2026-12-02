// =============================================================================
// Testbench: tb_systolic
// Description: Verilator C++ testbench for the 4x4 systolic array.
//              Verifies matrix multiplication with manual data skewing.
//              Compares RTL results against C++ reference computation.
//
// Verilator port mapping:
//   weight_in [63:0]  -> uint64_t  (4 x 16-bit packed)
//   act_in    [63:0]  -> uint64_t  (4 x 16-bit packed)
//   acc_out   [127:0] -> WData[4]  (4 x 32-bit packed)
// =============================================================================

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <memory>
#include "Vsystolic_array.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

static const int N = 4;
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

// Pack N x 16-bit values into a 64-bit bus
uint64_t pack_bus(int16_t vals[N]) {
    uint64_t result = 0;
    for (int i = 0; i < N; i++) {
        result |= ((uint64_t)(uint16_t)vals[i]) << (i * DATA_WIDTH);
    }
    return result;
}

// Extract 32-bit accumulator from WData[4] (128-bit packed bus)
int32_t extract_acc(const uint32_t* acc_out, int col) {
    return (int32_t)acc_out[col];
}

class SystolicTb {
public:
    std::unique_ptr<VerilatedContext> ctx;
    std::unique_ptr<Vsystolic_array> dut;
    VerilatedVcdC* trace;
    uint64_t sim_time;
    int pass_count;
    int fail_count;

    SystolicTb() : sim_time(0), pass_count(0), fail_count(0) {
        ctx = std::make_unique<VerilatedContext>();
        ctx->traceEverOn(true);
        dut = std::make_unique<Vsystolic_array>(ctx.get());
        trace = new VerilatedVcdC;
        dut->trace(trace, 10);
        trace->open("systolic_array.vcd");
    }

    ~SystolicTb() {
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
        dut->enable = 0;
        dut->clear_acc = 0;
        dut->weight_in = 0;
        dut->act_in = 0;
        tick();
        tick();
        dut->rst_n = 1;
        tick();
    }

    // Compute reference using fixed-point (matching RTL behavior exactly)
    void ref_matmul_fixed(int16_t A[N][N], int16_t B[N][N], int32_t C[N][N]) {
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                C[i][j] = 0;
                for (int k = 0; k < N; k++) {
                    int32_t product = (int32_t)A[i][k] * (int32_t)B[k][j];
                    C[i][j] += (product >> FRAC_BITS);
                }
            }
    }

    // Run a complete 4x4 matrix multiply with skewed input feeding
    //
    // Weight-stationary operation:
    // - Weights B[k][j] flow top-to-bottom through columns
    // - Activations A[i][k] flow left-to-right through rows
    // - Skewing: col j weight is delayed by j cycles
    //           row i activation is delayed by i cycles
    // Data must propagate through the pipeline: PE[i][j] receives data with
    // i+j cycles of delay. Total cycles = (2N-1) input + (N-1) drain = 3N-2.
    void run_matmul(int16_t A[N][N], int16_t B[N][N]) {
        reset();
        dut->enable = 1;

        // 2N-1 = 7 cycles of external input, then N-1 = 3 drain cycles
        int input_cycles = 2 * N - 1;
        int total_cycles = 3 * N - 2;  // = 10 for N=4

        for (int cyc = 0; cyc < total_cycles; cyc++) {
            dut->clear_acc = (cyc == 0) ? 1 : 0;

            // Build weight bus: weight_in[j] = B[cyc-j][j] if valid
            int16_t w[N] = {0, 0, 0, 0};
            if (cyc < input_cycles) {
                for (int j = 0; j < N; j++) {
                    int k = cyc - j;
                    if (k >= 0 && k < N)
                        w[j] = B[k][j];
                }
            }
            dut->weight_in = pack_bus(w);

            // Build activation bus: act_in[i] = A[i][cyc-i] if valid
            int16_t a[N] = {0, 0, 0, 0};
            if (cyc < input_cycles) {
                for (int i = 0; i < N; i++) {
                    int k = cyc - i;
                    if (k >= 0 && k < N)
                        a[i] = A[i][k];
                }
            }
            dut->act_in = pack_bus(a);

            tick();
        }

        // Final tick with enable off
        dut->enable = 0;
        dut->weight_in = 0;
        dut->act_in = 0;
        tick();
    }

    bool check_result(const char* test_name, int16_t A[N][N], int16_t B[N][N]) {
        int32_t C_ref[N][N];
        ref_matmul_fixed(A, B, C_ref);

        printf("  Reference C[%d][*] (bottom row, fixed-point):\n    [", N-1);
        for (int j = 0; j < N; j++)
            printf(" %8.3f", acc_to_float(C_ref[N-1][j]));
        printf(" ]\n");

        printf("  RTL acc_out[*] (bottom row):\n    [");
        bool all_pass = true;
        for (int j = 0; j < N; j++) {
            int32_t rtl_val = extract_acc(dut->acc_out.data(), j);
            double rtl_float = acc_to_float(rtl_val);
            double ref_float = acc_to_float(C_ref[N-1][j]);
            printf(" %8.3f", rtl_float);
            if (fabs(rtl_float - ref_float) > 0.02) all_pass = false;
        }
        printf(" ]\n");

        if (all_pass) {
            printf("  [PASS] %s\n", test_name);
            pass_count++;
        } else {
            printf("  [FAIL] %s\n", test_name);
            fail_count++;
        }
        return all_pass;
    }
};

int main(int argc, char** argv) {
    SystolicTb tb;
    printf("=== Systolic Array Testbench (4x4) ===\n\n");

    // -----------------------------------------------------------------------
    // Test 1: Identity matrix multiply (A * I = A)
    // -----------------------------------------------------------------------
    printf("Test 1: Identity matrix (A * I should give row 3 of A)\n");
    {
        int16_t A[N][N], I_mat[N][N];
        int val = 1;
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                A[i][j] = float_to_q88((double)val++);

        memset(I_mat, 0, sizeof(I_mat));
        for (int i = 0; i < N; i++)
            I_mat[i][i] = float_to_q88(1.0);

        tb.run_matmul(A, I_mat);
        tb.check_result("A * I", A, I_mat);
    }

    // -----------------------------------------------------------------------
    // Test 2: Scalar multiply (A * 2I)
    // -----------------------------------------------------------------------
    printf("\nTest 2: Scalar multiply (A * 2I)\n");
    {
        int16_t A[N][N], S[N][N];
        int val = 1;
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                A[i][j] = float_to_q88((double)val++);

        memset(S, 0, sizeof(S));
        for (int i = 0; i < N; i++)
            S[i][i] = float_to_q88(2.0);

        tb.run_matmul(A, S);
        tb.check_result("A * 2I", A, S);
    }

    // -----------------------------------------------------------------------
    // Test 3: Zero matrix
    // -----------------------------------------------------------------------
    printf("\nTest 3: Zero matrix (A * 0 = 0)\n");
    {
        int16_t A[N][N], Z[N][N];
        int val = 1;
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                A[i][j] = float_to_q88((double)val++);
                Z[i][j] = 0;
            }

        tb.run_matmul(A, Z);
        tb.check_result("A * 0", A, Z);
    }

    // -----------------------------------------------------------------------
    // Test 4: Full dense multiply
    // -----------------------------------------------------------------------
    printf("\nTest 4: Dense 4x4 multiply\n");
    {
        int16_t A[N][N] = {
            { float_to_q88(1.0), float_to_q88(2.0), float_to_q88(3.0), float_to_q88(4.0) },
            { float_to_q88(5.0), float_to_q88(6.0), float_to_q88(7.0), float_to_q88(8.0) },
            { float_to_q88(1.5), float_to_q88(2.5), float_to_q88(3.5), float_to_q88(4.5) },
            { float_to_q88(0.5), float_to_q88(1.0), float_to_q88(1.5), float_to_q88(2.0) }
        };
        int16_t B[N][N] = {
            { float_to_q88(2.0), float_to_q88(0.0), float_to_q88(1.0), float_to_q88(0.0) },
            { float_to_q88(0.0), float_to_q88(2.0), float_to_q88(0.0), float_to_q88(1.0) },
            { float_to_q88(1.0), float_to_q88(0.0), float_to_q88(2.0), float_to_q88(0.0) },
            { float_to_q88(0.0), float_to_q88(1.0), float_to_q88(0.0), float_to_q88(2.0) }
        };
        // C[3] = [0.5*2+0+1.5*1+0, 0+1.0*2+0+2.0*1, 0.5*1+0+1.5*2+0, 0+1.0*1+0+2.0*2]
        //      = [2.5, 4.0, 3.5, 5.0]

        tb.run_matmul(A, B);
        tb.check_result("Dense 4x4", A, B);
    }

    // -----------------------------------------------------------------------
    // Test 5: Negative values
    // -----------------------------------------------------------------------
    printf("\nTest 5: Negative values\n");
    {
        int16_t A[N][N] = {
            { float_to_q88(-1.0), float_to_q88(2.0),  float_to_q88(-3.0), float_to_q88(4.0) },
            { float_to_q88(5.0),  float_to_q88(-6.0), float_to_q88(7.0),  float_to_q88(-8.0) },
            { float_to_q88(-1.5), float_to_q88(2.5),  float_to_q88(-3.5), float_to_q88(4.5) },
            { float_to_q88(0.5),  float_to_q88(-1.0), float_to_q88(1.5),  float_to_q88(-2.0) }
        };
        int16_t B[N][N] = {
            { float_to_q88(1.0),  float_to_q88(-1.0), float_to_q88(0.5),  float_to_q88(-0.5) },
            { float_to_q88(-1.0), float_to_q88(1.0),  float_to_q88(-0.5), float_to_q88(0.5) },
            { float_to_q88(0.5),  float_to_q88(-0.5), float_to_q88(1.0),  float_to_q88(-1.0) },
            { float_to_q88(-0.5), float_to_q88(0.5),  float_to_q88(-1.0), float_to_q88(1.0) }
        };

        tb.run_matmul(A, B);
        tb.check_result("Negative mixed", A, B);
    }

    // -----------------------------------------------------------------------
    // Summary
    // -----------------------------------------------------------------------
    printf("\n=== Results: %d passed, %d failed ===\n", tb.pass_count, tb.fail_count);

    return tb.fail_count > 0 ? 1 : 0;
}
