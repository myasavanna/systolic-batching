// =============================================================================
// Testbench: tb_mac_pe
// Description: Verilator C++ testbench for the MAC Processing Element.
//              Verifies fixed-point multiply-accumulate, data forwarding,
//              accumulator clearing, and edge cases.
// =============================================================================

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <memory>
#include "Vmac_pe.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

// Q8.8 fixed-point conversion helpers
static const int FRAC_BITS = 8;
static const double SCALE = (double)(1 << FRAC_BITS);  // 256.0

int16_t float_to_q88(double val) {
    int32_t scaled = (int32_t)round(val * SCALE);
    // Clamp to Q8.8 range [-128.0, +127.99609375]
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

class MacPeTb {
public:
    std::unique_ptr<VerilatedContext> ctx;
    std::unique_ptr<Vmac_pe> dut;
    VerilatedVcdC* trace;
    uint64_t sim_time;
    int pass_count;
    int fail_count;

    MacPeTb() : sim_time(0), pass_count(0), fail_count(0) {
        ctx = std::make_unique<VerilatedContext>();
        ctx->traceEverOn(true);
        dut = std::make_unique<Vmac_pe>(ctx.get());
        trace = new VerilatedVcdC;
        dut->trace(trace, 5);
        trace->open("mac_pe.vcd");
    }

    ~MacPeTb() {
        trace->close();
        delete trace;
    }

    void tick() {
        // Falling edge
        dut->clk = 0;
        dut->eval();
        trace->dump(sim_time++);

        // Rising edge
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

    void check(const char* test_name, bool condition) {
        if (condition) {
            printf("  [PASS] %s\n", test_name);
            pass_count++;
        } else {
            printf("  [FAIL] %s\n", test_name);
            fail_count++;
        }
    }

    void check_acc(const char* test_name, int32_t actual, double expected_float, double tolerance = 0.02) {
        double actual_float = acc_to_float(actual);
        double diff = fabs(actual_float - expected_float);
        bool ok = diff <= tolerance;
        if (ok) {
            printf("  [PASS] %s: acc = %.4f (expected %.4f)\n", test_name, actual_float, expected_float);
            pass_count++;
        } else {
            printf("  [FAIL] %s: acc = %.4f (expected %.4f, diff = %.4f)\n",
                   test_name, actual_float, expected_float, diff);
            fail_count++;
        }
    }
};

int main(int argc, char** argv) {
    MacPeTb tb;
    printf("=== MAC PE Testbench ===\n\n");

    // -----------------------------------------------------------------------
    // Test 1: Basic multiply-accumulate
    // -----------------------------------------------------------------------
    printf("Test 1: Basic multiply-accumulate (2.5 * 3.0 = 7.5)\n");
    tb.reset();

    tb.dut->enable = 1;
    tb.dut->clear_acc = 1;
    tb.dut->weight_in = float_to_q88(2.5);
    tb.dut->act_in = float_to_q88(3.0);
    tb.tick();

    tb.check_acc("2.5 * 3.0", (int32_t)tb.dut->acc_out, 7.5);
    tb.check("weight forwarded", tb.dut->weight_out == float_to_q88(2.5));
    tb.check("act forwarded", tb.dut->act_out == float_to_q88(3.0));

    // -----------------------------------------------------------------------
    // Test 2: Accumulation (add 1.5 * 2.0 = 3.0 to existing 7.5)
    // -----------------------------------------------------------------------
    printf("\nTest 2: Accumulation (7.5 + 1.5 * 2.0 = 10.5)\n");
    tb.dut->clear_acc = 0;
    tb.dut->weight_in = float_to_q88(1.5);
    tb.dut->act_in = float_to_q88(2.0);
    tb.tick();

    tb.check_acc("7.5 + 1.5 * 2.0", (int32_t)tb.dut->acc_out, 10.5);

    // -----------------------------------------------------------------------
    // Test 3: Negative values
    // -----------------------------------------------------------------------
    printf("\nTest 3: Negative values (-3.25 * 4.0 = -13.0)\n");
    tb.dut->clear_acc = 1;
    tb.dut->weight_in = float_to_q88(-3.25);
    tb.dut->act_in = float_to_q88(4.0);
    tb.tick();

    tb.check_acc("-3.25 * 4.0", (int32_t)tb.dut->acc_out, -13.0);

    // -----------------------------------------------------------------------
    // Test 4: Both negative (-2.0 * -3.0 = 6.0)
    // -----------------------------------------------------------------------
    printf("\nTest 4: Both negative (-2.0 * -3.0 = 6.0)\n");
    tb.dut->clear_acc = 1;
    tb.dut->weight_in = float_to_q88(-2.0);
    tb.dut->act_in = float_to_q88(-3.0);
    tb.tick();

    tb.check_acc("-2.0 * -3.0", (int32_t)tb.dut->acc_out, 6.0);

    // -----------------------------------------------------------------------
    // Test 5: Zero multiplication
    // -----------------------------------------------------------------------
    printf("\nTest 5: Zero multiplication (0.0 * 5.0 = 0.0)\n");
    tb.dut->clear_acc = 1;
    tb.dut->weight_in = float_to_q88(0.0);
    tb.dut->act_in = float_to_q88(5.0);
    tb.tick();

    tb.check_acc("0.0 * 5.0", (int32_t)tb.dut->acc_out, 0.0);

    // -----------------------------------------------------------------------
    // Test 6: Fractional precision (0.25 * 0.5 = 0.125)
    // -----------------------------------------------------------------------
    printf("\nTest 6: Fractional precision (0.25 * 0.5 = 0.125)\n");
    tb.dut->clear_acc = 1;
    tb.dut->weight_in = float_to_q88(0.25);
    tb.dut->act_in = float_to_q88(0.5);
    tb.tick();

    tb.check_acc("0.25 * 0.5", (int32_t)tb.dut->acc_out, 0.125);

    // -----------------------------------------------------------------------
    // Test 7: Multi-step accumulation (dot product: [1,2,3,4] . [5,6,7,8] = 70)
    // -----------------------------------------------------------------------
    printf("\nTest 7: Dot product [1,2,3,4] . [5,6,7,8] = 70\n");
    double weights[] = {1.0, 2.0, 3.0, 4.0};
    double acts[]    = {5.0, 6.0, 7.0, 8.0};

    for (int i = 0; i < 4; i++) {
        tb.dut->clear_acc = (i == 0) ? 1 : 0;
        tb.dut->weight_in = float_to_q88(weights[i]);
        tb.dut->act_in = float_to_q88(acts[i]);
        tb.tick();
    }

    tb.check_acc("dot product = 70", (int32_t)tb.dut->acc_out, 70.0);

    // -----------------------------------------------------------------------
    // Test 8: Enable signal (should hold state when disabled)
    // -----------------------------------------------------------------------
    printf("\nTest 8: Enable signal (disabled should hold state)\n");
    int32_t saved_acc = (int32_t)tb.dut->acc_out;
    tb.dut->enable = 0;
    tb.dut->weight_in = float_to_q88(100.0);
    tb.dut->act_in = float_to_q88(100.0);
    tb.tick();
    tb.tick();

    tb.check("acc unchanged when disabled", (int32_t)tb.dut->acc_out == saved_acc);

    // -----------------------------------------------------------------------
    // Test 9: Clear accumulator
    // -----------------------------------------------------------------------
    printf("\nTest 9: Clear accumulator resets to new product\n");
    tb.dut->enable = 1;
    tb.dut->clear_acc = 1;
    tb.dut->weight_in = float_to_q88(1.0);
    tb.dut->act_in = float_to_q88(1.0);
    tb.tick();

    tb.check_acc("cleared to 1.0 * 1.0", (int32_t)tb.dut->acc_out, 1.0);

    // -----------------------------------------------------------------------
    // Test 10: Large values near range limit
    // -----------------------------------------------------------------------
    printf("\nTest 10: Large values (100.0 * 1.25 = 125.0)\n");
    tb.dut->clear_acc = 1;
    tb.dut->weight_in = float_to_q88(100.0);
    tb.dut->act_in = float_to_q88(1.25);
    tb.tick();

    tb.check_acc("100.0 * 1.25", (int32_t)tb.dut->acc_out, 125.0);

    // -----------------------------------------------------------------------
    // Summary
    // -----------------------------------------------------------------------
    printf("\n=== Results: %d passed, %d failed ===\n", tb.pass_count, tb.fail_count);

    return tb.fail_count > 0 ? 1 : 0;
}
