// =============================================================================
// Testbench: tb_relu
// Description: Verilator C++ testbench for the ReLU activation module.
//              Tests positive passthrough, negative clamping, zero, and edges.
// =============================================================================

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <memory>
#include "Vrelu.h"
#include "verilated.h"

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

int main(int argc, char** argv) {
    auto ctx = std::make_unique<VerilatedContext>();
    auto dut = std::make_unique<Vrelu>(ctx.get());

    int pass_count = 0;
    int fail_count = 0;

    auto check = [&](const char* name, int16_t input, int16_t expected_output) {
        dut->data_in = input;
        dut->eval();
        int16_t actual = (int16_t)dut->data_out;
        bool ok = actual == expected_output;
        if (ok) {
            printf("  [PASS] %s: in=%.4f out=%.4f\n",
                   name, q88_to_float(input), q88_to_float(actual));
            pass_count++;
        } else {
            printf("  [FAIL] %s: in=%.4f out=%.4f (expected %.4f)\n",
                   name, q88_to_float(input), q88_to_float(actual),
                   q88_to_float(expected_output));
            fail_count++;
        }
    };

    printf("=== ReLU Testbench ===\n\n");

    // Positive values pass through
    check("positive 5.0",      float_to_q88(5.0),    float_to_q88(5.0));
    check("positive 0.125",    float_to_q88(0.125),  float_to_q88(0.125));
    check("positive 127.5",    float_to_q88(127.5),  float_to_q88(127.5));
    check("positive 0.00390625", float_to_q88(0.00390625), float_to_q88(0.00390625));

    // Negative values clamp to zero
    check("negative -1.0",     float_to_q88(-1.0),   0);
    check("negative -0.5",     float_to_q88(-0.5),   0);
    check("negative -128.0",   float_to_q88(-128.0), 0);
    check("negative -0.00390625", float_to_q88(-0.00390625), 0);

    // Zero
    check("zero",              0, 0);

    // Boundary: smallest positive Q8.8 value (1 LSB = 0.00390625)
    check("smallest positive", 1, 1);

    // Boundary: largest negative Q8.8 value (-1 LSB)
    check("smallest negative", (int16_t)0xFFFF, 0);

    // Max positive value
    check("max positive",      0x7FFF, 0x7FFF);

    // Min negative value
    check("min negative",      (int16_t)0x8000, 0);

    printf("\n=== Results: %d passed, %d failed ===\n", pass_count, fail_count);

    return fail_count > 0 ? 1 : 0;
}
