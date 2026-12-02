// =============================================================================
// Testbench: tb_mnist_batched   (UNTESTED -- written without Verilator access;
//            schedule is a direct port of model/systolic_model.py::batched_matmul,
//            which is verified against a fixed-point reference)
//
// Runs MNIST inference on the systolic array with a BATCH of ARRAY_SIZE images
// per pass, so every PE computes a useful MAC (C = W * X, X = 4 images as columns).
// K is streamed continuously: K + 2N - 2 cycles per output tile instead of
// ceil(K/N) * (3N - 2) per *single output element* in tb_mnist.cpp.
//
// Needs the patched rtl/systolic_array.v + rtl/accelerator_top.v (row_sel port).
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <memory>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>
#include "Vaccelerator_top.h"
#include "verilated.h"

static const int N = 4;                 // ARRAY_SIZE (matches RTL default)
static const int DATA_WIDTH = 16;

static uint64_t pack_bus(const int16_t v[N]) {
    uint64_t r = 0;
    for (int i = 0; i < N; i++) r |= ((uint64_t)(uint16_t)v[i]) << (i * DATA_WIDTH);
    return r;
}

static bool load_hex(const std::string& path, std::vector<int16_t>& out, size_t expect) {
    std::ifstream f(path);
    if (!f.is_open()) { printf("Error: cannot open %s\n", path.c_str()); return false; }
    std::string line;
    out.clear();
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '/') continue;
        unsigned int v; std::istringstream(line) >> std::hex >> v;
        out.push_back((int16_t)(uint16_t)v);
    }
    if (out.size() < expect) { printf("Error: %s has %zu values, need %zu\n", path.c_str(), out.size(), expect); return false; }
    return true;
}

static bool load_labels(const std::string& path, std::vector<int>& out) {
    std::ifstream f(path);
    if (!f.is_open()) { printf("Error: cannot open %s\n", path.c_str()); return false; }
    std::string line;
    while (std::getline(f, line)) { if (line.empty() || line[0] == '/') continue; out.push_back(std::stoi(line)); }
    return true;
}

struct Accel {
    std::unique_ptr<VerilatedContext> ctx;
    std::unique_ptr<Vaccelerator_top> dut;
    uint64_t cycles = 0;

    Accel() {
        ctx = std::make_unique<VerilatedContext>();
        dut = std::make_unique<Vaccelerator_top>(ctx.get());
    }
    void tick() { dut->clk = 0; dut->eval(); dut->clk = 1; dut->eval(); cycles++; }

    void reset() {
        dut->rst_n = 0; dut->start = 0; dut->sa_enable = 0; dut->sa_clear = 0;
        dut->sa_weight_in = 0; dut->sa_act_in = 0; dut->sa_row_sel = 0;
        dut->output_wr_en = 0; dut->output_wr_addr = 0; dut->output_wr_data = 0;
        dut->output_rd_addr = 0; dut->apply_relu = 0;
        dut->matrix_rows = 0; dut->matrix_cols = 0; dut->matrix_inner = 0;
        tick(); tick(); dut->rst_n = 1; tick();
    }

    // C[M x N] = A[M x K] * B[K x N]; B column j = activation vector of image j.
    // Output is saturated to Q8.8 and optionally ReLU'd (done in C++, like the
    // original TB -- moving this into RTL is a later step).
    void matmul_batch(const std::vector<int16_t>& A, int M, int K,
                      const std::vector<int16_t>& B,      // K x N, row-major
                      std::vector<int16_t>& C, bool relu) {
        C.assign((size_t)M * N, 0);
        const int T = K + 2 * N - 2;
        for (int mt = 0; mt < (M + N - 1) / N; mt++) {
            dut->sa_enable = 1;
            for (int t = 0; t < T; t++) {
                dut->sa_clear = (t == 0);
                int16_t w[N] = {0}, a[N] = {0};
                for (int j = 0; j < N; j++) { int k = t - j; if (k >= 0 && k < K) w[j] = B[(size_t)k * N + j]; }
                for (int i = 0; i < N; i++) {
                    int k = t - i, row = mt * N + i;
                    if (k >= 0 && k < K && row < M) a[i] = A[(size_t)row * K + k];
                }
                dut->sa_weight_in = pack_bus(w);
                dut->sa_act_in = pack_bus(a);
                tick();
            }
            dut->sa_enable = 0; dut->sa_clear = 0;
            dut->sa_weight_in = 0; dut->sa_act_in = 0;
            for (int r = 0; r < N; r++) {                 // read one PE row per cycle
                dut->sa_row_sel = r;
                tick();
                int row = mt * N + r;
                if (row >= M) continue;
                for (int c = 0; c < N; c++) {
                    int32_t acc = (int32_t)dut->sa_acc_row_out[c];
                    int32_t s = std::max(-32768, std::min(32767, acc));
                    if (relu && s < 0) s = 0;
                    C[(size_t)row * N + c] = (int16_t)s;
                }
            }
        }
    }
};

int main() {
    const std::string d = "../data";
    std::vector<int16_t> w1, w2, w3, imgs;
    std::vector<int> labels;
    if (!load_hex(d + "/mnist_weights/fc1_weights.hex", w1, 128 * 784)) return 1;
    if (!load_hex(d + "/mnist_weights/fc2_weights.hex", w2, 64 * 128)) return 1;
    if (!load_hex(d + "/mnist_weights/fc3_weights.hex", w3, 10 * 64)) return 1;
    if (!load_hex(d + "/mnist_test/test_images.hex", imgs, 100 * 784)) return 1;
    if (!load_labels(d + "/mnist_test/test_labels.hex", labels)) return 1;

    const int num_test = 100;                       // multiple of N
    Accel acc;
    acc.reset();
    uint64_t start = acc.cycles;
    int correct = 0;

    for (int b = 0; b < num_test; b += N) {
        // X[k][j] = pixel k of image (b + j)
        std::vector<int16_t> X(784 * N);
        for (int j = 0; j < N; j++)
            for (int k = 0; k < 784; k++) X[(size_t)k * N + j] = imgs[(size_t)(b + j) * 784 + k];

        std::vector<int16_t> h1, h2, logits;
        acc.matmul_batch(w1, 128, 784, X,  h1, true);
        acc.matmul_batch(w2, 64, 128,  h1, h2, true);
        acc.matmul_batch(w3, 10, 64,   h2, logits, false);

        for (int j = 0; j < N; j++) {
            int best = 0;
            for (int c = 1; c < 10; c++)
                if (logits[(size_t)c * N + j] > logits[(size_t)best * N + j]) best = c;
            if (best == labels[b + j]) correct++;
        }
    }

    uint64_t total = acc.cycles - start;
    printf("=== Batched MNIST inference (batch=%d, %dx%d array) ===\n", N, N, N);
    printf("  Accuracy:         %.2f%% (%d/%d)\n", 100.0 * correct / num_test, correct, num_test);
    printf("  Total cycles:     %lu\n", (unsigned long)total);
    printf("  Cycles per image: %.0f   (baseline tb_mnist: ~273,162)\n", (double)total / num_test);
    printf("  Model prediction: 6,960 cycles/image\n");
    return (100.0 * correct / num_test >= 85.0) ? 0 : 1;
}
