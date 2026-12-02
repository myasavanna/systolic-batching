// =============================================================================
// Testbench: tb_mnist
// Description: MNIST digit classification inference on the systolic array
//              accelerator. Loads quantized Q8.8 weights and test images,
//              runs 3-layer FC network (784->128->64->10), reports accuracy.
//
//              This is the culmination of the project — proving that the
//              hardware design can correctly classify handwritten digits.
// =============================================================================

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>
#include "Vaccelerator_top.h"
#include "verilated.h"

static const int ARRAY_SIZE = 4;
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

uint64_t pack_bus(int16_t vals[ARRAY_SIZE]) {
    uint64_t result = 0;
    for (int i = 0; i < ARRAY_SIZE; i++)
        result |= ((uint64_t)(uint16_t)vals[i]) << (i * DATA_WIDTH);
    return result;
}

// Load hex weight file: one Q8.8 value per line (skip comment lines)
bool load_hex_weights(const std::string& filepath,
                      std::vector<int16_t>& weights,
                      int expected_rows, int expected_cols) {
    std::ifstream f(filepath);
    if (!f.is_open()) {
        printf("Error: Cannot open %s\n", filepath.c_str());
        return false;
    }

    weights.clear();
    std::string line;
    while (std::getline(f, line)) {
        // Skip comments and empty lines
        if (line.empty() || line[0] == '/') continue;

        unsigned int val;
        std::istringstream iss(line);
        iss >> std::hex >> val;
        // Convert to signed 16-bit
        int16_t signed_val = (val >= 32768) ? (int16_t)(val - 65536) : (int16_t)val;
        weights.push_back(signed_val);
    }

    int expected = expected_rows * expected_cols;
    if ((int)weights.size() != expected) {
        printf("Error: %s has %zu values, expected %d (%dx%d)\n",
               filepath.c_str(), weights.size(), expected, expected_rows, expected_cols);
        return false;
    }

    printf("  Loaded %s: %dx%d = %d weights\n",
           filepath.c_str(), expected_rows, expected_cols, expected);
    return true;
}

// Load hex test images
bool load_hex_images(const std::string& filepath,
                     std::vector<std::vector<int16_t>>& images,
                     int num_images, int pixels_per_image) {
    std::ifstream f(filepath);
    if (!f.is_open()) {
        printf("Error: Cannot open %s\n", filepath.c_str());
        return false;
    }

    images.clear();
    images.resize(num_images);

    std::string line;
    int img_idx = 0, pixel_idx = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '/') continue;

        unsigned int val;
        std::istringstream iss(line);
        iss >> std::hex >> val;
        int16_t signed_val = (val >= 32768) ? (int16_t)(val - 65536) : (int16_t)val;

        images[img_idx].push_back(signed_val);
        pixel_idx++;
        if (pixel_idx >= pixels_per_image) {
            img_idx++;
            pixel_idx = 0;
            if (img_idx >= num_images) break;
        }
    }

    printf("  Loaded %d test images (%d pixels each)\n", num_images, pixels_per_image);
    return true;
}

// Load test labels
bool load_labels(const std::string& filepath,
                 std::vector<int>& labels, int num_labels) {
    std::ifstream f(filepath);
    if (!f.is_open()) {
        printf("Error: Cannot open %s\n", filepath.c_str());
        return false;
    }

    labels.clear();
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '/') continue;
        labels.push_back(std::stoi(line));
        if ((int)labels.size() >= num_labels) break;
    }

    printf("  Loaded %d test labels\n", (int)labels.size());
    return true;
}

class MnistAccelerator {
public:
    std::unique_ptr<VerilatedContext> ctx;
    std::unique_ptr<Vaccelerator_top> dut;
    uint64_t sim_time;
    uint64_t total_cycles;

    MnistAccelerator() : sim_time(0), total_cycles(0) {
        ctx = std::make_unique<VerilatedContext>();
        dut = std::make_unique<Vaccelerator_top>(ctx.get());
    }

    void tick() {
        dut->clk = 0;
        dut->eval();
        dut->clk = 1;
        dut->eval();
        sim_time++;
        total_cycles++;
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

    int32_t get_acc(int col) {
        return (int32_t)dut->sa_acc_out[col];
    }

    int16_t saturate(int32_t acc) {
        if (acc > 32767) return 32767;
        if (acc < -32768) return -32768;
        return (int16_t)acc;
    }

    int16_t relu(int16_t val) {
        return (val < 0) ? 0 : val;
    }

    // Perform matrix-vector multiply: y[M] = W[M x K] * x[K]
    // W is stored row-major: W[i*K + j] = W[i][j]
    // Feeds one row of output at a time through the systolic array
    void matvec_multiply(
        const std::vector<int16_t>& W, int M, int K,
        const std::vector<int16_t>& x,
        std::vector<int16_t>& y,
        bool apply_relu_flag
    ) {
        y.resize(M);
        const int N = ARRAY_SIZE;

        int n_tiles = (K + N - 1) / N;  // Number of K-dimension tiles

        for (int i = 0; i < M; i++) {
            // For output element y[i], compute dot product of W[i][:] and x[:]
            // Process in tiles of ARRAY_SIZE along K dimension
            // We use column 0 of the bottom row PE for the result

            for (int kt = 0; kt < n_tiles; kt++) {
                bool first_k = (kt == 0);
                int total_cycles = 3 * N - 2;

                dut->sa_enable = 1;

                for (int cyc = 0; cyc < total_cycles; cyc++) {
                    dut->sa_clear = (cyc == 0 && first_k) ? 1 : 0;

                    // Weight column 0 gets W[i][kt*N + (cyc-0)]
                    // Other columns get zero (we only need column 0 result)
                    // Actually, for a proper dot product with just one output,
                    // we should use the systolic array more efficiently.
                    //
                    // Better: use ALL columns. Feed the same activation to all rows,
                    // and distribute weight sub-vectors across columns.
                    //
                    // For matrix-vector multiply y = W * x:
                    //   Process ARRAY_SIZE output elements simultaneously
                    //   by putting weights for rows [i*N+0..i*N+N-1] across rows,
                    //   and the same input x values to all rows.

                    int16_t w[ARRAY_SIZE] = {0, 0, 0, 0};
                    int16_t a[ARRAY_SIZE] = {0, 0, 0, 0};

                    for (int j = 0; j < N; j++) {
                        int kk = cyc - j;
                        int k_idx = kt * N + kk;
                        if (kk >= 0 && kk < N && k_idx < K) {
                            // Weight at column j: W[i][k_idx]
                            w[j] = W[i * K + k_idx];
                        }
                    }

                    for (int r = 0; r < N; r++) {
                        int kk = cyc - r;
                        int k_idx = kt * N + kk;
                        if (kk >= 0 && kk < N && k_idx < K) {
                            a[r] = x[k_idx];
                        }
                    }

                    dut->sa_weight_in = pack_bus(w);
                    dut->sa_act_in = pack_bus(a);
                    tick();
                }
            }

            // Read result from bottom row, column 0
            // (since we only fed weights to row i via column distribution)
            // Actually, let's read from the bottom-row accumulators
            dut->sa_enable = 0;
            dut->sa_weight_in = 0;
            dut->sa_act_in = 0;
            tick();

            int32_t acc = get_acc(0);  // Bottom-left PE
            int16_t sat = saturate(acc);
            y[i] = apply_relu_flag ? relu(sat) : sat;
        }
    }

    // Run full MNIST inference: 784 -> 128 -> 64 -> 10
    int infer(
        const std::vector<int16_t>& image,       // 784 pixels
        const std::vector<int16_t>& w1,           // 128 x 784
        const std::vector<int16_t>& w2,           // 64 x 128
        const std::vector<int16_t>& w3            // 10 x 64
    ) {
        std::vector<int16_t> h1, h2, logits;

        // Layer 1: h1 = ReLU(W1 * image)
        matvec_multiply(w1, 128, 784, image, h1, true);

        // Layer 2: h2 = ReLU(W2 * h1)
        matvec_multiply(w2, 64, 128, h1, h2, true);

        // Layer 3: logits = W3 * h2 (no ReLU — raw scores)
        matvec_multiply(w3, 10, 64, h2, logits, false);

        // Argmax
        int best_class = 0;
        int16_t best_score = logits[0];
        for (int c = 1; c < 10; c++) {
            if (logits[c] > best_score) {
                best_score = logits[c];
                best_class = c;
            }
        }

        return best_class;
    }
};

int main(int argc, char** argv) {
    MnistAccelerator accel;

    printf("=== MNIST Inference on Systolic Array Accelerator ===\n\n");

    // Determine data paths
    std::string data_dir = "../data";

    // Load weights
    printf("Loading quantized weights...\n");
    std::vector<int16_t> w1, w2, w3;
    if (!load_hex_weights(data_dir + "/mnist_weights/fc1_weights.hex", w1, 128, 784)) return 1;
    if (!load_hex_weights(data_dir + "/mnist_weights/fc2_weights.hex", w2, 64, 128)) return 1;
    if (!load_hex_weights(data_dir + "/mnist_weights/fc3_weights.hex", w3, 10, 64)) return 1;

    // Load test images and labels
    printf("\nLoading test data...\n");
    std::vector<std::vector<int16_t>> images;
    std::vector<int> labels;
    int num_test = 100;
    if (!load_hex_images(data_dir + "/mnist_test/test_images.hex", images, num_test, 784)) return 1;
    if (!load_labels(data_dir + "/mnist_test/test_labels.hex", labels, num_test)) return 1;

    // Run inference
    printf("\nRunning inference on %d test images...\n\n", num_test);
    accel.reset();

    int correct = 0;
    for (int i = 0; i < num_test; i++) {
        uint64_t start_cycles = accel.total_cycles;
        int prediction = accel.infer(images[i], w1, w2, w3);
        uint64_t inference_cycles = accel.total_cycles - start_cycles;

        bool is_correct = (prediction == labels[i]);
        if (is_correct) correct++;

        if (i < 10 || !is_correct) {
            printf("  Image %3d: label=%d, predicted=%d %s (cycles: %lu)\n",
                   i, labels[i], prediction,
                   is_correct ? "[OK]" : "[WRONG]",
                   (unsigned long)inference_cycles);
        }
    }

    double accuracy = 100.0 * correct / num_test;
    double avg_cycles = (double)accel.total_cycles / num_test;

    printf("\n=== MNIST Inference Results ===\n");
    printf("  Test images:        %d\n", num_test);
    printf("  Correct:            %d\n", correct);
    printf("  Accuracy:           %.2f%%\n", accuracy);
    printf("  Total cycles:       %lu\n", (unsigned long)accel.total_cycles);
    printf("  Avg cycles/image:   %.0f\n", avg_cycles);
    printf("  Array size:         %dx%d\n", ARRAY_SIZE, ARRAY_SIZE);
    printf("  Arithmetic:         Q%d.%d fixed-point\n",
           DATA_WIDTH - FRAC_BITS, FRAC_BITS);

    return (accuracy >= 85.0) ? 0 : 1;
}
