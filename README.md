# Raising PE Utilization in an Open-Source Systolic-Array Accelerator

Computer Architecture final project (Fall 2026), New Mexico State University. Author: Mya Otero.

## 1. Project overview

[`tacari/nn-accelerator`](https://github.com/tacari/nn-accelerator) is an open-source 4x4 systolic-array neural-network accelerator written in Verilog. It runs a 784-128-64-10 MNIST classifier in Q8.8 fixed point and is simulated with Verilator.

Its testbenches check correctness but not utilization. Analysis showed the baseline uses only 1 of 16 processing elements (0.40 MACs per cycle, 2.5% utilization), and that an 8x8 array is slower than 4x4 under the provided schedule.

This project adds:

- a **batched streaming schedule** (four images at once; the inner dimension is streamed without restarting),
- a one-line **row-select read-out multiplexer** (`row_sel`, `acc_row_out`) in the RTL,
- a new Verilator testbench, `tb_mnist_batched.cpp`,
- a **cycle-accurate Python model** used to predict and validate the cycle counts.

### Results (100 MNIST test images, 4x4 array, Q8.8, Verilator 5.054)

| | Baseline | Batched |
|---|---|---|
| Cycles per image | 273,162 | **6,960** (39.3x fewer) |
| Total cycles | 27,316,203 | 695,950 |
| Accuracy | 99/100 | 99/100 |

The existing test suites (MAC PE, ReLU, systolic array, full accelerator) all pass on the patched RTL. The measured RTL cycle counts match the Python model exactly.

## 2. Repository contents

```
nn-accelerator/        Upstream project (commit c48a83e) with my changes
  rtl/                 Verilog sources (systolic_array.v and accelerator_top.v patched)
  tb/                  C++ Verilator testbenches (tb_mnist_batched.cpp is new)
  sim/Makefile         Build and run targets
  scripts/             Training, weight-quantization and validation scripts
  docs/                Upstream architecture.md and performance.md
  data/                Q8.8 weight hex files and 100 test images
  model/               Cycle-accurate Python model (systolic_model.py)
report/                Final report (IEEE conference format, LaTeX)
slides/                Presentation and speaker script
logs/                  Raw test output from the runs reported above
changes.patch          Every change relative to upstream
run_all.sh             Helper script used to run the tests on a fresh clone
PROJECT_MANUAL.md      Step-by-step setup and run manual
```

## 3. Requirements

- Linux (Ubuntu 22.04 or 24.04). On Windows, use WSL2 with Ubuntu.
- **Verilator 5.x.** Ubuntu 22.04's apt package is 4.x and is too old. Build from source (below).
- Build tools: `git make g++ autoconf flex bison help2man perl ccache libfl2 libfl-dev zlib1g-dev`
- Python 3.
- Python packages, only to regenerate the weights and data: `torch torchvision numpy`.
- Optional: GTKWave for viewing waveforms.

## 4. Installation

```bash
sudo apt update
sudo apt install -y git make g++ python3 python3-venv python3-pip \
    autoconf flex bison help2man perl libfl2 libfl-dev zlib1g-dev ccache gtkwave

# Verilator 5.x from source
cd ~ && git clone https://github.com/verilator/verilator.git
cd verilator && git checkout stable
autoconf && ./configure && make -j2
sudo make install
verilator --version        # must report 5.x
```

Then clone this repository:

```bash
git clone https://github.com/myasavanna/systolic-batching.git
cd systolic-batching
```

## 5. Running the code

The weights and test images are already in `nn-accelerator/data/`, so no training is needed.

```bash
cd nn-accelerator/sim

# Unit and system tests (each prints PASS/FAIL)
make test_mac_pe
make test_relu
make test_systolic
make test_accelerator

# MNIST on the original schedule: expect 273,162 cycles/image, 99/100 correct
make test_mnist

# MNIST on the batched schedule: expect 695,950 total cycles,
# 6,960 cycles/image, 99/100 correct
make test_mnist_batched

# Python cycle model: expect 273,162 baseline and 6,960 batched at N=4
make model
```

Optional, to regenerate the data from scratch:

```bash
cd nn-accelerator
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy
python3 scripts/train_mnist.py
python3 scripts/quantize_weights.py
```

Retraining gives slightly different weights, so the accuracy may differ a little. The cycle counts will not change.

## 6. Notes

- `tb/tb_systolic.cpp` has a one-line fix (`acc_out.data()`) so it builds under Verilator 5.054.
- The cycle-accuracy claims cover array cycles only; memory bandwidth is not modeled.
- Accuracy is measured on 100 test images (quantized accuracy on 1,000 images was 97.9%).

## Credits

Base design: [tacari/nn-accelerator](https://github.com/tacari/nn-accelerator). The batched schedule, `row_sel` read-out, new testbench, Python model, report and slides are my work for this course.
