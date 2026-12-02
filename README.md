# nn-accelerator: batched streaming schedule (CA Fall 2026 final project)
Base design: github.com/tacari/nn-accelerator @ c48a83e. Tool: Verilator 5.054.

## Results (100 MNIST test images, 4x4 array, Q8.8)
| | Baseline | Batched |
|---|---|---|
| Cycles/image | 273,162 | 6,960 (39.3x fewer) |
| Total cycles | 27,316,203 | 695,950 |
| Accuracy | 99/100 | 99/100 |
Existing tests: MAC PE 12/12, ReLU 13/13, systolic 5/5, accelerator 7/7 (all pass).

## Layout
rtl/ patched RTL (row_sel, acc_row_out) | tb/ testbenches incl. tb_mnist_batched.cpp
sim/Makefile | model/systolic_model.py (cycle-accurate model) | logs/ raw test output
changes.patch  all changes vs upstream | report/ IEEE report | slides/ presentation
Reproduce: bash run_all.sh orig; bash run_all.sh patched.
Note: tb/tb_systolic.cpp has a one-line fix for Verilator 5.054 (acc_out.data()).
