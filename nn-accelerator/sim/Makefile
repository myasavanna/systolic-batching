# =============================================================================
# Makefile for Neural Network Accelerator Simulation
# Uses Verilator to compile Verilog -> C++ and link with testbenches
# =============================================================================

# Directories
RTL_DIR   := ../rtl
TB_DIR    := ../tb
OBJ_DIR   := obj_dir

# Verilator flags
VFLAGS    := --cc --exe --trace --build -Wall
VFLAGS    += -I$(RTL_DIR)
VFLAGS_ACCEL := $(VFLAGS) -Wno-UNUSEDSIGNAL -Wno-PINCONNECTEMPTY -Wno-UNUSEDPARAM -Wno-CASEINCOMPLETE

# Default target
.PHONY: all clean help model

all: test_mac_pe

# =============================================================================
# Module tests
# =============================================================================

# MAC Processing Element
test_mac_pe: $(RTL_DIR)/mac_pe.v $(TB_DIR)/tb_mac_pe.cpp
	@echo "=== Building MAC PE testbench ==="
	verilator $(VFLAGS) \
		--top-module mac_pe \
		-o tb_mac_pe \
		$(RTL_DIR)/mac_pe.v \
		$(TB_DIR)/tb_mac_pe.cpp
	@echo "=== Running MAC PE tests ==="
	@$(OBJ_DIR)/tb_mac_pe

# ReLU
test_relu: $(RTL_DIR)/relu.v $(TB_DIR)/tb_relu.cpp
	@echo "=== Building ReLU testbench ==="
	verilator $(VFLAGS) \
		--top-module relu \
		-o tb_relu \
		$(RTL_DIR)/relu.v \
		$(TB_DIR)/tb_relu.cpp
	@echo "=== Running ReLU tests ==="
	@$(OBJ_DIR)/tb_relu

# Systolic Array
test_systolic: $(RTL_DIR)/systolic_array.v $(RTL_DIR)/mac_pe.v $(TB_DIR)/tb_systolic.cpp
	@echo "=== Building Systolic Array testbench ==="
	verilator $(VFLAGS) \
		--top-module systolic_array \
		-o tb_systolic \
		$(RTL_DIR)/systolic_array.v \
		$(RTL_DIR)/mac_pe.v \
		$(TB_DIR)/tb_systolic.cpp
	@echo "=== Running Systolic Array tests ==="
	@$(OBJ_DIR)/tb_systolic

# All RTL sources for the full accelerator
ACCEL_RTL := $(RTL_DIR)/accelerator_top.v \
             $(RTL_DIR)/systolic_array.v \
             $(RTL_DIR)/mac_pe.v \
             $(RTL_DIR)/output_buffer.v \
             $(RTL_DIR)/control_unit.v \
             $(RTL_DIR)/relu.v

# Full Accelerator
test_accelerator: $(ACCEL_RTL) $(TB_DIR)/tb_accelerator.cpp
	@echo "=== Building Accelerator testbench ==="
	verilator $(VFLAGS_ACCEL) \
		--top-module accelerator_top \
		-o tb_accelerator \
		$(ACCEL_RTL) \
		$(TB_DIR)/tb_accelerator.cpp
	@echo "=== Running Accelerator tests ==="
	@$(OBJ_DIR)/tb_accelerator

# MNIST Inference
test_mnist: $(ACCEL_RTL) $(TB_DIR)/tb_mnist.cpp
	@echo "=== Building MNIST testbench ==="
	verilator $(VFLAGS_ACCEL) \
		--top-module accelerator_top \
		-o tb_mnist \
		$(ACCEL_RTL) \
		$(TB_DIR)/tb_mnist.cpp
	@echo "=== Running MNIST inference ==="
	@$(OBJ_DIR)/tb_mnist

# MNIST Inference, batched (uses all PEs; needs patched rtl/ with row_sel port)
test_mnist_batched: $(ACCEL_RTL) $(TB_DIR)/tb_mnist_batched.cpp
	@echo "=== Building batched MNIST testbench ==="
	verilator $(VFLAGS_ACCEL) \
		--top-module accelerator_top \
		-o tb_mnist_batched \
		$(ACCEL_RTL) \
		$(TB_DIR)/tb_mnist_batched.cpp
	@echo "=== Running batched MNIST inference ==="
	@$(OBJ_DIR)/tb_mnist_batched

# Python cycle-accurate model (no Verilator needed)
model:
	python3 ../model/systolic_model.py

# =============================================================================
# Utilities
# =============================================================================

# View waveforms (requires GTKWave)
waves_mac_pe:
	gtkwave mac_pe.vcd &

waves_systolic:
	gtkwave systolic_array.vcd &

# Clean build artifacts
clean:
	rm -rf $(OBJ_DIR) *.vcd *.fst

help:
	@echo "Available targets:"
	@echo "  test_mac_pe       - Build and run MAC PE testbench"
	@echo "  test_relu         - Build and run ReLU testbench"
	@echo "  test_systolic     - Build and run systolic array testbench"
	@echo "  test_accelerator  - Build and run full accelerator testbench"
	@echo "  test_mnist        - Build and run MNIST inference testbench"
	@echo "  waves_mac_pe      - Open MAC PE waveforms in GTKWave"
	@echo "  clean             - Remove build artifacts"
