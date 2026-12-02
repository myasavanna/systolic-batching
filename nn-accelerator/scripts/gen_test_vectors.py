#!/usr/bin/env python3
"""
Generate test matrices for systolic array verification.
Outputs test vectors and expected results for comparison with RTL output.

Usage:
    python3 scripts/gen_test_vectors.py
"""

import numpy as np
import os

FRAC_BITS = 8
SCALE = 1 << FRAC_BITS


def float_to_q88(val):
    scaled = int(round(val * SCALE))
    return max(-32768, min(32767, scaled))


def q88_to_float(val):
    if val >= 32768:
        val -= 65536
    return val / SCALE


def q88_matmul(A, B):
    """Simulate Q8.8 matrix multiply matching RTL behavior."""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=np.int32)

    for i in range(M):
        for j in range(N):
            acc = 0
            for k in range(K):
                a_q = float_to_q88(A[i, k])
                b_q = float_to_q88(B[k, j])
                # Sign-extend for multiplication
                if a_q >= 32768: a_q -= 65536
                if b_q >= 32768: b_q -= 65536
                product = (a_q * b_q) >> FRAC_BITS
                acc += product
            C[i, j] = acc
    return C


def generate_test(name, A, B, output_dir):
    """Generate test vector files."""
    M, K = A.shape
    K2, N = B.shape
    assert K == K2

    C_ref = q88_matmul(A, B)

    filepath = os.path.join(output_dir, f"{name}.txt")
    with open(filepath, 'w') as f:
        f.write(f"# Test: {name}\n")
        f.write(f"# A: {M}x{K}, B: {K}x{N}\n\n")

        f.write("# Matrix A (row-major, Q8.8 hex)\n")
        for i in range(M):
            for j in range(K):
                val = float_to_q88(A[i, j])
                if val < 0: val += 65536
                f.write(f"{val:04X} ")
            f.write("\n")

        f.write("\n# Matrix B (row-major, Q8.8 hex)\n")
        for i in range(K):
            for j in range(N):
                val = float_to_q88(B[i, j])
                if val < 0: val += 65536
                f.write(f"{val:04X} ")
            f.write("\n")

        f.write("\n# Expected C = A*B (32-bit accumulator, decimal)\n")
        for i in range(M):
            for j in range(N):
                f.write(f"{C_ref[i,j]:8d} ")
            f.write(f"  // [{', '.join(f'{q88_to_float(int(v) % 65536):.3f}' for v in C_ref[i])}]\n")

    print(f"  Generated {name}: A[{M}x{K}] * B[{K}x{N}] -> C[{M}x{N}]")


def main():
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    os.makedirs(output_dir, exist_ok=True)

    print("=== Generating Test Vectors ===\n")

    # Test 1: Identity
    A = np.array([[1, 2, 3, 4],
                   [5, 6, 7, 8],
                   [9, 10, 11, 12],
                   [13, 14, 15, 16]], dtype=float)
    I = np.eye(4)
    generate_test("identity_4x4", A, I, output_dir)

    # Test 2: Dense
    A = np.array([[1, 2, 3, 4],
                   [5, 6, 7, 8],
                   [1.5, 2.5, 3.5, 4.5],
                   [0.5, 1.0, 1.5, 2.0]], dtype=float)
    B = np.array([[2, 0, 1, 0],
                   [0, 2, 0, 1],
                   [1, 0, 2, 0],
                   [0, 1, 0, 2]], dtype=float)
    generate_test("dense_4x4", A, B, output_dir)

    # Test 3: Random 8x8
    np.random.seed(42)
    A = np.random.randn(8, 8).astype(float) * 2
    B = np.random.randn(8, 8).astype(float) * 2
    generate_test("random_8x8", A, B, output_dir)

    # Test 4: Non-square
    A = np.random.randn(6, 8).astype(float) * 1.5
    B = np.random.randn(8, 5).astype(float) * 1.5
    generate_test("nonsquare_6x8_x_8x5", A, B, output_dir)

    print("\nDone!")


if __name__ == '__main__':
    main()
