#!/usr/bin/env python3
"""
Cycle-accurate model of rtl/mac_pe.v + rtl/systolic_array.v, plus two
schedulers for running the MNIST network on it:

  baseline : what tb/tb_mnist.cpp does today (one output element at a time,
             only PE[N-1][0] does useful work).
  batched  : stream K continuously through the array with a batch of N images
             so all N*N PEs compute useful MACs.

Semantics copied from the RTL (per clock, when enable=1):
    w_in(i,j) = top input if i == 0 else w_reg[i-1][j]
    a_in(i,j) = left input if j == 0 else a_reg[i][j-1]
    prod      = (w_in * a_in) >>> FRAC_BITS        (arithmetic shift = floor)
    acc       = prod if clear else acc + prod      (32-bit signed wrap)
    w_reg, a_reg <= w_in, a_in

Run:  python3 model/systolic_model.py
"""
import numpy as np

FRAC = 8


def wrap32(x):
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


class ArrayModel:
    def __init__(self, n):
        self.n = n
        self.cycles = 0
        self.reset()

    def reset(self):
        n = self.n
        self.w = np.zeros((n, n), dtype=np.int64)
        self.a = np.zeros((n, n), dtype=np.int64)
        self.acc = np.zeros((n, n), dtype=np.int64)

    def tick(self, top_w, left_a, clear=False, enable=True):
        self.cycles += 1
        if not enable:
            return
        w_in = np.vstack([np.asarray(top_w)[None, :], self.w[:-1, :]])
        a_in = np.hstack([np.asarray(left_a)[:, None], self.a[:, :-1]])
        prod = (w_in * a_in) >> FRAC          # numpy >> on int64 is arithmetic
        acc = prod if clear else self.acc + prod
        self.acc = wrap32(acc)
        self.w, self.a = w_in, a_in


def ref_matmul(A, B):
    """Reference: sum_k floor(A[i,k]*B[k,j] / 2^FRAC)  (matches RTL truncation)."""
    A = A.astype(np.int64)
    B = B.astype(np.int64)
    out = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    for k in range(A.shape[1]):
        out += (np.outer(A[:, k], B[k, :])) >> FRAC
    return out


# ---------------------------------------------------------------------------
# Baseline schedule (mirrors tb_mnist.cpp::matvec_multiply)
# ---------------------------------------------------------------------------
def baseline_matvec(arr, W, x):
    n = arr.n
    M, K = W.shape
    y = np.zeros(M, dtype=np.int64)
    ntiles = -(-K // n)
    for i in range(M):
        for kt in range(ntiles):
            for cyc in range(3 * n - 2):
                w = np.zeros(n, dtype=np.int64)
                a = np.zeros(n, dtype=np.int64)
                for j in range(n):
                    kk = cyc - j
                    k = kt * n + kk
                    if 0 <= kk < n and k < K:
                        w[j] = W[i, k]
                for r in range(n):
                    kk = cyc - r
                    k = kt * n + kk
                    if 0 <= kk < n and k < K:
                        a[r] = x[k]
                arr.tick(w, a, clear=(cyc == 0 and kt == 0))
        arr.tick(np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64), enable=False)
        y[i] = arr.acc[n - 1, 0]               # bottom-left PE, as in the TB
    return y


# ---------------------------------------------------------------------------
# Batched streaming schedule: C(M x n) = A(M x K) * B(K x n), B = batch of n
# activation vectors. One output tile (n rows of A) per pass; K streamed
# continuously, results read from ALL PEs (needs the row_sel read port).
# ---------------------------------------------------------------------------
def batched_matmul(arr, A, B):
    n = arr.n
    M, K = A.shape
    assert B.shape == (K, n)
    C = np.zeros((M, n), dtype=np.int64)
    for mt in range(-(-M // n)):
        rows = A[mt * n:(mt + 1) * n]
        if rows.shape[0] < n:                      # pad the last tile with zeros
            rows = np.vstack([rows, np.zeros((n - rows.shape[0], K), dtype=np.int64)])
        T = K + 2 * n - 2                           # stream + skew fill/drain
        for t in range(T):
            w = np.zeros(n, dtype=np.int64)         # B[k][j] enters column j at t = k + j
            a = np.zeros(n, dtype=np.int64)         # A[i][k] enters row i at t = k + i
            for j in range(n):
                k = t - j
                if 0 <= k < K:
                    w[j] = B[k, j]
            for i in range(n):
                k = t - i
                if 0 <= k < K:
                    a[i] = rows[i, k]
            arr.tick(w, a, clear=(t == 0))
        for _ in range(n):                          # read-out: one row per cycle
            arr.tick(np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64), enable=False)
        C[mt * n:(mt + 1) * n] = arr.acc[: min(n, M - mt * n)]
    return C


def sat_relu(v, relu):
    v = np.clip(v, -32768, 32767)
    return np.maximum(v, 0) if relu else v


def cycles_baseline(n, layers):
    return sum(M * (-(-K // n) * (3 * n - 2) + 1) for M, K in layers)


def cycles_batched(n, layers):          # cycles for a batch of n images
    return sum(-(-M // n) * (K + 2 * n - 2 + n) for M, K in layers)


def main():
    rng = np.random.default_rng(1)
    layers = [(128, 784), (64, 128), (10, 64)]

    print("== Functional checks against the fixed-point reference ==")
    for n in (4, 8):
        # scale so values look like Q8.8 weights/activations
        W = rng.integers(-300, 300, size=(20, 36))
        x = rng.integers(0, 256, size=36)
        arr = ArrayModel(n)
        y = baseline_matvec(arr, W, x)
        ok1 = np.array_equal(y, ref_matmul(W, x[:, None])[:, 0])

        A = rng.integers(-300, 300, size=(10, 36))
        B = rng.integers(0, 256, size=(36, n))
        arr = ArrayModel(n)
        C = batched_matmul(arr, A, B)
        ok2 = np.array_equal(C, ref_matmul(A, B))
        print(f"  N={n}: baseline matvec {'PASS' if ok1 else 'FAIL'}, "
              f"batched matmul (all PEs) {'PASS' if ok2 else 'FAIL'}")
        assert ok1 and ok2

    print("\n== Cycle counts for 784->128->64->10 (model, formula-checked) ==")
    # confirm the formulas equal what the model actually ticks
    n = 4
    arr = ArrayModel(n)
    baseline_matvec(arr, rng.integers(-5, 5, (8, 16)), rng.integers(0, 9, 16))
    assert arr.cycles == cycles_baseline(n, [(8, 16)])
    arr = ArrayModel(n)
    batched_matmul(arr, rng.integers(-5, 5, (8, 16)), rng.integers(0, 9, (16, n)))
    assert arr.cycles == cycles_batched(n, [(8, 16)])

    useful = sum(M * K for M, K in layers)          # MACs per image
    base4 = cycles_baseline(4, layers)
    print(f"  MACs per image: {useful:,}")
    print(f"  {'config':<22}{'cycles/image':>14}{'MACs/cycle':>12}{'PE util':>9}{'speedup':>9}")
    for n in (4, 8, 16):
        c = cycles_baseline(n, layers)
        print(f"  baseline N={n:<2}{'':<9}{c:>14,}{useful / c:>12.2f}{useful / c / n**2:>9.1%}{base4 / c:>8.2f}x")
    for n in (4, 8, 16):
        c = cycles_batched(n, layers) / n
        print(f"  batched  N={n:<2}{'':<9}{c:>14,.0f}{useful / c:>12.2f}{useful / c / n**2:>9.1%}{base4 / c:>8.1f}x")


if __name__ == "__main__":
    main()
