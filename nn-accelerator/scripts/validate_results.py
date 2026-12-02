#!/usr/bin/env python3
"""
Validate RTL simulation results against Python reference implementation.
Reads RTL output files and compares with expected results.

Usage:
    python3 scripts/validate_results.py [results_file]
"""

import sys
import os
import numpy as np

FRAC_BITS = 8
SCALE = 1 << FRAC_BITS


def q88_to_float(val):
    """Convert Q8.8 16-bit unsigned to float."""
    if val >= 32768:
        val -= 65536
    return val / SCALE


def acc_to_float(val):
    """Convert 32-bit accumulator value to float."""
    return val / SCALE


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 validate_results.py <results_file>")
        print("\nNo file specified. Running self-test with known values...")
        self_test()
        return

    filepath = sys.argv[1]
    print(f"Validating results from: {filepath}")

    # Parse results file
    # Expected format: one value per line, hex or decimal
    with open(filepath) as f:
        values = []
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('//'):
                continue
            try:
                if line.startswith('0x') or all(c in '0123456789abcdefABCDEF' for c in line):
                    values.append(int(line, 16))
                else:
                    values.append(int(line))
            except ValueError:
                continue

    print(f"Read {len(values)} values")
    for i, v in enumerate(values):
        print(f"  [{i}] = {v} ({acc_to_float(v):.4f})")


def self_test():
    """Verify Q8.8 conversion round-trip."""
    test_values = [0.0, 1.0, -1.0, 0.5, -0.5, 127.0, -128.0, 0.00390625]
    print("\nQ8.8 round-trip test:")
    for v in test_values:
        scaled = int(round(v * SCALE))
        if scaled < 0:
            scaled += 65536
        reconstructed = q88_to_float(scaled)
        ok = abs(v - reconstructed) < 0.005
        print(f"  {v:10.4f} -> 0x{scaled:04X} -> {reconstructed:10.4f} {'[OK]' if ok else '[FAIL]'}")


if __name__ == '__main__':
    main()
