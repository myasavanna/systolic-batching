#!/usr/bin/env python3
"""
Quantize trained MNIST model weights to Q8.8 fixed-point format.
Exports weight matrices and test images as hex files for RTL simulation.

Q8.8 format:
    - 16-bit signed integer
    - 8 integer bits (including sign), 8 fractional bits
    - Range: [-128.0, +127.99609375]
    - Resolution: 1/256 = 0.00390625
    - Conversion: q88_value = round(float_value * 256)

Usage:
    python3 scripts/quantize_weights.py

Inputs:
    data/mnist_model.pth

Outputs:
    data/mnist_weights/fc1_weights.hex  - 784 x 128 weight matrix
    data/mnist_weights/fc2_weights.hex  - 128 x 64 weight matrix
    data/mnist_weights/fc3_weights.hex  - 64 x 10 weight matrix
    data/mnist_test/test_images.hex     - Test images
    data/mnist_test/test_labels.hex     - Test labels
"""

import os
import sys
import struct
import numpy as np

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
from torchvision import datasets, transforms

FRAC_BITS = 8
SCALE = 1 << FRAC_BITS  # 256


def float_to_q88(val):
    """Convert float to Q8.8 signed 16-bit integer."""
    scaled = int(round(val * SCALE))
    # Clamp to 16-bit signed range
    scaled = max(-32768, min(32767, scaled))
    # Convert to unsigned 16-bit for hex representation
    if scaled < 0:
        scaled = scaled + 65536
    return scaled


def q88_to_float(val):
    """Convert Q8.8 unsigned 16-bit to float."""
    if val >= 32768:
        val = val - 65536
    return val / SCALE


def export_weight_matrix(weights_np, filepath):
    """Export a weight matrix as a hex file (one Q8.8 value per line)."""
    rows, cols = weights_np.shape
    with open(filepath, 'w') as f:
        # Header comment
        f.write(f"// Weight matrix: {rows} x {cols}\n")
        f.write(f"// Format: Q8.8 signed fixed-point (16-bit hex)\n")
        f.write(f"// Layout: row-major (row 0 first)\n")
        for i in range(rows):
            for j in range(cols):
                q88_val = float_to_q88(weights_np[i, j])
                f.write(f"{q88_val:04X}\n")

    print(f"  Exported {filepath}: {rows}x{cols} = {rows*cols} values")
    return rows * cols


def export_test_images(images, labels, img_path, lbl_path, num_images=100):
    """Export test images and labels as hex files."""
    with open(img_path, 'w') as f:
        f.write(f"// Test images: {num_images} x 784 pixels\n")
        f.write(f"// Format: Q8.8 (pixel values in [0, 1))\n")
        for idx in range(num_images):
            img = images[idx].numpy().flatten()
            for pixel in img:
                q88_val = float_to_q88(pixel)
                f.write(f"{q88_val:04X}\n")

    with open(lbl_path, 'w') as f:
        f.write(f"// Test labels: {num_images} labels\n")
        for idx in range(num_images):
            f.write(f"{int(labels[idx]):d}\n")

    print(f"  Exported {num_images} test images to {img_path}")
    print(f"  Exported {num_images} test labels to {lbl_path}")


def analyze_quantization(weights_np, name):
    """Analyze quantization error for a weight matrix."""
    q88_vals = np.array([[float_to_q88(w) for w in row] for row in weights_np])
    reconstructed = np.array([[q88_to_float(v) for v in row] for row in q88_vals])

    error = np.abs(weights_np - reconstructed)
    print(f"  {name}: range=[{weights_np.min():.4f}, {weights_np.max():.4f}], "
          f"mean_abs_err={error.mean():.6f}, max_err={error.max():.6f}")


def main():
    data_dir = os.path.join(project_root, 'data')
    weight_dir = os.path.join(data_dir, 'mnist_weights')
    test_dir = os.path.join(data_dir, 'mnist_test')
    os.makedirs(weight_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # Load trained model
    model_path = os.path.join(data_dir, 'mnist_model.pth')
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Run train_mnist.py first.")
        sys.exit(1)

    state_dict = torch.load(model_path, map_location='cpu', weights_only=True)

    print("=== Quantizing weights to Q8.8 ===\n")

    # Export each weight matrix
    layers = [
        ('fc1.weight', 'fc1_weights.hex'),
        ('fc2.weight', 'fc2_weights.hex'),
        ('fc3.weight', 'fc3_weights.hex'),
    ]

    total_params = 0
    for key, filename in layers:
        # PyTorch Linear stores weights as [out_features, in_features]
        weights = state_dict[key].numpy()
        filepath = os.path.join(weight_dir, filename)

        analyze_quantization(weights, key)
        count = export_weight_matrix(weights, filepath)
        total_params += count

    print(f"\nTotal parameters: {total_params}")

    # Export test images
    print("\n=== Exporting test images ===\n")
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    # Gather test data
    images = torch.stack([test_dataset[i][0] for i in range(100)])
    labels = torch.tensor([test_dataset[i][1] for i in range(100)])

    export_test_images(
        images, labels,
        os.path.join(test_dir, 'test_images.hex'),
        os.path.join(test_dir, 'test_labels.hex'),
        num_images=100
    )

    # Validate quantized inference in Python
    print("\n=== Validating quantized inference ===\n")
    validate_quantized_inference(state_dict, test_dataset)


def validate_quantized_inference(state_dict, test_dataset, num_test=1000):
    """Run inference using quantized weights in Python to measure accuracy."""

    # Quantize all weights
    w1 = state_dict['fc1.weight'].numpy()  # [128, 784]
    w2 = state_dict['fc2.weight'].numpy()  # [64, 128]
    w3 = state_dict['fc3.weight'].numpy()  # [10, 64]

    # Quantize to Q8.8 and back
    def quantize_matrix(m):
        return np.array([[q88_to_float(float_to_q88(v)) for v in row] for row in m])

    w1_q = quantize_matrix(w1)
    w2_q = quantize_matrix(w2)
    w3_q = quantize_matrix(w3)

    # Run inference
    correct_float = 0
    correct_quant = 0

    for idx in range(num_test):
        img = test_dataset[idx][0].numpy().flatten()  # [784]
        label = test_dataset[idx][1]

        # Float inference
        h1 = np.maximum(0, w1 @ img)
        h2 = np.maximum(0, w2 @ h1)
        out_float = w3 @ h2
        pred_float = np.argmax(out_float)
        if pred_float == label:
            correct_float += 1

        # Quantized inference (simulating RTL behavior)
        img_q = np.array([q88_to_float(float_to_q88(p)) for p in img])

        # Fixed-point matmul: quantize intermediate results
        def q88_matmul(W, x):
            """Simulate Q8.8 matrix-vector multiply with truncation."""
            result = np.zeros(W.shape[0])
            for i in range(W.shape[0]):
                acc = 0.0
                for j in range(W.shape[1]):
                    # Multiply in Q8.8, truncate product
                    w_q = float_to_q88(W[i, j])
                    x_q = float_to_q88(x[j])
                    # Signed values
                    if w_q >= 32768: w_q -= 65536
                    if x_q >= 32768: x_q -= 65536
                    product = (w_q * x_q) >> FRAC_BITS
                    acc += product
                # Saturate to Q8.8
                acc = max(-32768, min(32767, int(acc)))
                result[i] = acc / SCALE
            return result

        h1_q = np.maximum(0, q88_matmul(w1_q, img_q))
        h2_q = np.maximum(0, q88_matmul(w2_q, h1_q))
        out_q = q88_matmul(w3_q, h2_q)
        pred_quant = np.argmax(out_q)
        if pred_quant == label:
            correct_quant += 1

    float_acc = 100.0 * correct_float / num_test
    quant_acc = 100.0 * correct_quant / num_test
    print(f"Float inference accuracy:  {float_acc:.2f}% ({correct_float}/{num_test})")
    print(f"Q8.8 quantized accuracy:   {quant_acc:.2f}% ({correct_quant}/{num_test})")
    print(f"Accuracy drop:             {float_acc - quant_acc:.2f}%")


if __name__ == '__main__':
    main()
