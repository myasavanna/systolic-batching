#!/usr/bin/env python3
"""
Train a small fully-connected MNIST classifier in PyTorch.
Architecture: 784 -> 128 -> 64 -> 10
Target: ~96% accuracy (float baseline)

Usage:
    python3 scripts/train_mnist.py

Outputs:
    data/mnist_model.pth  - Trained model weights
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

class MNISTNet(nn.Module):
    """Simple 3-layer FC network for MNIST."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128, bias=False)
        self.fc2 = nn.Linear(128, 64, bias=False)
        self.fc3 = nn.Linear(64, 10, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def train():
    # Data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        # No normalization — keep pixel values in [0, 1] for Q8.8 compatibility
    ])

    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    os.makedirs(data_dir, exist_ok=True)

    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # Model, optimizer
    model = MNISTNet()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    epochs = 15
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Evaluate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                output = model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)

        accuracy = 100.0 * correct / total
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch:2d}/{epochs}: loss={avg_loss:.4f}, accuracy={accuracy:.2f}%")

    # Save model
    model_path = os.path.join(data_dir, 'mnist_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    print(f"Final accuracy: {accuracy:.2f}%")

    return model, test_loader

if __name__ == '__main__':
    train()
