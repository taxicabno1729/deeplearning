"""Reusable parts of the deep-learning practice notebooks.

The notebooks are exploratory; the model, dataset and training-loop code from
``food-vs-beverage-classification.ipynb`` lives here so it can be unit-tested.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset


class CustomImageDataset(Dataset):
    """Image dataset backed by a two-column CSV (filename,label)."""

    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        with open(annotations_file, newline="") as fh:
            reader = csv.reader(fh)
            rows = [row for row in reader if row]
        if rows and not rows[0][1].lstrip("-").isdigit():
            rows = rows[1:]  # skip a header row like filename,label
        self.img_rows = rows
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.img_rows)

    def __getitem__(self, idx):
        filename, label = self.img_rows[idx][0], self.img_rows[idx][1]
        image = Image.open(self.img_dir / filename).convert("RGB")
        image = torch.from_numpy(np.asarray(image, dtype="float32") / 255.0).permute(2, 0, 1)
        label = int(label)
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label


class NeuralNetwork(nn.Module):
    """CNN from the food-vs-beverage notebook (input 512x512, 2 classes)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 2)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=0.2)
        self.fc1 = nn.Linear(16 * 127 * 127, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.dropout(x)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def train_loop(dataloader, model, loss_fn, optimizer) -> float:
    """One training epoch; returns the average batch loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    for X, y in dataloader:
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
        num_batches += 1
    return total_loss / num_batches if num_batches else 0.0


def test_loop(dataloader, model, loss_fn) -> tuple[float, float]:
    """Evaluate the model; returns (accuracy_fraction, avg_loss)."""
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0.0, 0
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches if num_batches else 1
    accuracy = correct / size if size else 0.0
    return accuracy, test_loss
