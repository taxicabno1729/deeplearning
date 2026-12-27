"""Tests for src.food_classifier (code from the food-vs-beverage notebook)."""

import csv

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.food_classifier import (
    CustomImageDataset,
    NeuralNetwork,
    test_loop as evaluate_loop,
    train_loop,
)


def test_neural_network_output_shape():
    model = NeuralNetwork()
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 512, 512))
    assert out.shape == (1, 2)


def test_custom_image_dataset_reads_images(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for name, color in (("food_a.png", (255, 0, 0)), ("bev_a.png", (0, 0, 255))):
        Image.new("RGB", (8, 8), color).save(img_dir / name)
    annotations = tmp_path / "labels.csv"
    with annotations.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "label"])
        writer.writerow(["food_a.png", 0])
        writer.writerow(["bev_a.png", 1])

    ds = CustomImageDataset(annotations, img_dir)
    assert len(ds) == 2
    image, label = ds[0]
    assert image.shape == (3, 8, 8)
    assert image.dtype == torch.float32
    assert 0.0 <= float(image.max()) <= 1.0
    assert label == 0


def test_train_loop_reduces_loss_on_tiny_linear_model():
    torch.manual_seed(0)
    X = torch.randn(8, 4)
    y = (X.sum(dim=1) > 0).long()
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=4)

    model = nn.Linear(4, 2)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

    first = train_loop(loader, model, loss_fn, optimizer)
    for _ in range(20):
        last = train_loop(loader, model, loss_fn, optimizer)
    assert last < first


def test_test_loop_returns_accuracy_and_loss():
    torch.manual_seed(0)
    X = torch.randn(6, 4)
    y = torch.zeros(6, dtype=torch.long)
    loader = DataLoader(TensorDataset(X, y), batch_size=3)
    model = nn.Linear(4, 2)
    accuracy, loss = evaluate_loop(loader, model, nn.CrossEntropyLoss())
    assert 0.0 <= accuracy <= 1.0
    assert loss >= 0.0
