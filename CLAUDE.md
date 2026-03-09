# CLAUDE.md

This file provides guidance for AI assistants working with this repository.

## Project Overview

This is an educational deep learning repository containing Jupyter notebooks that demonstrate common machine learning techniques across two domains:

- **Computer Vision** — Binary image classification (food vs. beverage) using a custom CNN in PyTorch
- **Natural Language Processing** — Question answering via fine-tuning DistilBERT (SQuAD dataset) using TensorFlow/Keras + Hugging Face Transformers

The repository is a learning resource, not a production application. There are no standalone scripts, test suites, or build pipelines.

## Repository Structure

```
deeplearning/
├── README.md
├── CLAUDE.md
├── food-vs-beverage-classification.ipynb   # PyTorch image classification
└── Training_a_Question_Answering_Model.ipynb  # HuggingFace QA fine-tuning
```

## Notebooks

### `food-vs-beverage-classification.ipynb`

**Framework:** PyTorch
**Task:** Binary image classification (food = 0, beverage = 1)
**Dataset:** Custom Kaggle dataset — 1,700 training / 476 validation images (512×512 RGB, CSV annotations)

**Architecture (`NeuralNetwork`):**
- Conv2d(3→6, k=2) → MaxPool2d(2) → Conv2d(6→16, k=2) → Flatten → Dropout(0.2) → FC(258064→120→84→2)

**Key conventions in this notebook:**
- Custom `CustomImageDataset` follows the PyTorch `Dataset` protocol (`__init__`, `__len__`, `__getitem__`)
- Device selection order: CUDA → MPS → CPU
- Separate `train_loop()` and `test_loop()` functions; loss logged every 10 batches
- Optimizer: SGD (lr=1e-3); Loss: CrossEntropyLoss; Epochs: 5; Batch size: 16

### `Training_a_Question_Answering_Model.ipynb`

**Framework:** TensorFlow / Keras + Hugging Face Transformers
**Task:** Extractive QA (predict answer span start/end positions)
**Dataset:** SQuAD — 78,138 training / 8,683 test examples (CSV format: `context`, `question`, `id`, `answer_start`, `text`)

**Model:** `distilbert-base-cased` via `TFAutoModelForQuestionAnswering`

**Key conventions in this notebook:**
- Tokenization via `AutoTokenizer` with `max_length=384`, `doc_stride=128`, offset mapping enabled
- `prepare_train_features()` handles multi-span tokenization and computes token-level start/end positions
- Batch preprocessing uses `datasets.map()` with `num_proc=3`
- Mixed precision training (float16) enabled
- Optimizer: Adam (lr=5e-5); Framework: Keras `.fit()` API

## Dependencies

Dependencies are installed inline within notebooks via `pip`. There is no `requirements.txt` or lock file.

| Package | Purpose | Notebook |
|---------|---------|---------|
| `torch` | Core deep learning | food-vs-beverage |
| `torchvision` | Image transforms, DataLoader utilities | food-vs-beverage |
| `tensorflow` | Deep learning framework | QA model |
| `transformers` | Pre-trained models (DistilBERT) | QA model |
| `datasets` | Efficient dataset loading/processing | QA model |
| `numpy` | Numerical computing | both |
| `pandas` | Data loading from CSV | both |
| `matplotlib` | Visualization | both |

**Runtime environments used:**
- Notebook 1: Kaggle Python Docker (Python 3.10.12)
- Notebook 2: Google Colab (Python 3.9.6)

## Development Workflow

Since this repository consists solely of notebooks, the typical workflow is:

1. **Open** the notebook in Jupyter, Kaggle, or Google Colab
2. **Run all cells** sequentially (notebooks are designed for top-to-bottom execution)
3. **Install dependencies** — the first code cell in each notebook handles `pip install` calls
4. **Modify** model architecture, hyperparameters, or data preprocessing inline
5. **Commit** the executed notebook (with outputs) back to the repository

There is no build step, linting, or automated test suite.

## Code Conventions

- **Model classes** inherit from `torch.nn.Module`; layers defined in `__init__`, forward pass in `forward()`
- **Dataset classes** implement the standard PyTorch `Dataset` protocol
- **Training and evaluation** are kept in separate functions (`train_loop`, `test_loop`) rather than combined
- **Device handling** is explicit — models and tensors are moved with `.to(device)`
- **Visualization** uses `matplotlib` inline within notebooks; batch previews use `torchvision.utils.make_grid`
- **No abstraction beyond what is needed** — code is intentionally direct for readability

## What This Repository Does NOT Have

- No `requirements.txt`, `pyproject.toml`, or `setup.py`
- No test files or test framework
- No CI/CD pipelines (no `.github/workflows/`, etc.)
- No standalone Python modules or packages
- No linting or formatting configuration

When adding new work, follow the same notebook-centric pattern unless there is a specific reason to introduce standalone scripts.
