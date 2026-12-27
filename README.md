# deeplearning

Collection of practice notebooks showing the use of common deep-learning
resources. This is a learning repo, not a deployed application.

## Contents

- `Training_a_Question_Answering_Model.ipynb` — fine-tuning a DistilBERT
  question-answering model with TensorFlow over a SQuAD-style CSV export
  (expects a local `train-squad.csv`; the dataset is not committed)
- `food-vs-beverage-classification.ipynb` — a small CNN (PyTorch) that
  classifies food vs beverage images from the Kaggle
  `food-and-beverage-labels` dataset (paths in the notebook point at
  `/kaggle/input/...`; the images are not committed)
- `src/food_classifier.py` — the dataset/model/training-loop code from the food
  notebook extracted so it can be tested offline
- `tests/` — pytest suite for the extracted code and notebook JSON validity

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

## Tests

```bash
pytest -q
```

The tests run without the datasets or downloaded model weights: they cover the
dataset loader (with synthetic images), CNN forward-pass shape, and one
training/evaluation loop step.

## Notes / Limits

- Datasets (`train-squad.csv`, Kaggle images) and trained weights are not
  included in the repo.
- Notebooks are exploratory; the reusable code lives in `src/food_classifier.py`.
- The QA notebook needs TensorFlow + `transformers` + `datasets`; the food
  notebook needs PyTorch + `torchvision` (both listed in `requirements.txt`).

## License

Apache-2.0 — see [LICENSE](LICENSE). Copyright notice in [NOTICE](NOTICE).
