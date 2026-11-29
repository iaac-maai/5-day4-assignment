# Neural network assignments — Team 5

> **Day 4 submission: the church style classifier (Track A2).**
> The submission README is **[trackA2/README.md](trackA2/README.md)** (use case, dataset, how to run, approach, results with figures, limitations, AI usage disclosure and licence). The model is on Hugging Face: [iaac-maai/day4_team5_church_style_classifier](https://huggingface.co/iaac-maai/day4_team5_church_style_classifier), with its model card in [trackA2/models/README.md](trackA2/models/README.md).
>
> The Melbourne house-price MLP (Track A1, in `trackA1/`) is **extra work, not part of the submission**, so it has no Hugging Face model repository.

This repository contains two independent assignments for AI Methods I, IAAC MaAI 2026/27. Folders and track names follow the course brief: `trackA1/` and `trackA2/`.

| Track | Task | Start here |
|---|---|---|
| **Track A1 — Melbourne** (extra work) | Clean housing data, compare supervised regressors, and train a neural network to predict `log10(Price)` | [Track A1 README](trackA1/README.md) · [Notebook](trackA1/notebook/neural_networks_trackA.ipynb) |
| **Track A2 — Church classifier** (submission) | Classify church exterior photographs into six architectural styles using ResNet18 | [Track A2 README](trackA2/README.md) · [Notebook](trackA2/notebook/neural_network.ipynb) · [Model card](trackA2/models/README.md) |

```text
trackA1/
  README.md
  requirements.txt
  notebook/neural_networks_trackA.ipynb
  data/                         Melbourne raw and cleaned CSV files
  figures/                      Housing EDA and regression plots
  models/                       Regression pipelines, MLP, and preprocessing
trackA2/
  README.md
  requirements.txt
  notebook/neural_network.ipynb
  data/                         Church images, metadata, logs, and local caches
  figures/                      Classifier data, training, and evaluation plots
  models/                       Classifier weights, model card, inference script, and results
  scripts/                      Hugging Face synchronisation helper
```

Use the existing root `.venv` or create one and select it as the notebook kernel. Install only the dependencies for the track you need:

```bash
python -m pip install -r trackA1/requirements.txt
# Or, for the church classifier:
python -m pip install -r trackA2/requirements.txt
```

The root `requirements.txt` includes both tracks. Each notebook resolves its own track folder when launched from the repository root, its track folder, or its notebook directory. Existing outputs and trained model files were preserved during organisation; neither model needs retraining because files moved.

The church classifier is published on [Hugging Face](https://huggingface.co/iaac-maai/day4_team5_church_style_classifier). From the repository root, predict on your own photo without downloading the training images (the script fetches `model.pt` and `classes.json` from Hugging Face):

```bash
python trackA2/models/predict.py "path/to/church.jpg"
```

Downloaded data, caches, and model weights are excluded from new Git additions by `.gitignore`. They remain available in the local track folders. Code uses the [MIT licence](LICENSE); datasets and photographs retain their own licences, described in the track documentation.
