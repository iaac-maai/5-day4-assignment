# Church Style Classifier: recognising architectural styles from photos

**Team 5:** Soumyajyoti Datta, Sindhuja Davuluri, Breno Sader, Diego Alpízar
**Course:** AI Methods I – Day 4: Neural networks and computer vision (IAAC MaAI 2026/27)
**Track:** A2 — image classifier with a pretrained CNN (church style classifier). This is the team's Day 4 submission.
**Model on Hugging Face:** https://huggingface.co/iaac-maai/day4_team5_church_style_classifier

![What the model does: test images with the true and predicted style](figures/12_test_predictions.png)
*Eight correct and four incorrect test predictions, deliberately sampled for illustration. Use the full test metrics below to assess accuracy.*

## Use case

A heritage office or an architecture archive with thousands of untagged photos of churches wants to **pre-sort them by architectural style** (Romanesque, Gothic, Renaissance, Baroque, Classical, Modern), so that experts check the right folders first. A wrong label costs an expert a few seconds to correct; the real risk is a confident mistake that nobody checks, so the model reports its probability and photos below 60 % are flagged for an expert.

## Dataset

| | |
|---|---|
| **Name** | WikiChurches, subset WikiChurches-6 (Barz and Denzler, NeurIPS 2021 Datasets and Benchmarks) |
| **Source** | [Zenodo, DOI 10.5281/zenodo.5166987](https://doi.org/10.5281/zenodo.5166987) · [paper](https://arxiv.org/abs/2108.06959) |
| **Size** | 8,488 photos of church exteriors in 6 styles with official train / validation / test splits made **by church**. We use a reproducible subset of 2,646 images: at most 300 training and 150 test images per style, and the full validation set (306). |
| **Licence** | Dataset: CC BY-SA 4.0. Images: Wikimedia Commons, each with its own free licence (mostly CC BY-SA, CC BY, CC0, public domain); authors and licences are in `image_meta.json`, and the credits of every image shown in our figures are in [`figures/figure_credits.csv`](figures/figure_credits.csv). |

The notebook downloads only the images it needs: it reads the 12.4 GB ZIP on Zenodo **remotely** (byte-range requests) and stores each image resized to 256 px, so less than 100 MB stays on disk.

The [public dataset page](https://zenodo.org/records/5166987) and [direct file links in the model card](models/README.md#download-the-dataset-when-needed) were verified on 14 November 2026. Dataset downloads are needed for training or evaluation; prediction on your own image requires the trained checkpoint and class labels, not the training dataset. The trained `model.pt` and class labels are available in the Hugging Face repository.

## Track A2 structure

Paths below are relative to `trackA2/`. The shared environment, repository index, and code licence are at the repository root.

```
├── data/                       # downloaded data (not committed): labels, metadata, resized images
├── figures/                    # exported plots (+ figure_credits.csv)
├── models/                     # model card (README.md) + its figures; model.pt lives on Hugging Face
├── notebook/
│   └── neural_network.ipynb    # the full pipeline: data → baseline → training → diagnosis → experiments → test → application
├── scripts/                    # Hugging Face synchronisation helper
├── README.md
└── requirements.txt
```

## How to run

```bash
# From the repository root:
python -m venv .venv
.venv\Scripts\activate           # macOS / Linux: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU; omit the index URL for CPU
pip install -r trackA2/requirements.txt
```

Open `trackA2/notebook/neural_network.ipynb` from the repository root, select the `.venv` kernel and run all cells. The first run downloads about 3.5 GB once (about 20 minutes: Zenodo allows 133 requests per minute). The exported checkpoint was trained on **NVIDIA GeForce RTX 4070 Laptop GPU**; the three training runs took about **2 minutes in total** (0.9, 0.9 and 0.3 minutes, see `models/experiments.csv`), so the image download is by far the slowest step. See `models/run_metadata.json` for run details. Without a GPU, the notebook sets `TRAIN = False` and uses the published weights from Hugging Face.

## Approach

- **Architecture:** ResNet18 pretrained on ImageNet (11.2 M parameters), all layers frozen, with a new last layer `nn.Linear(512, 6)` (3,078 trainable parameters).
- **Training:** Adam, learning rate 0.001, batch 32, up to 20 epochs with early stopping on the validation loss (patience 4); augmentation: random resized crops (scale 0.7–1), horizontal flips, brightness and contrast jitter.
- **Baseline:** always predict the majority class of the training set.
- **Experiments (validation set):** (1) a class-weighted loss for the rare styles; (2) fine-tuning the last block (`layer4`) with a 10× smaller learning rate. The final model is selected by validation macro F1.

## Results

The checkpoint was trained again because the earlier weights were unavailable. These results describe `models/model.pt`. The selected experiment is **frozen + class weights**, chosen by validation macro F1.

| Experiment | Validation accuracy | Validation macro F1 |
| --- | --- | --- |
| frozen | 0.533 | 0.517 |
| frozen + class weights | 0.595 | 0.586 |
| frozen + class weights + fine-tuned layer4 | 0.575 | 0.577 |

| Metric (788 test images) | Majority baseline | Exported classifier |
| --- | --- | --- |
| accuracy | 0.190 | 0.557 |
| balanced accuracy | 0.167 | 0.556 |
| macro F1 | 0.053 | 0.551 |

![Training curves](figures/08_experiment_curves.png)
*Training and validation curves of the three experiments. The two frozen runs keep training and validation close (validation accuracy around 0.55–0.60, far above the majority baseline). Fine-tuning `layer4` (epochs 18–23) overfits quickly: training accuracy climbs towards 0.95 while the validation loss rises from about 1.1 to 1.3, so early stopping ends it after 6 epochs.*

![Test confusion matrix](figures/11_confusion_matrix_test.png)
*Test confusion matrix (rows: true style). Modern is the easiest style (107 of 127 correct). The biggest confusion is between the two medieval styles: 34 Gothic churches are predicted Romanesque and 25 Romanesque churches Gothic. Baroque, Classical and Renaissance also mix with each other (e.g. 26 Baroque and 23 Classical churches predicted Renaissance), which matches styles that share columns, domes and pediments.*

Detailed per-class results, checkpoint checksum, library versions and inference instructions are in the [model card](models/README.md).

## Limitations

- Only church exteriors, mostly from Germany and neighbouring countries: the model knows nothing about other building types and little about churches from other regions.
- Six broad styles: revival styles, regional variants and buildings with several building phases are forced into one class; labels come from Wikidata, not from experts.
- Mostly sunny, frontal, daytime photos from Wikipedia; interiors, details and drone views are rare.
- We used a subset (2,646 of 8,488 images); the test set has about 100–150 images per style, so scores are uncertain by a few points.

## AI usage disclosure

| | |
|---|---|
| **Tools** | Claude (Anthropic). |
| **Why** | To support us with the code and the documentation. |
| **Where** | Notebook code, figures, this README and the model card. |
| **How** | We reviewed its output and checked the readings against the figures and tables of the notebook. |

**Lessons learned:**

- **The best model was not the biggest one.** Fine-tuning `layer4` trains far more parameters, but with 1,552 training images it stopped after 6 epochs and did not beat the frozen network with class weights (validation macro F1 0.577 vs 0.586). Validation and test macro F1 stay close (0.586 and 0.551), so choosing by validation did not overfit the selection.
- **Class weights move errors; they do not remove them.** On validation, the weighted loss raised the recall of Renaissance from 0.19 to 0.71, but Classical fell from 0.58 to 0.26. On test, Classical (recall 0.37) and Renaissance (precision 0.42) remain the weakest styles; they also have the fewest test images (112 and 99), while Modern is clearly the easiest (F1 0.82).
- **A confidence threshold is not a safety net on its own.** On the six new churches, the model was right 4 times and the 60 % threshold flagged 3 photos, including the wrong Classical prediction (Rotunda of Mosta). But the Basilica of La Mercè, which is Baroque, was predicted Renaissance with 70 % and would pass unchecked: exactly the confident mistake our use case warns about.

## License

Code released under the [MIT License](../LICENSE). The model is released under the MIT License (see the model card). The data is subject to its own licence: WikiChurches is CC BY-SA 4.0 and every image keeps its Wikimedia Commons licence.

## Predict without the dataset

The trained weights (`model.pt`) are not committed to GitHub; they live on [Hugging Face](https://huggingface.co/iaac-maai/day4_team5_church_style_classifier). From the repository root, run `python trackA2/models/predict.py "path/to/church.jpg"`: the script downloads `model.pt` and `classes.json` from Hugging Face (needs `huggingface_hub`). To predict offline, put `model.pt` and `classes.json` in a folder and add `--model-dir <folder>`. See the [model card](models/README.md) for installation, online downloads, offline prediction, and retraining instructions.
