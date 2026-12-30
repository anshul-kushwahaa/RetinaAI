# RetinaAI — AI-Based Eye Disease Detection

A web application that screens fundus photographs for **diabetic retinopathy (DR)** and grades severity from 0 to 4.

## Features

- DenseNet121 classifier with transfer learning and fine-tuning
- Grad-CAM attention map showing which regions influenced each result
- Referral advice, plus warnings for uncertain results and non-fundus images
- Printable report (save as PDF)
- Searchable scan history with CSV export, kept in the browser
- Light and dark themes
- Model performance dashboard based on a held-out test set
- Uploads are processed in memory and never written to disk

## DR severity grades

| Grade | Severity |
|-------|----------|
| 0 | No DR |
| 1 | Mild NPDR |
| 2 | Moderate NPDR |
| 3 | Severe NPDR |
| 4 | Proliferative DR |

## How it works

```
fundus photo → crop border, resize 224×224 → DenseNet121 → 5 grade probabilities → Grad-CAM
```

[retina.py](retina.py) holds the image preprocessing used by both training and the server.

## Results

Measured on 526 held-out test images (split 2,452 train / 526 validation / 526 test):

| Metric | Value |
|--------|-------|
| Accuracy | 79.3% (always guessing grade 0: 51.3%) |
| Quadratic weighted kappa | 0.901 |
| Sensitivity, referable DR (grade 2+) | 91.2% |
| Specificity, referable DR | 93.5% |

| Grade | Precision | Recall | Test images |
|-------|-----------|--------|-------------|
| 0 | 97% | 98% | 270 |
| 1 | 52% | 47% | 51 |
| 2 | 69% | 69% | 138 |
| 3 | 33% | 52% | 27 |
| 4 | 71% | 50% | 40 |

The model separates healthy from diseased retinas well, but is much weaker at telling grades 1, 3 and 4 apart.

## Project structure

```
app.py               Flask server: web page and API
train.py             Training and evaluation
retina.py            Shared image preprocessing
index.html, static/  Web interface
tests/               Automated tests
dataset/             APTOS 2019 data (not in the repository)
model/               Trained model (not in the repository) and metrics.json
```

## Setup

```bash
git clone https://github.com/anshul-kushwahaa/RetinaAI.git
cd RetinaAI
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Train

Download [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) and put `train.csv` and the images in `dataset/` and `dataset/train/`.

```bash
python train.py
```

Training removes duplicate images (and drops copies with conflicting grades), splits the data 70/15/15 by grade, and writes `model/retina_model.h5` and `model/metrics.json`.

## Run

```bash
python app.py
```

Open http://127.0.0.1:5000.

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

## API

| Route | Description |
|-------|-------------|
| `GET /health` | Server and model status |
| `GET /metrics` | Test-set evaluation results |
| `POST /predict` | Multipart field `file` (JPG or PNG, up to 15 MB) |

`/predict` returns `grade`, `confidence`, `all_probabilities`, `referable_probability` (grade 2+), `processed_image`, `heatmap`, `warnings` and `is_fundus`.

## Deployment

The model file is not tracked by git, so a host such as Render will not receive it from this repository. To deploy, add it with Git LFS or download it during the build.

## Limitations

- Trained on one public dataset; performance on other cameras and populations is unknown.
- The attention map is a rough guide, not a lesion detector.
- The non-fundus check is a simple colour test and can be fooled.

## Disclaimer

For research and education only. This is not a medical device and does not replace a qualified ophthalmologist.

## Author

**Anshul Kushwaha** — [@anshul-kushwahaa](https://github.com/anshul-kushwahaa)

## License

MIT
