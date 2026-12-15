# Breast Ultrasound Classifier API

![CI](https://github.com/<your-username>/breast-ultrasound-api/actions/workflows/ci.yml/badge.svg)

End-to-end ML-Ops demo: train a ResNet18 on breast ultrasound images, serve it with **FastAPI**,
package it with **Docker**, and test/build it automatically with **GitHub Actions**.

> Research demo only. Not a medical device and not for clinical use.

## Data
[BreastMNIST](https://medmnist.com/) (MedMNIST v2, CC BY 4.0): 780 breast ultrasound images,
binary task *malignant* vs *normal/benign*, split 546 / 78 / 156. Images used at 128×128.
Downloaded automatically by `train.py`.

## Results (test set)
| Model | Input | Accuracy | AUC |
|---|---|---|---|
| ResNet18 (ImageNet-pretrained), CPU, 10 epochs | 128×128 | 0.904 | 0.923 |

## Project structure
```
model_def.py   # model + preprocessing shared by training and serving
train.py       # training script (CPU)
app.py         # FastAPI service: GET /health, POST /predict
Dockerfile     # CPU-only image, non-root user, healthcheck
tests/         # API unit tests (pytest)
.github/workflows/ci.yml  # CI: tests -> docker build -> smoke test
```

## Run with Docker
```bash
docker build -t breast-ultrasound-api .
docker run -p 8000:8000 breast-ultrasound-api
```
Open http://localhost:8000/docs and try `POST /predict` with an ultrasound image.

```bash
curl -F "file=@sample.png" http://localhost:8000/predict
# {"prediction":"normal_or_benign","probabilities":{"malignant":0.12,"normal_or_benign":0.88},"model_loaded":true}
```

## Screenshots
Prediction via Swagger UI (`/docs`) on a malignant test image:

![Prediction](docs/predict.png)

Container running in Docker Desktop, with healthcheck calls to `/health` in the logs:

![Container](docs/container.png)

## Run locally (without Docker)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-train.txt -r requirements-dev.txt
python train.py          # ~10-20 min on CPU, writes model/model.pth
pytest -q
uvicorn app:app --reload
```
