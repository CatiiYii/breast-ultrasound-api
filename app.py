"""FastAPI service for breast ultrasound classification (research demo, not for clinical use)."""
import io
import os
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from model_def import CLASSES, build_model, eval_transform

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.pth"))
MAX_BYTES = 10 * 1024 * 1024  # 10 MB


def load_model():
    model = build_model(pretrained=False)
    loaded = MODEL_PATH.exists()
    if loaded:
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model, loaded


model, model_loaded = load_model()
app = FastAPI(title="Breast Ultrasound Classifier API", version="1.0.0",
              description="ResNet18 trained on BreastMNIST. Research demo only, not a medical device.")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_loaded}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")
    try:
        img = Image.open(io.BytesIO(data)).convert("L")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid image")

    x = eval_transform(img).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].tolist()
    idx = max(range(len(probs)), key=probs.__getitem__)
    return {
        "prediction": CLASSES[idx],
        "probabilities": {c: round(p, 4) for c, p in zip(CLASSES, probs)},
        "model_loaded": model_loaded,
    }
