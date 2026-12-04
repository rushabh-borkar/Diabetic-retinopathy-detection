import os, sys
import torch, torch.nn as nn
from fastapi import FastAPI, File, UploadFile, HTTPException
from torchvision import models, transforms as T

BASE = "/mnt/a/CNN/Diabetic retinopathy detection"
sys.path.insert(0, BASE)
from dr_preprocess import preprocess_bytes

MODEL_PATH = os.path.join(BASE, "best_resnet18_384.pth")
THRESHOLD = 0.3   # referable DR if P(grade 2, 3 or 4) >= this
CLASSES = ["No DR (0)", "Mild (1)", "Moderate (2)", "Severe (3)", "Proliferative (4)"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 5))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model = model.to(device).eval()

tfms = T.Compose([
    T.Resize((384, 384)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        img = preprocess_bytes(data)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this image")
    x = tfms(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()
    top = int(probs.argmax())
    referable = float(probs[2:].sum())
    return {
        "predicted_grade": CLASSES[top],
        "confidence": float(probs[top]),
        "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
        "referable_probability": referable,
        "refer": referable >= THRESHOLD,
    }
