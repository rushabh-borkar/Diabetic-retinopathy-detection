from functools import lru_cache

import torch
import torch.nn as nn
from torchvision import models, transforms as T
from dr_preprocess import preprocess_bytes

THRESHOLD = 0.3   # referable DR if P(grade 2, 3 or 4) >= this
CLASSES = ["No DR (0)", "Mild (1)", "Moderate (2)", "Severe (3)", "Proliferative (4)"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@lru_cache(maxsize=1)
def load_model(model_path):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 5))
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return model.to(device).eval()

tfms = T.Compose([
    T.Resize((384, 384)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def classify(data, model_path):
    model = load_model(model_path)
    img = preprocess_bytes(data)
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
