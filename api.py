import os
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("DR_MODEL_PATH", ROOT / "best_resnet18_384.pth"))
MAX_BYTES = 20 * 1024 * 1024
app = FastAPI(title="Retina Atlas")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Choose an image smaller than 20 MB.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(415, "Choose a JPEG, PNG or WebP photograph.")
            if max(image.size) > 6000:
                raise HTTPException(413, "Resize the longest edge to 6000 pixels or less.")
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Could not read this image.")
    if not MODEL_PATH.is_file():
        raise HTTPException(503, "Grading is unavailable. Place best_resnet18_384.pth in the project folder and try again.")
    from app.inference384 import classify

    try:
        return classify(data, MODEL_PATH)
    except ValueError:
        raise HTTPException(400, "Could not decode the photograph.")


app.mount("/", StaticFiles(directory=ROOT / "retina_atlas", html=True), name="atlas")
