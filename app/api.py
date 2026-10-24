
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.model import predict_image

app = FastAPI(
    title="Diabetic Retinopathy API",
    description="Educational five-class retinal image classifier",
    version="1.0.0",
)


@app.get("/")
def home():
    return {"message": "Diabetic Retinopathy API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG, or WebP image.",
        )

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image.",
        )

    try:
        result = predict_image(image)
        return result
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the server logs.",
        )
