import cv2, numpy as np
from PIL import Image
from preprocess_aptos import crop_black_border, pad_to_square, ben_graham

SIZE = 384

def preprocess_bytes(image_bytes: bytes) -> Image.Image:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)      # BGR, same as cv2.imread in training
    if img is None:
        raise ValueError("Could not decode image")
    img = crop_black_border(img)
    img = pad_to_square(img)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = ben_graham(img, SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)     # training PNGs are read by PIL as RGB
    return Image.fromarray(img)
