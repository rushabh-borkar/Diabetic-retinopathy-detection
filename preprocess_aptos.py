"""
One-time preprocessing for APTOS 2019 fundus images.

Steps per image:
  1. Crop the black border around the retina
  2. Pad to a square (no aspect-ratio distortion)
  3. Resize to SIZE x SIZE
  4. Ben Graham enhancement (subtract local average colour)
  5. Save as PNG into OUT_DIR

Run from a terminal (NOT inside the notebook):
    pip install opencv-python tqdm
    python preprocess_aptos.py
"""

import os
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np
from tqdm import tqdm

# ---------------- EDIT THESE ----------------
SRC_DIR = r"A:\CNN\Diabetic retinopathy detection\train_images\train_images"
OUT_DIR = r"A:\CNN\Diabetic retinopathy detection\train_images_384"
SIZE = 384            # change to 512 later if results justify it
NUM_PROCS = max(1, cpu_count() - 2)   # leave 2 cores free
# --------------------------------------------


def crop_black_border(img, thresh=7):
    """Crop away the dark background around the fundus."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > thresh
    if mask.sum() == 0:          # fully dark image, leave as is
        return img
    ys, xs = np.where(mask)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def pad_to_square(img):
    h, w = img.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def ben_graham(img, size):
    sigma = size / 30.0
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    out = cv2.addWeighted(img, 4, blurred, -4, 128)
    # keep only the circular retina region, black outside
    mask = np.zeros(out.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.48), 255, -1)
    out = cv2.bitwise_and(out, out, mask=mask)
    return out


def process_one(fname):
    src = os.path.join(SRC_DIR, fname)
    dst = os.path.join(OUT_DIR, os.path.splitext(fname)[0] + ".png")
    if os.path.exists(dst):      # resume-friendly
        return None
    img = cv2.imread(src)
    if img is None:
        return fname             # report unreadable files
    img = crop_black_border(img)
    img = pad_to_square(img)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = ben_graham(img, SIZE)
    cv2.imwrite(dst, img)
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(SRC_DIR)
             if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    print(f"{len(files)} images | size {SIZE} | {NUM_PROCS} processes")

    failed = []
    with Pool(NUM_PROCS) as pool:
        for res in tqdm(pool.imap_unordered(process_one, files, chunksize=16),
                        total=len(files)):
            if res:
                failed.append(res)

    print(f"Done. Saved to: {OUT_DIR}")
    if failed:
        print(f"Could not read {len(failed)} files: {failed[:10]}")


if __name__ == "__main__":      # required on Windows for multiprocessing
    main()
