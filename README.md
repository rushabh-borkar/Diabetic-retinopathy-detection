# Diabetic Retinopathy Detection (ResNet-18)

Deep-learning system that grades diabetic retinopathy (DR) from retinal fundus photographs into five severity levels and flags images that should be **referred** to a doctor. It includes a training notebook, an image-preprocessing pipeline, a FastAPI inference server and a Streamlit web page.

> **Educational prototype only.** This model is not a diagnostic tool and must not be used to make medical decisions.

---

## Features

- 5-class DR grading: No DR (0), Mild (1), Moderate (2), Severe (3), Proliferative (4)
- **Referable-DR screening**: flags grade 2 or higher using the summed probability of grades 2, 3 and 4 (threshold 0.3)
- Preprocessing that matches training exactly (black-border crop, square padding, Ben Graham enhancement, 384 x 384)
- FastAPI `/predict` endpoint and a Streamlit upload page
- Experiment tracking with MLflow

---

## Dataset

[APTOS 2019 Blindness Detection](https://www.kaggle.com/datasets/mariaherrerot/aptos2019) (Kaggle mirror `mariaherrerot/aptos2019`).

| Split | Images | Use |
|---|---|---|
| `train_1.csv` | 2,930 | 80 / 20 stratified split (seed 42) into 2,344 train and 586 validation images |
| `test.csv` | 366 | Held-out test, used only for the final check |

Class counts in `train_1.csv`: No DR 1434, Mild 300, Moderate 808, Severe 154, Proliferative 234 (strongly imbalanced).

Download (needs your own Kaggle credentials; never commit them):

```python
import kagglehub
path = kagglehub.dataset_download("mariaherrerot/aptos2019")
```

---

## Method

**Preprocessing** (`preprocess_aptos.py`, one-off for the training images; `dr_preprocess.py` for single images at inference):

1. Crop the black border around the retina
2. Pad to a square (no aspect-ratio distortion)
3. Resize to 384 x 384
4. Ben Graham enhancement (subtract the local average colour) and a circular retina mask
5. Save as PNG into `train_images_384/`

**Model and training** (notebook `code.ipynb`):

| Item | Setting |
|---|---|
| Backbone | ResNet-18, ImageNet pretrained |
| Head | Dropout 0.3 + Linear(512 -> 5) |
| Input | 384 x 384, ImageNet mean/std normalisation |
| Augmentation | Random horizontal flip, vertical flip, rotation (up to 360 degrees) |
| Loss | Cross-entropy with class weights (`n / (5 * count_class)`) |
| Optimiser | Adam, learning rate 1e-4 |
| Schedule | Cosine annealing (25 epochs, minimum lr 1e-6) |
| Batch size | 16, mixed precision (autocast + GradScaler) |
| Model selection | Early stopping on quadratic weighted kappa (QWK), patience 8 |

---

## Results

Final model: `best_resnet18_384.pth`.

**Validation set (586 images)**

| Metric | Value |
|---|---|
| Accuracy | 0.8089 |
| Macro F1 | 0.7069 |
| QWK | 0.9221 |

| Class | Precision | Recall | Support |
|---|---|---|---|
| No DR (0) | 0.989 | 0.958 | 287 |
| Mild (1) | 0.532 | 0.833 | 60 |
| Moderate (2) | 0.815 | 0.603 | 161 |
| Severe (3) | 0.361 | 0.710 | 31 |
| Proliferative (4) | 0.882 | 0.638 | 47 |

**Held-out test set (366 images), run through the API with raw images**

- Accuracy 0.814 (298 / 366), QWK 0.888
- Confusion matrix (rows = true grade, columns = predicted grade):

| True \ Pred | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| **0** | 195 | 3 | 1 | 0 | 0 |
| **1** | 1 | 21 | 7 | 0 | 1 |
| **2** | 0 | 21 | 57 | 8 | 1 |
| **3** | 0 | 0 | 8 | 7 | 2 |
| **4** | 0 | 4 | 7 | 4 | 18 |

**Referable DR (grade 2 or higher)**

| Rule | Set | Sensitivity | Specificity |
|---|---|---|---|
| Top class (argmax) | Validation | 0.862 | 0.977 |
| Summed probability >= 0.3 | Validation | 0.925 | 0.931 |
| Summed probability >= 0.3 | Test | 0.912 | 0.948 |

The 0.3 threshold was chosen on the validation set, so the test row is the more honest estimate.

---

## Project structure

```
.
├── code.ipynb              # data exploration, training, evaluation
├── preprocess_aptos.py     # one-off preprocessing of the training images
├── dr_preprocess.py        # same preprocessing for a single uploaded image
├── api.py                  # FastAPI inference server (POST /predict)
├── streamlit_app.py        # Streamlit web page
├── mlflow_tracking.py      # MLflow experiment tracking
├── requirements.txt
├── train_1.csv, test.csv   # labels
└── best_resnet18_384.pth   # trained weights (not in the repository by default)
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, install the CUDA build of PyTorch first if you want to use the GPU:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`

1. **Preprocess the data.** Edit `SRC_DIR`, `OUT_DIR` and `SIZE` at the top of `preprocess_aptos.py`, then run `python preprocess_aptos.py`.
2. **Train.** Open `code.ipynb`, point the image folder at `train_images_384`, and run the cells. Give every training run its own checkpoint file name so older models are not overwritten.
3. Place the trained `best_resnet18_384.pth` beside `api.py`, or set the `DR_MODEL_PATH` environment variable to its full path.

---

## Run the app

From the project folder, start Retina Atlas and the model API together. For Windows PowerShell with Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart pillow torch torchvision numpy opencv-python-headless tqdm
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and choose an original fundus image. Drag the 3D projection to rotate it. **Grade photograph** submits it to the local classifier. The viewer works without weights. Grading requires the trained 384-pixel checkpoint described above. The sample is for visualization only.

For the optional Streamlit interface, install the full requirements and run these commands in separate terminals:

```bash
uvicorn api:app --port 8000
```

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501`, upload a fundus image and press **Analyze image**.

**API response** (`POST /predict`, multipart field `file`):

```json
{
  "predicted_grade": "Moderate (2)",
  "confidence": 0.62,
  "probabilities": {"No DR (0)": 0.01, "Mild (1)": 0.20, "Moderate (2)": 0.62, "Severe (3)": 0.11, "Proliferative (4)": 0.06},
  "referable_probability": 0.79,
  "refer": true
}
```

---

## Notes and troubleshooting

- **Upload original fundus images, not files from `train_images_384/`.** The API preprocesses every upload, so images that were already preprocessed would be processed twice and give wrong results.
- **`ModuleNotFoundError: dr_preprocess`**: run the notebook or server from the project folder, or add the folder to `sys.path`.
- **`python-multipart` is required** by FastAPI for file uploads (it is in `requirements.txt`).
- **Windows paths** (`A:\...`) in the notebook and in `preprocess_aptos.py` must be changed to the matching paths on your system (for example `/mnt/a/...` in WSL).

---

## Limitations

- Trained on a single dataset (APTOS 2019). Photos from other cameras and clinics can look different and may give worse results.
- Strong class imbalance: the Severe and Proliferative classes have few examples, so their metrics vary a lot (the test set has only 17 Severe images).
- Most errors are one grade apart (for example Mild vs Moderate, Severe vs Moderate), but some Proliferative cases are called Mild.
- The referral threshold was tuned on the validation split.

---

## Author

Rushabh Sanjay Borkar
