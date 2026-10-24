
from pathlib import Path

import mlflow

PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT = PROJECT_DIR / "best_retinopathy_resnet18.pth"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("diabetic-retinopathy-resnet18")

if not CHECKPOINT.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

# Results reported for your current best checkpoint.
validation_metrics = {
    "accuracy": 0.8379,
    "macro_recall": 0.7207,
    "macro_f1": 0.7234,
    "qwk": 0.9176,
}

with mlflow.start_run(run_name="resnet18-best-checkpoint"):
    mlflow.log_params({
        "architecture": "ResNet18",
        "num_classes": 5,
        "image_size": 320,
        "dropout": 0.3,
        "normalization": "ImageNet",
        "checkpoint": CHECKPOINT.name,
    })

    mlflow.log_metrics(validation_metrics)

    mlflow.set_tags({
        "dataset": "Diabetic Retinopathy",
        "stage": "validation",
        "purpose": "educational prototype",
    })

    mlflow.log_artifact(
        str(CHECKPOINT),
        artifact_path="checkpoints",
    )

    print("MLflow run ID:", mlflow.active_run().info.run_id)

print("Metrics and checkpoint logged successfully.")
