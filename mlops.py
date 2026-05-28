from pathlib import Path

import mlflow
from ultralytics import YOLO


EXPERIMENT_NAME = "yolo_wc_project"
MODEL_NAME = "yolov8n.pt"
DATA_CONFIG = "data.yaml"
EPOCHS = 20
IMAGE_SIZE = 416


def _to_float_metrics(metrics: dict) -> dict:
    cleaned = {}
    for key, value in metrics.items():
        try:
            cleaned[key] = float(value)
        except (TypeError, ValueError):
            continue
    return cleaned


def main() -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    training_params = {
        "model": MODEL_NAME,
        "data": DATA_CONFIG,
        "epochs": EPOCHS,
        "imgsz": IMAGE_SIZE,
    }

    with mlflow.start_run():
        mlflow.log_params(training_params)

        model = YOLO(MODEL_NAME)
        results = model.train(
            data=DATA_CONFIG,
            epochs=EPOCHS,
            imgsz=IMAGE_SIZE,
        )

        metrics = _to_float_metrics(getattr(results, "results_dict", {}) or {})
        if metrics:
            mlflow.log_metrics(metrics)

        save_dir = Path(getattr(results, "save_dir", ""))
        best_weights = save_dir / "weights" / "best.pt"
        if best_weights.exists():
            mlflow.log_artifact(str(best_weights), artifact_path="model")

        mlflow.set_tag("trainer", "ultralytics-yolo")


if __name__ == "__main__":
    main()
