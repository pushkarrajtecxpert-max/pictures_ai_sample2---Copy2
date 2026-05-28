import os
import pandas as pd
from ultralytics import YOLO


base_path = "D:/aprilarrangedimages/train"
excel_path = "D:/pictures_ai_sample2 - Copy/aprilpictures/parameter_run.xlsx"

# Load Excel
df = pd.read_excel(excel_path)
valid_parameters = df[df["run"].str.lower() == "yes"]["parameters"].tolist()

print("Parameters to train:", valid_parameters)

import os
from ultralytics import YOLO

base_path = "D:/aprilarrangedimages/train"

for parameter in valid_parameters:
    dataset_path = os.path.join(base_path, parameter)

    if os.path.isdir(dataset_path):
        print(f"Training model for: {parameter}")

        # Load existing trained model
        model_path = f"D:/top_accuracy_training_30_april/runs/classify/{parameter}_model/weights/best.pt"

        if os.path.exists(model_path):
            print(f"Loading existing model: {model_path}")
            model = YOLO(model_path)
        else:
            print("No existing model found, using base model")
            model = YOLO("yolov8s-cls.pt")

        # Continue training

# training tuning for faster convergence and better performance on CPU
        model.train(
            data=dataset_path,
            epochs=20,              # ↓ reduce epochs (early convergence already visible)
            imgsz=416,              # ↓ smaller image = faster training
            batch=32,               # ↑ increase batch (if RAM allows)
            device="cpu",
            name=f"{parameter}_model",
            workers=4,              # ↑ parallel data loading (important for CPU)
            cache=True,             # cache images in RAM (big speed boost)

            # ↓ Reduce heavy augmentations
            degrees=2,
            translate=0.05,
            scale=0.3,
            fliplr=0.5,
            mosaic=0.5,             # ↓ was 1.0 (heavy)
            mixup=0.0,              # ❌ disable (slow + not always needed)

            # Training tuning
            lr0=0.002,              # slightly higher for faster convergence
            lrf=0.01,
            patience=10,            # ↓ stop early if no improvement
            cos_lr=True,

            amp=False,              # CPU → keep False (no benefit)
            exist_ok=True
        )
