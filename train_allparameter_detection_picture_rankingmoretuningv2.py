import os
import pandas as pd
from ultralytics import YOLO

# Paths
base_path = "D:/SARE_Finetune_Data/train"
excel_path = "D:/pictures_ai_sample2 - Copy/parameter_run.xlsx"
output_base = "D:/pictures_ai_sample2 - Copy/runs_detect"

# Load Excel
df = pd.read_excel(excel_path)
valid_parameters = df[df["run"].str.lower() == "yes"]["parameters"].tolist()

print("Parameters to train:", valid_parameters)

for parameter in valid_parameters:
    dataset_path = os.path.join(base_path, parameter)
    data_yaml = os.path.join(dataset_path, "data.yaml")

    # Check dataset
    if not os.path.exists(data_yaml):
        print(f"⚠️ Skipping {parameter} (data.yaml not found)")
        continue

    print(f"\n🚀 Training detection model for: {parameter}")

    # Detection model path (updated)
    model_path = os.path.join(
        output_base,
        f"{parameter}_model",
        "weights",
        "best.pt"
    )

    # Load model
    if os.path.exists(model_path):
        print(f"Loading existing model: {model_path}")
        model = YOLO(model_path)
    else:
        print("No existing model found, using base detection model")
        model = YOLO("yolov8s.pt")  # ✅ detection model

    # Train detection model
    model.train(
        data=data_yaml,          # ✅ MUST be data.yaml
        epochs=30,
        imgsz=640,              # detection prefers higher resolution
        batch=16,               # adjust based on RAM
        device="cpu",

        project=output_base,
        name=f"{parameter}_model",

        workers=4,
        cache=True,

        # Augmentations (better for detection)
        degrees=5,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,             # detection benefits from this
        mixup=0.1,

        # Training tuning
        lr0=0.001,
        lrf=0.01,
        patience=15,
        cos_lr=True,

        amp=False,
        exist_ok=True
    )

    print(f"✅ Finished training for {parameter}")