import os
import pandas as pd
from ultralytics import YOLO


base_path = "D:/SARE_Finetune_Data/train"
excel_path = "D:/pictures_ai_sample2 - Copy/parameter_run.xlsx"

# Load Excel
df = pd.read_excel(excel_path)
#valid_parameters = df[df["run"].str.lower() == "yes"]["parameters"].tolist()
valid_parameters = "WC Cleanliness"
print("Parameters to train:", valid_parameters)

import os
from ultralytics import YOLO

base_path = "D:/SARE_Finetune_Data/train"

for parameter in valid_parameters:
    dataset_path = os.path.join(base_path, parameter)

    if os.path.isdir(dataset_path):
        print(f"Training model for: {parameter}")

        # Load existing trained model
        model_path = f"D:/pictures_ai/runs_24_3/classify/{parameter}_model/weights/best.pt"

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
            epochs=40,                # balanced (not too low, not too high)
            imgsz=416,                # keep detail for WC defects
            batch=16,                 # safer for CPU
            device="cpu",
            name="wc_balanced_model",

            workers=4,
            cache=True,

             # 🎯 Balanced augmentation
            degrees=5,
            translate=0.08,
            scale=0.3,
            fliplr=0.4,
            flipud=0.0,
            mosaic=0.5,
            mixup=0.05,               # small reintroduced

            # ⚙️ Training tuning
            lr0=0.0015,               # slightly lower (stable learning)
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            patience=12,
            cos_lr=True,

            amp=False,
            exist_ok=True
        )
