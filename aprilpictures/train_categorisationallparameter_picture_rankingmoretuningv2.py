import os
import pandas as pd
from ultralytics import YOLO

# =====================================================
# CONFIG
# =====================================================

BASE_PATH = "D:/category_data_april/train"

EXCEL_PATH = r"D:/pictures_ai_sample2 - Copy/aprilpictures/parameter_run_categorisation.xlsx"

RUNS_DIR = r"D:/top_accuracy_training/runs/classify"

# =====================================================
# LOAD PARAMETERS
# =====================================================

df = pd.read_excel(EXCEL_PATH)

valid_parameters = (
    df[df["run"].str.lower() == "yes"]["parameters"]
    .dropna()
    .tolist()
)

print("\nParameters to train:")
print(valid_parameters)

# =====================================================
# TRAIN LOOP
# =====================================================

for parameter in valid_parameters:

    dataset_path = os.path.join(BASE_PATH, parameter)

    # Skip if folder missing
    if not os.path.isdir(dataset_path):

        print(f"\n❌ Folder not found:")
        print(dataset_path)

        continue

    # Check train/val folders
    train_dir = os.path.join(dataset_path, "train")
    val_dir   = os.path.join(dataset_path, "val")

    if not os.path.isdir(train_dir):

        print(f"\n❌ Missing train folder:")
        print(train_dir)

        continue

    if not os.path.isdir(val_dir):

        print(f"\n❌ Missing val folder:")
        print(val_dir)

        continue

    print("\n" + "=" * 60)
    print(f"Training model for: {parameter}")

    # =================================================
    # LOAD MODEL
    # =================================================

    model_path = os.path.join(
        RUNS_DIR,
        f"{parameter}_model",
        "weights",
        "best.pt"
    )

    if os.path.exists(model_path):

        print(f"Loading existing model:")
        print(model_path)

        model = YOLO(model_path)

    else:

        print("Using base classification model")

        model = YOLO("yolov8s-cls.pt")

    # =================================================
    # TRAIN
    # =================================================

    try:

        model.train(

            data=dataset_path,

            epochs=20,
            imgsz=416,
            batch=32,

            device="cpu",

            name=f"{parameter}_model",

            workers=4,
            cache=True,

            degrees=2,
            translate=0.05,
            scale=0.3,
            fliplr=0.5,

            lr0=0.002,
            lrf=0.01,

            patience=10,
            cos_lr=True,

            amp=False,
            exist_ok=True
        )

        print(f"✅ Completed: {parameter}")

    except Exception as e:

        print(f"\n❌ Training failed for: {parameter}")
        print(e)