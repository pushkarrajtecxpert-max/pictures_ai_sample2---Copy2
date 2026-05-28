import os
from ultralytics import YOLO
# running 9-3 
#base_path = "D:/pictures_ai_sample2/download_sample_images_ok2"
base_path = "D:/pictures_ai_sample2/download_sample_images_ok"
for parameter in os.listdir(base_path):
    dataset_path = os.path.join(base_path, parameter)

    if os.path.isdir(dataset_path):
        print(f"Training model for: {parameter}")

        model = YOLO("yolov8s-cls.pt")

        model.train(
            data=dataset_path,
            epochs=30,
            imgsz=224,
            batch=32,
            device="cpu",
            name=f"{parameter}_model",
            degrees=10,
            scale=0.5,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.2,
            exist_ok=True
        )