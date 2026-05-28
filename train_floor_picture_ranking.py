from ultralytics import YOLO

# Load pretrained classification model
model = YOLO("yolov8n-cls.pt")

# Train
model.train(
    data="D:\\pictures_ai_sample2 - Copy\\downloaded_images",
    epochs=30,
    imgsz=224,
    batch=16,
    device="cpu",
    name="all_parameter_new",
    exist_ok=True
)