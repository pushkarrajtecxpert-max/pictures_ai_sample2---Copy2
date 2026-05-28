from ultralytics import YOLO

# Load pretrained classification model
model = YOLO("yolov8n-cls.pt")


model.train(
    data="D:/categories_data",
    epochs=20,
    imgsz=640,
    batch=16,
    device="cpu",
    name="all_categories_new",

    degrees=5,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,

    lr0=0.001,
    lrf=0.01,
    patience=20,
    cos_lr=True,
    exist_ok=True
)