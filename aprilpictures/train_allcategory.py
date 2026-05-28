from ultralytics import YOLO

# Load pretrained classification model
model = YOLO("D:/top_accuracy_training_30_april/runs/classify/all_categories_new/weights/best.pt")


model.train(
    data="D:/category_data_april",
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