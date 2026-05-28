import os
import shutil
import random

src = "D:/SARE_Finetune_Data/train/Cleaning Materials"
dst = "D:/SARE_Finetune_Data/train/Cleaning Materialsval1"

ratio = 0.2  # 20%
random.seed(42)

for root, dirs, files in os.walk(src):
    # Filter image files
    images = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if len(images) == 0:
        continue

    sample_size = max(1, int(len(images) * ratio))
    sampled = random.sample(images, sample_size)

    # Create corresponding destination path
    relative_path = os.path.relpath(root, src)
    dst_folder = os.path.join(dst, relative_path)
    os.makedirs(dst_folder, exist_ok=True)

    # Copy sampled images
    for img in sampled:
        src_path = os.path.join(root, img)
        dst_path = os.path.join(dst_folder, img)
        shutil.copy(src_path, dst_path)

    print(f"{relative_path}: copied {sample_size} images")

print("✅ 20% sampling from all subfolders complete")