import os
import yaml

data = {"test": "working"}
print(yaml.dump(data))

base_path = "D:/SARE_Finetune_Data/train"

def create_data_yaml(parameter_path, parameter_name):
    yaml_path = os.path.join(parameter_path, "data.yaml")

    # Skip if already exists
    if os.path.exists(yaml_path):
        print(f"⏭️ Skipping {parameter_name} (data.yaml already exists)")
        return

    # Default structure assumptions
    train_path = "images/train"
    val_path = "images/val"

    # Auto-detect classes from labels (optional but useful)
    labels_train_path = os.path.join(parameter_path, "labels/train")

    class_ids = set()

    if os.path.exists(labels_train_path):
        for file in os.listdir(labels_train_path):
            if file.endswith(".txt"):
                with open(os.path.join(labels_train_path, file), "r") as f:
                    for line in f:
                        class_id = int(line.split()[0])
                        class_ids.add(class_id)

    if class_ids:
        nc = max(class_ids) + 1
        names = [f"class_{i}" for i in range(nc)]
    else:
        # fallback
        nc = 1
        names = [parameter_name]

    data = {
        "path": parameter_path,
        "train": train_path,
        "val": val_path,
        "nc": nc,
        "names": names
    }

    with open(yaml_path, "w") as f:
        yaml.dump(data, f, sort_keys=False)

    print(f"✅ Created data.yaml for {parameter_name}")


# Loop through all parameter folders
for parameter in os.listdir(base_path):
    parameter_path = os.path.join(base_path, parameter)

    if os.path.isdir(parameter_path):
        create_data_yaml(parameter_path, parameter)