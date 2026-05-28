import os
import shutil
import pandas as pd

# ================= CONFIG =================
CSV_FILE = r"c:\Users\DELL\pictures_ai\AuditEvidenceReport_Jan_2026_Cycle2_New_csv.csv"
BASE_IMAGE_FOLDER = r"c:\Users\DELL\pictures_ai\sample_test_picture"
# ==========================================


def safe_folder_name(name):
    """Remove invalid characters from folder names."""
    return str(name).strip().replace("/", "_").replace("\\", "_")


def main():

    df = pd.read_csv(CSV_FILE)

    required_cols = [
        "Files_Name",
        "Files_Path",
        "Parameter_Name",
         "Rating_Name"
    ]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    for _, row in df.iterrows():

        file_name = row["Files_Name"]
        file_path = row["Files_Path"]
        rating = safe_folder_name(row["Rating_Name"])
        parameter = safe_folder_name(row["Parameter_Name"])

        # Source image path
        src_path = os.path.join(BASE_IMAGE_FOLDER,  file_name)

        if not os.path.exists(src_path):
            print(f"File not found: {src_path}")
            continue

        # Create destination folder
        dest_folder = os.path.join(BASE_IMAGE_FOLDER,  parameter, rating)
        os.makedirs(dest_folder, exist_ok=True)

        # Destination path
        dest_path = os.path.join(dest_folder, file_name)

        # Move file
        shutil.move(src_path, dest_path)

        print(f"Moved: {file_name}")

    print("Done organizing images.")


if __name__ == "__main__":
    main()