import pandas as pd
import json

# Load CSV
df = pd.read_csv("category_parameter_status_prediction_csv.csv")

# Clean column names (removes extra spaces)
df.columns = df.columns.str.strip()

# Required columns
required_columns = [
    "Image",
    "Predicted_Category",
    "Category_Confidence",
    "Predicted_Parameter",
    "Parameter_Confidence",
    "Predicted_Rating",
    "Rating_Confidence",
    "Ranking_Score"
]

# Check if all columns exist
missing = [col for col in required_columns if col not in df.columns]
if missing:
    raise Exception(f"❌ Missing columns: {missing}")

# Drop rows where Image is missing
df = df.dropna(subset=["Image"])

# Convert to JSON structure
data = []
for i, row in df.iterrows():
    data.append({
        "id": i + 1,
        "url": str(row["Image"]),
        "category": str(row["Predicted_Category"]),
        "category_confidence": float(row["Category_Confidence"]),
        "parameter": str(row["Predicted_Parameter"]),
        "parameter_confidence": float(row["Parameter_Confidence"]),
        "rating": str(row["Predicted_Rating"]),
        "rating_confidence": float(row["Rating_Confidence"]),
        "ranking_score": float(row["Ranking_Score"])
    })

# Save JSON
with open("images2.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

print(f"✅ JSON created with {len(data)} records")