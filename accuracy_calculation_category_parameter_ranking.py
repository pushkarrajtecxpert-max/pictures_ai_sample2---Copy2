import pandas as pd

merged_df = pd.read_csv("merged_category_parameter_status23_3_1.csv")
print(merged_df.head())
filtered_df = merged_df.dropna()
print(filtered_df.head())

#category accuracy

#import pandas as pd

#merged_df = pd.read_csv("merged_category_parameter_status23_3.csv")

# Optional: clean nulls first
#filtered_df = merged_df.dropna(subset=["WC_CategoryName", "Predicted_Category"])

# -------------------------------
# Category Accuracy
# -------------------------------
category_accuracy = (
    (filtered_df["categories"] == filtered_df["Predicted_Category"]).sum()
    / len(filtered_df)
)

print("Category Accuracy:", round(category_accuracy * 100, 2), "%")


# Parameter Accuracy
# -------------------------------
parameter_accuracy = (
    (filtered_df["Parameter_Name"] == filtered_df["Predicted_Parameter"]).sum()
    / len(filtered_df)
)

print("Parameter Accuracy:", round(parameter_accuracy * 100, 2), "%")


rating_accuracy = (
    (filtered_df["Rating_Name"] == filtered_df["Predicted_Rating"]).sum()
    / len(filtered_df)
)

print("Rating Accuracy:", round(rating_accuracy * 100, 2), "%")

status_accuracy = (
    (filtered_df["Status"] == filtered_df["status1"]).sum()
    / len(filtered_df)
)

print("Status Accuracy:", round(status_accuracy * 100, 2), "%")

# -------------------------------
# Rating Accuracy
# -------------------------------
#rating_accuracy = (
#    (merged_df["Rating_Name"] == merged_df["Predicted_Rating"]).sum()
#    / len(merged_df)
#)

#print("Rating Accuracy:", round(rating_accuracy * 100, 2), "%")

import pandas as pd

# Load data
df_category = pd.read_csv("merged_category_parameter_status23_3_1.csv")

# -------------------------------
# Clean data
# -------------------------------
df_category = df_category.dropna(subset=["categories", "Predicted_Category"])

# Normalize (important)
def normalize(x):
    return str(x).strip().lower().replace(" ", "_")

df_category["actual"] = df_category["categories"].apply(normalize)
df_category["pred"] = df_category["Predicted_Category"].apply(normalize)

# -------------------------------
# Category-wise Accuracy
# -------------------------------
category_accuracy_df = (
    df_category.groupby("actual")
    .apply(lambda x: (x["actual"] == x["pred"]).sum() / len(x))
    .reset_index(name="accuracy")
)

# Convert to %
category_accuracy_df["accuracy"] = category_accuracy_df["accuracy"] * 100

# Sort (best → worst)
category_accuracy_df = category_accuracy_df.sort_values(by="accuracy", ascending=False)

print(category_accuracy_df)


# Load data
df_parameter = pd.read_csv("merged_category_parameter_status23_3_1.csv")

# -------------------------------
# Clean data
# -------------------------------
df_parameter = df_parameter.dropna(subset=["Parameter_Name", "Predicted_Parameter"])

# Normalize (important)
def normalize(x):
    return str(x).strip().lower().replace(" ", "_")

df_parameter["actual_param"] = df_parameter["Parameter_Name"].apply(normalize)
df_parameter["pred_param"] = df_parameter["Predicted_Parameter"].apply(normalize)

# -------------------------------
# Parameter-wise Accuracy
# -------------------------------
param_accuracy_df = (
    df_parameter.groupby("actual_param")
    .apply(lambda x: (x["actual_param"] == x["pred_param"]).sum() / len(x))
    .reset_index(name="accuracy")
)

# Convert to %
param_accuracy_df["accuracy"] = param_accuracy_df["accuracy"] * 100

# Sort (best → worst)
param_accuracy_df = param_accuracy_df.sort_values(by="accuracy", ascending=False)

print(param_accuracy_df)



# Load data
df_status = pd.read_csv("merged_category_parameter_status23_3_1.csv")

# -------------------------------
# Clean data
# -------------------------------
df_status = df_status.dropna(subset=["Status", "status1"])

# Normalize (important)
def normalize(x):
    return str(x).strip().lower().replace(" ", "_")

df_status["actual_status"] = df_status["Status"].apply(normalize)
df_status["pred_status"] = df_status["status1"].apply(normalize)

# -------------------------------
# Status-wise Accuracy
# -------------------------------
status_accuracy_df = (
    df_status.groupby("actual_status")
    .apply(lambda x: (x["actual_status"] == x["pred_status"]).sum() / len(x))
    .reset_index(name="accuracy")
)

# Convert to %
status_accuracy_df["accuracy"] = status_accuracy_df["accuracy"] * 100

# Sort (best → worst)
status_accuracy_df = status_accuracy_df.sort_values(by="accuracy", ascending=False)

print(status_accuracy_df)