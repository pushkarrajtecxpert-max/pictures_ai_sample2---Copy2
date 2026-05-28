import pandas as pd

merged_df = pd.read_csv("category_parameter_status_prediction_csv.csv")
print(merged_df.head())
# Parameter Accuracy
# -------------------------------
parameter_accuracy = (
    (merged_df["Parameter_Name"] == merged_df["Predicted_Rank"]).sum()
    / len(merged_df)
)

print("Parameter Accuracy:", round(parameter_accuracy * 100, 2), "%")

# -------------------------------
# Rating Accuracy
# -------------------------------
#rating_accuracy = (
#    (merged_df["Rating_Name"] == merged_df["Predicted_Rating"]).sum()
#    / len(merged_df)
#)

#print("Rating Accuracy:", round(rating_accuracy * 100, 2), "%")