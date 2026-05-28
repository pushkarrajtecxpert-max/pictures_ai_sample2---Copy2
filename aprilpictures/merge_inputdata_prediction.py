import pandas as pd

#pred_df = pd.read_csv("final_ranking_output.csv")
#pred_df= pd.read_csv("image_ranking_output 25 2.csv")
pred_df= pd.read_csv("D:/pictures_ai_sample2 - Copy/aprilpictures/output/final_ranking_with_category_12_5.csv")
master_df = pd.read_csv("ALL MERGE DATA FROM 11 FEB TO 24 FEBCSV.csv")
#category_parameter_mapping_df = pd.read_csv("category_parameter_mapping_csv.csv")

#merged_df = pd.merge(
#    pred_df,
#    master_df,
#    left_on="Image",
#    right_on="Files_Name",
#    how="left"   # keeps all predictions
#)

#merged_df.to_csv("merged_category_parameter_status23_3.csv", index=False)


merged_df = pd.merge(
    master_df,
    pred_df,
    left_on="Files_Name",
    right_on="Image",
    how="left"   # keeps all predictions
)

#merged_df1 = pd.merge(
#    merged_df,
#    category_parameter_mapping_df,
#    left_on="Parameter_Name",
#    right_on="parameter",
#    how="left"   # keeps all predictions
#)



merged_df.to_csv("D:/pictures_ai_sample2 - Copy/aprilpictures/output/merged_category_parameter_status4_5_1.csv", index=False)
