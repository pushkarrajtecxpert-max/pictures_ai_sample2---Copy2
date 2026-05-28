from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd

# ---------------------------
# 1. Load Gemma model
# ---------------------------
model_name = "google/gemma-2b-it"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16
)

# ---------------------------
# 2. Load CSV file
# ---------------------------
df = pd.read_csv("final_ranking_output1_4.csv")

# ---------------------------
# 3. Loop through each row
# ---------------------------
all_results = []

for idx, row in df.iterrows():

    image_name = row["Image"]
    parameter = row["Predicted_Parameter"]
    param_conf = row["Parameter_Confidence"]
    rating = row["Predicted_Rating"]
    rating_conf = row["Rating_Confidence"]

    print(f"\nProcessing: {image_name}")

    # ---------------------------
    # 4. Create prompt for Gemma
    # ---------------------------
    prompt = f"""
You are an audit assistant.

Explain the following inspection result in simple and professional language.

Image: {image_name}

Predicted Parameter: {parameter} (Confidence: {param_conf})
Predicted Rating: {rating} (Confidence: {rating_conf})

Instructions:
- Explain what the parameter means
- Interpret the confidence levels
- Explain the rating
- Give a final audit-style conclusion
"""

    # ---------------------------
    # 5. Generate explanation
    # ---------------------------
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=200
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("Explanation:")
    print(response)

    # Save result
    all_results.append({
        "Image": image_name,
        "Parameter": parameter,
        "Rating": rating,
        "Explanation": response
    })

# ---------------------------
# 6. Save all outputs
# ---------------------------
pd.DataFrame(all_results).to_csv("final_explanations_ranking_output1_4.csv", index=False)


