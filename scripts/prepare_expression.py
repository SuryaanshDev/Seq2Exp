import pandas as pd
import numpy as np

expr_file = "../data/GTEx_Analysis_2022-06-06_v10_RNASeQCv2.4.2_gene_tpm_non_lcm.gct"
sample_file = "../data/GTEx_Analysis_v11_Annotations_SampleAttributesDS.txt"

print("Loading sample metadata...")
samples = pd.read_csv(sample_file, sep="\t", low_memory=False)

# Filter Whole Blood samples
blood_samples = samples[samples["SMTSD"] == "Whole Blood"]
blood_ids = blood_samples["SAMPID"].tolist()

print(f"Total Whole Blood entries in metadata: {len(blood_ids)}")

# ------------------------------------------------
# Step 1: Read only header of GCT file
# ------------------------------------------------
print("Reading header to identify columns...")
header = pd.read_csv(expr_file, sep="\t", skiprows=2, nrows=0)

# Identify matching columns
available_cols = [col for col in blood_ids if col in header.columns]

print(f"Matching Whole Blood columns in TPM matrix: {len(available_cols)}")

# ------------------------------------------------
# Step 2: Load only required columns
# ------------------------------------------------
cols_to_load = ["Name"] + available_cols

print("Loading only required columns (much faster)...")
expr = pd.read_csv(expr_file, sep="\t", skiprows=2, usecols=cols_to_load)

# Average TPM
expr["mean_tpm"] = expr[available_cols].mean(axis=1)

# Log transform
expr["log_expression"] = np.log10(expr["mean_tpm"] + 1)

final_expr = expr[["Name", "log_expression"]]
final_expr.columns = ["gene_id", "expression"]

# Remove zero-expression genes
final_expr = final_expr[final_expr["expression"] > 0]

output_path = "../data/whole_blood_expression.csv"
final_expr.to_csv(output_path, index=False)

print("Saved:", output_path)
print("Number of genes:", len(final_expr))