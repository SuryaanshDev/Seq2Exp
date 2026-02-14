import pandas as pd
import numpy as np
from pyfaidx import Fasta
from tqdm import tqdm

gtf_file = "../annotation/gencode.v49.primary_assembly.annotation.gtf"
genome_file = "../genome/hg38.fa"
expr_file = "../data/whole_blood_expression.csv"

PROMOTER_UP = 1000
PROMOTER_DOWN = 1000

print("Loading expression data...")
expr_df = pd.read_csv(expr_file)
expr_df["gene_id"] = expr_df["gene_id"].str.split(".").str[0]

print("Parsing GTF (streaming, memory efficient)...")

protein_genes = []

with open(gtf_file, "r") as f:
    for line in f:
        if line.startswith("#"):
            continue

        fields = line.strip().split("\t")

        if fields[2] != "gene":
            continue

        chrom = fields[0]
        start = int(fields[3])
        end = int(fields[4])
        strand = fields[6]
        attributes = fields[8]

        if 'gene_type "protein_coding"' not in attributes:
            continue

        gene_id = attributes.split('gene_id "')[1].split('"')[0]
        gene_id = gene_id.split(".")[0]

        tss = start if strand == "+" else end

        protein_genes.append({
            "gene_id": gene_id,
            "chrom": chrom,
            "strand": strand,
            "tss": tss
        })

genes_df = pd.DataFrame(protein_genes)

print("Protein-coding genes found:", len(genes_df))

# Merge with expression
merged = genes_df.merge(expr_df, on="gene_id")
print("Genes with expression data:", len(merged))

print("Loading genome...")
genome = Fasta(genome_file)

sequences = []
valid_rows = []

print("Extracting promoter sequences...")

for _, row in tqdm(merged.iterrows(), total=len(merged)):

    chrom = row["chrom"]
    tss = int(row["tss"])
    strand = row["strand"]

    start = max(0, tss - PROMOTER_UP)
    end = tss + PROMOTER_DOWN

    try:
        seq = genome[chrom][start:end].seq.upper()

        if strand == "-":
            complement = str.maketrans("ACGT", "TGCA")
            seq = seq.translate(complement)[::-1]

        if len(seq) == PROMOTER_UP + PROMOTER_DOWN:
            sequences.append(seq)
            valid_rows.append(row)

    except:
        continue

final_df = pd.DataFrame(valid_rows).reset_index(drop=True)
final_df["sequence"] = sequences

output_path = "../data/promoter_expression_dataset.csv"
final_df.to_csv(output_path, index=False)

print("Saved:", output_path)
print("Final dataset size:", len(final_df))
