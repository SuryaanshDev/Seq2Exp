# 🧬 DNA Sequence → Gene Expression Predictor

Deep learning model to predict gene expression from promoter DNA sequences using GTEx Whole Blood data.

## 🚀 Features

- Mini-Basenji CNN architecture
- Dilated convolutions
- Reverse complement augmentation
- GTEx Whole Blood training
- Streamlit web app deployment
- GPU training support

## 📊 Model Performance

- Pearson r ≈ 0.31
- R² ≈ 0.09

## 🧠 Pipeline

DNA promoter (2kb)  
→ One-hot encoding  
→ Mini-Basenji CNN  
→ Expression prediction  

## 🌐 Run locally

```bash
pip install -r requirements.txt
streamlit run app.py