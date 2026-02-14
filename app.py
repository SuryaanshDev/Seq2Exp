import streamlit as st
from scripts.inference import load_model, predict_expression

st.set_page_config(page_title="DNA → Expression Predictor")

st.title("🧬 Promoter → Gene Expression Predictor")
st.write("Mini-Basenji model trained on GTEx Whole Blood")

@st.cache_resource
def get_model():
    return load_model("results/minibasenji_model.pt")

model = get_model()

dna_input = st.text_area(
    "Enter promoter DNA sequence (2000 bp recommended)",
    height=150
)

if st.button("Predict Expression"):
    if len(dna_input) < 50:
        st.error("Sequence too short")
    else:
        pred = predict_expression(model, dna_input)
        st.success(f"Predicted expression (normalized): {pred:.3f}")
