
import streamlit as st
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

category_model = joblib.load(MODEL_DIR / "category_model.pkl")
priority_model = joblib.load(MODEL_DIR / "priority_model.pkl")

st.set_page_config(
    page_title="Support Ticket Classifier",
    page_icon="🎫",
    layout="centered"
)

st.title("🎫 Support Ticket Classification")
st.write("Automatically classify and prioritize customer support tickets.")

st.subheader("Enter Your Support Ticket")

ticket_text = st.text_area(
    "Describe your issue:",
    placeholder="Example: I cannot access my account..."
)

if st.button("Predict Ticket"):
    if ticket_text.strip():
        category = category_model.predict([ticket_text])[0]
        priority = priority_model.predict([ticket_text])[0]

        st.success("Ticket successfully analyzed!")

        st.subheader("Prediction Results")
        st.write("**Ticket Category:**", category)
        st.write("**Ticket Priority:**", priority)
    else:
        st.warning("Please enter a support ticket.")

st.caption("Future Interns - Machine Learning Task 2 (2026)")

