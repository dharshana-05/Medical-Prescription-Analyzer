import streamlit as st
import requests
import base64
import json

BACKEND_URL = "http://127.0.0.1:8000/analyze_prescription"

st.title("AI Prescription Verifier")
st.write("Upload a prescription image to verify and get suggestions.")

uploaded_file = st.file_uploader("Upload Prescription Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    file_base64 = base64.b64encode(file_bytes).decode("utf-8")

    if st.button("Analyze Prescription"):
        payload = {
            "file_name": uploaded_file.name,
            "file_data": file_base64
        }
        
        with st.spinner("Analyzing..."):
            try:
                response = requests.post(BACKEND_URL, json=payload)
                response.raise_for_status()
                result = response.json()
                
                st.subheader("Patient Data")
                st.json(result["patient_data"])
                
                st.subheader("Suggestions")
                st.json(result["suggestions"])
            except requests.exceptions.RequestException as e:
                st.error(f"Error: {e}")
