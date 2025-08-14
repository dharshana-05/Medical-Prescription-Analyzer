import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import base64
import json
import httpx
from PIL import Image
import io
import pytesseract

# Load environment variables
load_dotenv()

app = FastAPI(
    title="AI Medical Prescription Verification API",
    description="API for analyzing prescription images using OCR and a Hugging Face model."
)

class AnalyzeRequest(BaseModel):
    file_name: str
    file_data: str

class AnalyzeResponse(BaseModel):
    patient_data: Dict[str, str | int]
    suggestions: List[Dict[str, str]]

async def _call_huggingface_model(prompt: str, api_key: str) -> Dict:
    API_URL = "https://api-inference.huggingface.co/models/google/flan-t5-xxl"
    headers = {"Authorization": f"Bearer {api_key}"}

    payload = {
        "inputs": prompt,
        "options": {
            "wait_for_model": True,
        }
    }
    
    async with httpx.AsyncClient() as client:
        response = await client.post(API_URL, headers=headers, json=payload, timeout=60.0)
        response.raise_for_status()
        result_list = response.json()
        
        if result_list and isinstance(result_list, list) and result_list[0].get("generated_text"):
            return json.loads(result_list[0]["generated_text"])
        else:
            raise ValueError("Unexpected Hugging Face API response format.")

async def _process_prescription(file_data: str, api_key: str) -> Dict:
    try:
        image_bytes = base64.b64decode(file_data)
        image = Image.open(io.BytesIO(image_bytes))
        pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        extracted_text = pytesseract.image_to_string(image)
        
        llm_prompt = f"""
        You are an AI medical assistant. Analyze the following prescription text and extract the patient's data and drug information.
        For each drug, identify potential side effects and suggest a common alternative drug.

        Prescription text:
        {extracted_text}

        Provide the response as a valid JSON object with the following structure:
        {{
            "patient_data": {{
                "name": "string",
                "age": "string",
                "weight": "string"
            }},
            "suggestions": [
                {{
                    "drug_name": "string",
                    "side_effects": "string",
                    "alternative_drug": "string"
                }}
            ]
        }}
        """
        
        return await _call_huggingface_model(llm_prompt, api_key)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"message": "AI Prescription Verification API is running."}

@app.post("/analyze_prescription", response_model=AnalyzeResponse)
async def analyze_prescription(request: AnalyzeRequest):
    huggingface_api_key = os.getenv("HF_API_KEY")
    if not huggingface_api_key:
        raise HTTPException(status_code=500, detail="Hugging Face API key not configured.")
    llm_result = await _process_prescription(request.file_data, huggingface_api_key)
    return AnalyzeResponse(**llm_result)
