import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='numpy')
from typing import List, Union, Optional, Dict, Any
from indexify_extractor_sdk import Content, Extractor, Feature
from pydantic import BaseModel, Field
import os
import base64
from pdf2image import convert_from_path
import tempfile
import mimetypes
import json
import cv2
import numpy as np
import re
import google.generativeai as genai
from PIL import Image
import traceback
import datetime
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

SYSTEM_PROMPT = """You are a powerful information extractor. Extract structured information from a wide variety of 
tickets or receipts and give the output in JSON and Nested-JSON format. Consider parameters or key for JSON from the 
ticket or receipt itself and use Nested-JSON format for sub-headings."""

class GeminiExtractorConfig(BaseModel):
    model: Optional[str] = Field(default='gemini-1.5-flash-latest')
    api_key: Optional[str] = Field(default=None)
    system_prompt: str = Field(default=SYSTEM_PROMPT)
    user_prompt: Optional[str] = Field(default=None)

class GeminiExtractor(Extractor):
    name = "tensorlake/generic-receipt-extractor"
    description = "Extracts structured information from tickets or receipts using Google Gemini"
    system_dependencies = []
    input_mime_types = ["text/plain", "application/json", "application/pdf", "image/jpeg", "image/png"]

    def __init__(self):
        super(GeminiExtractor, self).__init__()
        self.configured = False

    def _configure_gemini(self, api_key):
        if not self.configured:
            genai.configure(api_key=api_key or os.environ["GEMINI_API_KEY"])
            self.configured = True

    def extract(self, content: Content, params: GeminiExtractorConfig) -> List[Union[Feature, Content]]:
        contents = []
        model_name = params.model
        key = params.api_key
        prompt = params.system_prompt
        query = params.user_prompt

        self._configure_gemini(key)

        def parse_and_wrap(raw):
            try:
                parsed = self.clean_and_parse_json(raw)
                return json.dumps(parsed, indent=2)
            except Exception as e:
                tb = traceback.format_exc()
                return json.dumps({"error": str(e), "traceback": tb}, indent=2)

        if content.content_type == "application/pdf":
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(content.data)
                file_path = temp_file.name
                images = convert_from_path(file_path, dpi=200)
                if images:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as img_file:
                        images[0].save(img_file.name, 'JPEG')
                        response = self._process_image(img_file.name, model_name, prompt, query)
                        contents.append(Content.from_text(parse_and_wrap(response)))
                        os.unlink(img_file.name)
                else:
                    contents.append(Content.from_text(json.dumps({"error": "No pages in PDF"}, indent=2)))
                os.unlink(file_path)

        elif content.content_type in ["image/jpeg", "image/png"]:
            suffix = mimetypes.guess_extension(content.content_type)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as img_file:
                img_file.write(content.data)
                response = self._process_image(img_file.name, model_name, prompt, query)
                contents.append(Content.from_text(parse_and_wrap(response)))
                os.unlink(img_file.name)

        else:
            text = content.data.decode("utf-8")
            query = query or text
            response = self._process_text(model_name, prompt, query)
            contents.append(Content.from_text(parse_and_wrap(response)))

        return contents

    def clean_and_parse_json(self, raw_response: Union[str, dict]) -> dict:
        if isinstance(raw_response, dict):
            return raw_response
        raw = re.sub(r'^```json|```$', '', raw_response.strip(), flags=re.IGNORECASE)
        raw = re.sub(r',\s*([}\]])', r'\1', raw)
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            raw = match.group(0)
        if raw.count('{') > raw.count('}'):
            raw += '}' * (raw.count('{') - raw.count('}'))
        return json.loads(raw)

    def _process_image(self, image_path, model_name, prompt, query):
        try:
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(gray)
            processed = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                              cv2.THRESH_BINARY, 11, 2)
            processed_path = image_path.replace('.jpg', '_processed.jpg')
            cv2.imwrite(processed_path, processed)
            img_pil = Image.open(processed_path)
            model = genai.GenerativeModel(model_name)
            response = model.generate_content([prompt + " " + (query or ""), img_pil],
                generation_config=genai.types.GenerationConfig(response_mime_type="application/json"))
            return response.text if isinstance(response.text, str) else response.text
        except Exception as e:
            return json.dumps({"error": str(e), "traceback": traceback.format_exc()})

    def _process_text(self, model_name, prompt, query):
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content([prompt, query],
                generation_config=genai.types.GenerationConfig(response_mime_type="application/json"))
            return response.text if isinstance(response.text, str) else response.text
        except Exception as e:
            return json.dumps({"error": str(e), "traceback": traceback.format_exc()})

    def sample_input(self) -> Content:
        return Content.from_text("Sample receipt data for testing")

if __name__ == "__main__":
    with open("/mnt/d/Projects/travel_policy/TTB962566465.pdf", "rb") as f:
        pdf_data = Content(content_type="application/pdf", data=f.read())

    config = GeminiExtractorConfig(
        system_prompt=SYSTEM_PROMPT,
        model="gemini-1.5-flash-latest",
        api_key="AIzaSyByxxBKWE3eiM0fT_j0ZPVXP0KP7qPgz6o"
    )

    extractor = GeminiExtractor()
    results = extractor.extract(pdf_data, params=config)
    if results:
        print("\nExtraction Results:")
        print(results[0].data.decode('utf-8'))