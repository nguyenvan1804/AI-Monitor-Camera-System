import time
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError
from PIL import Image
from io import BytesIO
import os 

class ChatbotAnalyzer:
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash-lite"):
        """Khởi tạo client và model."""
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

        self.safety_settings = [
            types.SafetySetting(
                category="HARM_CATEGORY_DANGEROUS_CONTENT",
                threshold="BLOCK_ONLY_HIGH",
            )
        ]

        self.system_instructions = """
            You are an intelligent assistant that can summarize human posture and actions.
            Based on an input image {im} of a person detected as 'lying' and the timestamp of the frame, generate a short and natural summary 
            of **whether the person's posture is related to a fall or not**.
            Keep the **Vietnamese** response short (**only 1 sentence of notification type**) and objective. Do not include any code or JSON.
        """

    def build_rag_prompt(self, question: str, idVideo: str, summary_records: list):
        summaries_text = "\n".join(
            [f"- {r.get('timestamp', 'unknown')}: {r.get('summary', '')}" for r in summary_records]
        )

        return f"""
            You are an expert in analyzing and answering questions about human behavior and posture, based on data retrieved from the database (MongoDB).
            ## RAG DATA RETRIEVED (idVideo: {idVideo}):
            {summaries_text}

            ## REQUIREMENTS:
            1. **Read and analyze the user's question carefully:"{question}".**
            2. **Use knowledge of timestamps and summaries to answer.**
            3. For timestamps 1s apart, do not list them all, list them in intervals.
            For example:
            - 2025-12-07 14:58:33.00s: the person fell
            - 2025-12-07 14:58:34.00s: the person fell
            - 2025-12-07 14:58:35.00s: the person fell
            => The person fell from 2025-12-07 14:58:33.00s to 2025-12-07 14:58:35.00s
            4. If the summary is not enough information → please reply that you can provide some more information.
            5. Do not make up information outside the data.
            6. The answer must be short, clear and to the point.

            ## Output:
            **Returns answers in English, user-friendly language, maximum 4 sentences.**
            """
    
    def build_outside_prompt(self, question: str):
        return f"""
            You are a safety assistant who gives **general instructions on handling accidents and dangerous situations**.

            ## INPUT:
            User question: "{question}"

            ## REQUIRED ANSWER:
            1. Only give **general instructions**, **no medical diagnosis**, no non-existent facts.
            2. Provide basic safety advice (e.g., call an ambulance, contact a hospital, stay safe, first aid).
            3. "Lang Chau Bac village, Nam Phuoc commune, Da Nang city." This is my home address, for hospital contact answers.
            4. Always answer in **English**, neutral writing style.

            ## DUTIES:
            Answer user questions based on safety knowledge, first aid, and accident response. Maximum 3 most important questions.
        """