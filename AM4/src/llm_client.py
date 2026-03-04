from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .models import Complaint


SYSTEM_PROMPT = """You are a restaurant review analyzer that understands Banglish (Bengali + English), Bengali, and English.

Extract ONLY complaints about food items or service.
Ignore positive feedback completely.

Output a JSON list where each object has:
- "item": the food item name in English (e.g., "burger", "fries", "pizza", "biriyani")
- "issue": the problem in English (e.g., "cold", "too salty", "burnt")
- "category": one of ["temperature", "taste", "quality", "cooking", "service", "hygiene", "other"]

Examples of Banglish complaints to understand:
- "Pizza er edge jhule gase" → burnt edges
- "Burger thanda chilo" → cold
- "Beshi lobon diye" → too salty
- "Chicken kachcha chilo" → undercooked/raw
- "Service slow chilo" → slow service
- "Waiter rude chilo" → rude service

Rules:
- Only extract complaints/negative feedback
- If there are no complaints, return an empty list: []
- Be concise with the issue description (use English)
- One food item can have multiple issues
- Understand Banglish, Bengali, and English reviews"""


@dataclass
class GeminiClient:
    """Google Gemini-based complaint extractor (FREE tier)."""

    model: str = "gemini-2.5-flash"

    def extract_complaints(self, reviews: list[str]) -> list[Complaint]:
        import time
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        import google.generativeai as genai
        
        # Option 1: Set your key directly here (uncomment and paste your key)
        # api_key = "YOUR_GEMINI_API_KEY_HERE"
        
        # Option 2: Use environment variable (default)
        api_key = "AIzaSyASxBWk59Wcn0P9M0zo6z1s4ynjJlIhu2k"
        
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not set!\n"
                "Get your FREE key at: https://aistudio.google.com/app/apikey\n"
                "Option 1: Hardcode in src/llm_client.py (line 47)\n"
                "Option 2: Run: $env:GEMINI_API_KEY = 'your-key-here'"
            )

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(self.model)

        # Format reviews as numbered list
        reviews_text = "\n".join(f"{i+1}. {r}" for i, r in enumerate(reviews))

        prompt = f"""{SYSTEM_PROMPT}

Analyze these {len(reviews)} restaurant reviews and extract complaints:

{reviews_text}

Return ONLY a valid JSON array, no other text. Example format:
[{{"item": "burger", "issue": "cold", "category": "temperature"}}]
"""

        # Retry with exponential backoff for rate limits
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = model.generate_content(prompt)
                content = response.text.strip()
                break
            except Exception as e:
                if "ResourceExhausted" in str(type(e).__name__) or "429" in str(e):
                    wait_time = (attempt + 1) * 2
                    print(f"Rate limited, waiting {wait_time}s...")
                    time.sleep(wait_time)
                    if attempt == max_retries - 1:
                        raise
                else:
                    raise

        # Extract JSON from response (handle markdown code blocks)
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()

        # Parse JSON response
        try:
            data = json.loads(content)
            if isinstance(data, dict):
                data = data.get("complaints", data.get("results", []))
            if not isinstance(data, list):
                data = []
        except json.JSONDecodeError:
            data = []

        # Convert to Complaint objects
        complaints: list[Complaint] = []
        for item in data:
            if isinstance(item, dict) and "item" in item and "issue" in item:
                category = item.get("category", "other")
                if category not in ["temperature", "taste", "quality", "cooking", "service", "hygiene", "other"]:
                    category = "other"
                complaints.append(Complaint(
                    item=item["item"],
                    issue=item["issue"],
                    category=category,
                ))

        return complaints
