import os
from groq import Groq
from schemas import LLMResponse
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def call_llm(context, query):
    prompt = f"""
You are a strict JSON generator.

Return ONLY valid JSON in this format:

{{
  "answer": "...",
  "confidence": 0.0-1.0,
  "source": "..."
}}

Rules:
- Use ONLY the provided context
- If unsure, lower confidence
- No explanations outside JSON

Context:
{context}

Question:
{query}
"""

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",  # or whatever model you're using
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    raw_output = completion.choices[0].message.content

    # Validate JSON structure
    validated = LLMResponse.model_validate_json(raw_output)
    return validated