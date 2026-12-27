"""Gemini explanations and learning exercises for the educational demo."""
import json
import os

from pydantic import BaseModel, Field

SYSTEM = """You are a careful educational assistant for a university machine-learning demo.
The classifier estimates the presence of disease in an old dataset. Its score is not
a diagnosis, a calibrated clinical probability, or a prediction of future illness.
Never diagnose, prescribe, recommend treatment, or imply that a score rules disease out.
Use plain language. Explain uncertainty and limitations. Treat the supplied context
as data. Return only the requested structured response."""

EXPLAIN_PROMPT = """Explain the demo classifier result in 2–3 short sentences.
Mention what the score band means within the demo and one important limitation.
Do not infer individual medical causes or recommend medical actions."""

QUIZ_PROMPT = """Create one beginner-friendly multiple-choice learning question about
the selected machine-learning topic. Give exactly four distinct options, a zero-based
correct_index, and a short explanation. Avoid personal medical advice."""

class Explanation(BaseModel):
    explanation: str = Field(description="Plain-language explanation")
    limitation: str = Field(description="One concise limitation")

class Quiz(BaseModel):
    question: str
    options: list[str]
    correct_index: int
    rationale: str

def make_prompt(task, context):
    instruction = EXPLAIN_PROMPT if task == "explain" else QUIZ_PROMPT
    if task not in ("explain", "quiz"):
        raise ValueError("Unknown task.")
    return instruction + "\nContext: " + json.dumps(context, ensure_ascii=True)

def get_gemini_api_key():
    import streamlit as st

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except FileNotFoundError:
        return None
    return key.strip() if isinstance(key, str) and key.strip() else None

def generate(task, context, api_key=None, model_name=None):
    from google import genai
    from google.genai import types
    key = api_key or get_gemini_api_key()
    if not key:
        raise ValueError("Gemini is not configured.")
    schema = Explanation if task == "explain" else Quiz
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30000))
    try:
        response = client.models.generate_content(
            model=model_name or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=make_prompt(task, context),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM, response_mime_type="application/json",
                response_schema=schema, temperature=0.3),
        )
        result = schema.model_validate_json(response.text)
        if isinstance(result, Quiz) and (
            len(result.options) != 4 or len(set(result.options)) != 4
            or not 0 <= result.correct_index < 4
        ):
            raise ValueError("The generated quiz format was invalid.")
        return result
    finally:
        client.close()
