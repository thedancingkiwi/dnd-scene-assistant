import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from schemas import PromptSchema

load_dotenv()
model = "gemini-flash-latest"

system_prompt = (
    "You are a multimodal scene router. Given a user's scene description, "
    "produce a single-scene plan containing a detailed visual prompt "
    "for image generation and a distinct environmental sound-effects prompt "
    "for audio synthesis."
)

def router(narrative: str, model: str = model, api_key: str | None = None,) -> PromptSchema:
    cleaned = narrative.strip()

    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=resolved_key)
    response = client.models.generate_content(
        model=model,
        contents=cleaned,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=PromptSchema,
        ),
    )

    if response.parsed is None:
        raise RuntimeError("Model response did not parse into PromptSchema.")
    return response.parsed