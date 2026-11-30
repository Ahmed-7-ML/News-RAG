from src.config.config import get_settings
from groq import Groq

class LLMError(RuntimeError):
    pass

def generate(prompt: str) -> str:
    s = get_settings()
    key = s.groq_api_key.get_secret_value()
    if not key:
        raise LLMError("GROQ_API_KEY is not set (put it in .env or in Streamlit secrets).")

    try:
        response = Groq(api_key=key).chat.completions.create(
            model=s.llm_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=s.llm_max_tokens,
        )
    except Exception as e:
        raise LLMError(f"Groq call failed: {e}") from e
    return response.choices[0].message.content
