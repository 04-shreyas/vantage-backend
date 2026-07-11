import os
from dotenv import load_dotenv
from groq import Groq
from google import genai
import time 

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

GROQ_SAFE_TOKEN_LIMIT = 6000


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def generate(user_prompt: str, system_prompt: str = "") -> str:
    """
    Routes to Groq for requests under a safe size threshold. Larger
    requests skip straight to Gemini rather than wasting a failed attempt.
    Any unexpected Groq failure also falls back to Gemini.
    """
    estimated_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)

    if estimated_tokens <= GROQ_SAFE_TOKEN_LIMIT:
        try:
            response = groq_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[llm_client] Groq failed ({e}), falling back to Gemini.")
    else:
        print(f"[llm_client] Request (~{estimated_tokens} tokens) exceeds Groq's safe limit, routing directly to Gemini.")

    full_prompt = f"{system_prompt}\n\n{user_prompt}"

    for attempt in range(2):
        try:
            response = gemini_client.models.generate_content(
                model="gemini-3.5-flash",
                contents=full_prompt
            )
            return response.text
        except Exception as e:
            if attempt == 0:
                print(f"[llm_client] Gemini failed ({e}), retrying once after a short pause...")
                time.sleep(3)
            else:
                print(f"[llm_client] Gemini failed again, giving up: {e}")
                raise