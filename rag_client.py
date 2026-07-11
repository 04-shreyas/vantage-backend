import os
import requests
from dotenv import load_dotenv

load_dotenv()

BACKEND_API_SECRET = os.getenv("BACKEND_API_SECRET")
SEARCH_EDGE_FUNCTION_URL = os.getenv("SEARCH_EDGE_FUNCTION_URL")
SAVE_CHAT_EDGE_FUNCTION_URL = os.getenv("SAVE_CHAT_EDGE_FUNCTION_URL")


def search_report_chunks(report_id: str, query_embedding: list, query_text: str, match_count: int = 5) -> list:
    response = requests.post(
        SEARCH_EDGE_FUNCTION_URL,
        json={
            "report_id": report_id,
            "query_embedding": query_embedding,
            "query_text": query_text,
            "match_count": match_count
        },
        headers={"x-backend-secret": BACKEND_API_SECRET}
    )
    response.raise_for_status()
    data = response.json()

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("chunks", "results", "data"):
            if key in data and isinstance(data[key], list):
                return data[key]

    print(f"[search_report_chunks] Unexpected response shape: {data}")
    return []


def save_chat_message(report_id: str, role: str, content: str):
    requests.post(
        SAVE_CHAT_EDGE_FUNCTION_URL,
        json={"report_id": report_id, "role": role, "content": content},
        headers={"x-backend-secret": BACKEND_API_SECRET}
    )