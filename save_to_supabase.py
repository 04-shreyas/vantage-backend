import os
import requests
from dotenv import load_dotenv

load_dotenv()

EDGE_FUNCTION_URL = os.getenv("SAVE_REPORT_EDGE_FUNCTION_URL")
BACKEND_API_SECRET = os.getenv("BACKEND_API_SECRET")

def mark_report_failed(report_id: str):
    try:
        requests.post(
            os.getenv("UPDATE_STATUS_EDGE_FUNCTION_URL"),
            json={"report_id": report_id, "status": "failed"},
            headers={"x-backend-secret": os.getenv("BACKEND_API_SECRET")}
        )
    except Exception as e:
        print(f"[mark_report_failed] Could not even mark report as failed: {e}")

def save_report_results(report_id: str, state: dict):
    verdict = state.get("verdict", {})

    payload = {
        "report_id": report_id,
        "summary": verdict.get("summary", ""),
        "chunks": [
            {
                "text": c["text"],
                "source_url": c.get("source_url", ""),
                "category": c.get("category", "general"),
                "embedding": c.get("embedding")
            }
            for c in state.get("chunks", [])
        ],
        "claims": [
            {
                "text": c["text"],
                "confidence": c["confidence"],
                "source_count": c.get("source_count", 1),
                "source_urls": c.get("source_urls", [])
            }
            for c in verdict.get("claims", [])
        ],
        
        "insights": [
            {"metric_name": i["metric_name"], "value": i["value"]}
            for i in state.get("insights", [])
        ]
    }

    response = requests.post(
        EDGE_FUNCTION_URL,
        json=payload,
        headers={"x-backend-secret": BACKEND_API_SECRET}
    )

    print(f"Status: {response.status_code}")
    print(response.json())