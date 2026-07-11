import requests

response = requests.post(
    "http://localhost:8000/generate-report",
    json={
        "report_id": "b02bcd34-259d-4270-a40f-e83cc0fb9d8d",
        "subject_name": "Google",
        "lens": "job_seeker"
    }
)

print(response.status_code)
print(response.json())