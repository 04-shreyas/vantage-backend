import requests

response = requests.post(
    "http://localhost:8000/chat",
    json={
        "report_id": "9f8219f0-ad2b-44c5-84c8-faf6002757ea",
        "question": "How many Google Software Engineer jobs are listed on Indeed"
    }
)

print(response.status_code)
print(response.json())