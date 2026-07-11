import requests

report_id = input("Enter a report_id you're about to submit via Lovable: ").strip()

response = requests.get(
    f"http://localhost:8000/generate-report/stream/{report_id}",
    stream=True
)

for line in response.iter_lines():
    if line:
        print(line.decode("utf-8"))