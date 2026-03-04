import requests

url = "https://norene-unsweltering-unconventionally.ngrok-free.dev/generate"

response = requests.post(
    url,
    json={"prompt": "hello", "max_tokens": 50}
)

print(response.status_code)
print(response.json().get("response"))