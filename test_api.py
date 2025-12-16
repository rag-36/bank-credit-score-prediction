import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "features": [30, 50000, 3500, 12, 2000, 0.35, 400, 1500, 1, 0, 1, 0]
}

response = requests.post(url, json=data)
print("Status code:", response.status_code)
print("Response:", response.json())
