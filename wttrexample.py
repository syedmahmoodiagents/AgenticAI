import requests

url = "https://wttr.in/london?format=j1"
    
response = requests.get(url, timeout=15)

# print(response.json())

data = response.json()
print(data["current_condition"][0]["temp_C"])

