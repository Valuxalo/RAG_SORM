import requests
from rag_sorm.config import YANDEX_FOLDER_ID, YANDEX_API_KEY

URL = "https://ai.api.cloud.yandex.net/foundationModels/v1/completion"
URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
headers = {
    "Authorization": f"Api-Key {YANDEX_API_KEY}",
    "Content-Type": "application/json",
}

payload = {
    "modelUri": f"gpt://{YANDEX_FOLDER_ID}/yandexgpt/latest",
    "completionOptions": {
        "stream": False,
        "temperature": 0.1,
        "maxTokens": "1500",
    },
    "messages": [
        {
            "role": "user",
            "text": "Какая погода будет в СПБ завтра?",
        }
    ],
}

try:
    resp = requests.post(URL, headers=headers, json=payload)
    
    print(resp.status_code)
    print(resp.text)

except requests.exceptions.HTTPError as e:
    print(e.response.status_code)
    print(e.response.text)   # здесь будет конкретная причина

