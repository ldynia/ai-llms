import json
import os
import urllib.request

from rich import print


# Prepare request
data = json.dumps({
    "model": "gemma3:1b",
    "messages": [{"role": "user", "content": "Hi! How's life?"}]
}).encode("utf-8")

# Post request (Ollama, local)
req = urllib.request.Request(
    url="http://localhost:11434/v1/chat/completions",
    data=data,
    headers={"Content-Type": "application/json"}
)

data = json.dumps({
    "model": "google/gemma-4-31b-it",
    "messages": [{"role": "user", "content": "Hi! How's life?"}]
}).encode("utf-8")

req = urllib.request.Request(
    url="https://openrouter.ai/api/v1/chat/completions",
    data=data,
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
    },
)

# Parse response
with urllib.request.urlopen(req) as response:
    result = json.loads(response.read())
    print(result)
