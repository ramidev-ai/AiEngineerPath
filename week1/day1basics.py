import httpx
import json

def call_ollama(prompt: str, model: str = "llama3.1") -> dict:
    """Call Ollama and return the response as a dict."""
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": prompt}
            ]
        }
    response = httpx.post(url, json=payload, timeout=30.0)
    response.raise_for_status()  # Blow up on 4xx/5xx
    data = response.json()
    return data

def get_content(data: dict) -> str:
    """Extract the assistant's text from an OpenAI-style response."""
    return data["choices"][0]["message"]["content"]

if __name__ == "__main__":
    result = call_ollama("What is the capital of the Philippines? Answer in one word.")
    print(json.dumps(result, indent=2))
    print(f"\nResponse: {get_content(result)}") 
