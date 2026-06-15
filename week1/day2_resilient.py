import httpx
import time
import random

def call_ollama_with_retry(
    prompt: str,
    model: str = "llama3.2",
    max_retries: int = 3,
    base_delay: float = 1.0,
    timeout: float = 30.0
) -> dict:
    """Call Ollama with retry and exponential backoff."""
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": prompt}
            ]
        }
    for attempt in range(max_retries + 1):
        try:
            start = time.perf_counter()
            response = httpx.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            elapsed = time.perf_counter() - start

            data = response.json()
            data["_latency_seconds"] = round(elapsed, 3)
            data["_attempt"] = attempt + 1
            return data

        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            print(f"Attempt {attempt + 1}: HTTP {status} — {e.response.text[:200]}")
            if status == 429:  # Rate limited — wait longer
                wait = base_delay * (2 ** attempt) + random.uniform(0, 1)
                print(f"Rate limited. Waiting {wait:.1f}s...")
                time.sleep(wait)
            elif status >= 500:  # Server error — retry
                wait = base_delay * (2 ** attempt)
                print(f"Server error. Waiting {wait:.1f}s...")
                time.sleep(wait)
            else:  # Client error (4xx except 429) — don't retry
                raise

        except (httpx.TimeoutException, httpx.ConnectError) as e:
            print(f"Attempt {attempt + 1}: {type(e).__name__} — {e}")
            if attempt < max_retries:
                wait = base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                print(f"Retrying in {wait:.1f}s...")
                time.sleep(wait)

    raise RuntimeError(f"Failed after {max_retries + 1} attempts")

def get_content(data: dict) -> str:
    """Extract the assistant's text from an OpenAI-style response."""
    return data["choices"][0]["message"]["content"]

if __name__ == "__main__":
    result = call_ollama_with_retry("Say hello.")
    print(f"Latency: {result['_latency_seconds']}s")
    print(f"Attempt: {result['_attempt']}")
    print(f"\nResponse: {get_content(result)}") 
