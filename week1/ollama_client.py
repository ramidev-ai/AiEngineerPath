
from pydantic import BaseModel, Field, field_validator, ValidationError
import httpx
import time
import random
import asyncio
import json
import re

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

# ---- Async version ----
async def async_call(client: httpx.AsyncClient, prompt: str) -> dict:
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
            "model": "llama3.2",
            "messages": [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": prompt}
            ]
        }
    response = await client.post(url, json=payload, timeout=60.0)  # Note: awaits happen per read, not per call
    response.raise_for_status()
    return response.json()

async def run_async(prompts: list):
    start = time.perf_counter()
    async with httpx.AsyncClient() as client:
        tasks = [async_call(client, p) for p in prompts]
        results = await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - start
    for r in results:
        print(f"\nResponse: {get_content(r)}")
    return elapsed


class SentimentResult(BaseModel):
    sentiment: str
    confidence: float
    reasoning: str

    @field_validator("sentiment")
    @classmethod
    def validate_sentiment(cls, v: str) -> str:
        """Normalize and validate sentiment values."""
        v = v.lower().strip()
        allowed = {"positive", "negative", "neutral"}
        if v not in allowed:
            # Try to map common variations
            mapping = {
                "pos": "positive", "neg": "negative", "neu": "neutral",
                "good": "positive", "bad": "negative", "ok": "neutral",
                "mixed": "neutral", "great": "positive", "terrible": "negative",
            }
            v = mapping.get(v, v)
        if v not in allowed:
            raise ValueError(f"Sentiment must be one of {allowed}, got: {v}")
        return v

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        """Clamp confidence to [0, 1] instead of rejecting."""
        return max(0.0, min(1.0, v))

    @field_validator("reasoning")
    @classmethod
    def validate_reasoning(cls, v: str) -> str:
        """Ensure reasoning is non-empty and reasonable."""
        v = v.strip()
        if len(v) < 5:
            raise ValueError(f"Reasoning too short: {v}")
        return v


def extract_json_from_text(text: str) -> dict:
    """Try multiple strategies to extract JSON from LLM output."""
    # Strategy 1: Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Find JSON block in markdown
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 3: Find anything that looks like { ... }
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract JSON from: {text[:200]}")


async def classify_sentiment_robust(client: httpx.AsyncClient, text: str) -> SentimentResult | None:
    """Classify sentiment with full error handling. Returns None if everything fails."""
    if not text.strip():
        print("  [ERROR] Empty input")
        return None

    prompt = f"""Classify the sentiment of this text.

Text: "{text}"

Respond ONLY with a JSON object:
{{"sentiment": "positive|negative|neutral", "confidence": 0.0-1.0, "reasoning": "one sentence"}}

JSON:"""

    url = "http://localhost:11434/api/generate"
    payload = {"model": "llama3.2", "prompt": prompt, "stream": False}

    try:
        response = await client.post(url, json=payload, timeout=30.0)
        response.raise_for_status()
        raw_output = response.json()["response"]

        parsed_dict = extract_json_from_text(raw_output)
        return SentimentResult(**parsed_dict)

    except json.JSONDecodeError as e:
        print(f"  [ERROR] JSON parse failed: {e}")
        print(f"  Raw output was: {raw_output[:200]}")
        return None
    except ValueError as e:
        print(f"  [ERROR] {e}")
        return None
    except ValidationError as e:
        print(f"  [ERROR] Pydantic validation failed:")
        for error in e.errors():
            print(f"    Field '{error['loc'][0]}': {error['msg']}")
        return None
    except httpx.HTTPError as e:
        print(f"  [ERROR] HTTP error: {e}")
        return None





