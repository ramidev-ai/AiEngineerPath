import httpx
import time
import asyncio

# ---- Sync version ----
def sync_call(prompt: str) -> dict:
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
            "model": "llama3.2",
            "messages": [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": prompt}
            ]
        }
    response = httpx.post(url, json=payload, timeout=60.0)
    response.raise_for_status()
    return response.json()

def get_content(data: dict) -> str:
    """Extract the assistant's text from an OpenAI-style response."""
    return data["choices"][0]["message"]["content"]

def run_sync():
    prompts = [
        "Write a one-sentence story about a cat.",
        "Write a one-sentence story about a dog.",
        "Write a one-sentence story about a bird.",
    ]
    start = time.perf_counter()
    results = [sync_call(p) for p in prompts]
    elapsed = time.perf_counter() - start
    for r in results:
        print(f"\nResponse: {get_content(r)}")
    return elapsed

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

async def run_async():
    prompts = [
        "Write a one-sentence story about a cat.",
        "Write a one-sentence story about a dog.",
        "Write a one-sentence story about a bird.",
    ]
    start = time.perf_counter()
    async with httpx.AsyncClient() as client:
        tasks = [async_call(client, p) for p in prompts]
        results = await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - start
    for r in results:
        print(f"\nResponse: {get_content(r)}")
    return elapsed

# ---- Run both ----
if __name__ == "__main__":
    print("=== SYNC ===")
    sync_time = run_sync()
    print(f"Sync time: {sync_time:.2f}s\n")

    print("=== ASYNC ===")
    async_time = asyncio.run(run_async())
    print(f"Async time: {async_time:.2f}s\n")

    print(f"Speedup: {sync_time / async_time:.1f}x")
