from pydantic import BaseModel, Field
import httpx
import json
import asyncio

class SentimentResult(BaseModel):
    """What we expect the LLM to return."""
    sentiment: str = Field(description="One of: positive, negative, neutral")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0 and 1")
    reasoning: str = Field(description="One sentence explaining the classification")

async def classify_sentiment(client: httpx.AsyncClient, text: str) -> SentimentResult:
    """Ask Ollama to classify sentiment and parse into a Pydantic model."""
    prompt = f"""Classify the sentiment of this text. 

Text: "{text}"

Respond ONLY with a JSON object in this exact format:
{{
  "sentiment": "positive|negative|neutral",
  "confidence": 0.0 to 1.0,
  "reasoning": "one sentence explanation"
}}

JSON:"""
    
    url = "http://localhost:11434/v1/chat/completions"
    payload = {
            "model": "llama3.2",
            "messages": [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": prompt}
            ]
        }

    response = await client.post(url, json=payload, timeout=30.0)
    response.raise_for_status()
    data = response.json()

    # Parse the response string as JSON
    raw_output = data["choices"][0]["message"]["content"]
    print(f"\nRAW OUTPUT:\n{repr(raw_output)}")

    parsed = json.loads(raw_output)

    # Validate with Pydantic
    return SentimentResult(**parsed)

async def main():
    test_texts = [
        #"I absolutely loved this product! Best purchase ever."
        #"The shipping was delayed but the item itself is fine.",
        "Complete waste of money. Broken on arrival."
    ]

    async with httpx.AsyncClient() as client:
        for text in test_texts:
            result = await classify_sentiment(client, text)
            print(f"\nText: {text}")
            print(f"Sentiment: {result.sentiment}")
            print(f"Confidence: {result.confidence}")
            print(f"Reasoning: {result.reasoning}")

if __name__ == "__main__":
    asyncio.run(main())
