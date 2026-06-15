## Day 1 — httpx Basics

What worked:
- 
OLLAMA:
-start ollama in background:
    -nohup ollama serve > ollama.log 2>&1 &
-start ollama manually
    -ollama serve
-check if ollama running
    -pgrep -af ollama
-stop ollama background
    -pkill -f "ollama serve"


What broke:
- 

Errors I saw:
- ConnectionRefusedError when Ollama isn't running
- ReadTimeout when timeout is too short
- HTTPStatusError for non-200 responses

One thing I didn't expect:
- multiple ollamas, auto-restarting once i stopped it



## Day 2 — Retry, Backoff, Latency

Jitter exists because: _______________
* to avoid collision
* example: if 100 clients hit the same rate limit and retries exactly same time 1s, 2s, and 3s they collide
* jitter spreads them out

429 vs 500 vs 400 — which do I retry and why:
- 429: Rate limit
- 500: Server error
- 400: Client error, except 429 which is rate limit

Latency on my machine for a short prompt: ___s
* 3 seconds



## Day 3 — asyncio

Sync time: 3.45s
Async time: 3.19s
Speedup: 1.1x

Why async matters for LLMs:
- runs concurrently

What asyncio.gather does:
- fires all task and waits
- you control results and errors, if 1 fails you can propagate or return error

One mistake I made:
- forgot to update print(f"  {r['response'].strip()}")


"Serializes" — literally "makes serial." One after another. Like a cashier with one register. Three people walk up at the same time — the cashier still serves them sequentially: person A, then B, then C. Ollama with one model is that cashier. Your three async requests all hit Ollama at once, but Ollama goes: cat story → done → dog story → done → bird story → done.

"Server can parallelize" — multiple cashiers. A cloud API has many GPUs behind it. Three requests land on three different GPUs simultaneously. That's when async on your side turns into real speedup.

Lesson learned: Async only helps when the server can parallelize.
Local Ollama with one model serializes requests internally.
The 1.1× is real — connection overhead saved, nothing more.

YET ANOTHER MARKUP LANGUAGE
YAML is a text format for structured data. Like JSON but made for humans to read and write easily. No braces, no commas — just indentation.




## Day 4 — Pydantic Intro

What Pydantic gives me that raw dicts don't:
- Type checking: validates datatype
- Validation: fields exists and datatype matches
- Schema generation: auto generates machine readable schema

Your point	What's really happening
"validates datatype":	Pydantic coerces too — "1.0" → 1.0 if you let it. Raw dicts don't.

"fields exists and datatype matches":	Also rejects extra fields by default. Raw dicts silently accept garbage.

"schema generation":	You can feed .model_json_schema() straight back into your prompt to tell the LLM exactly what shape you expect. That's a Day 6 trick.


Times the LLM returned invalid JSON: ___
How I handled it: (just saw it fail — we fix it tomorrow)
* Commented it out and reran next text




## Day 5 — Pydantic Validation

Failure modes I handled:
1. ValueError: lenght < 5
2. JSONDecodeError: 
3. ValidationError
4. HTTPError

Which one was hardest to handle:
1. JSONDecodeError

Why return None instead of raising:
1. Not a legitmate error

One thing I'd add for a real system:
1. summary and volume

----
Day 5 Notes — validation check
Your notes match the code in day5_validation.py:

ValueError: length < 5 comes from validate_reasoning() when reasoning is too short
JSONDecodeError comes from extract_json_from_text() when the LLM output is not valid JSON
ValidationError is from Pydantic model parsing SentimentResult(**parsed_dict)
HTTPError is from httpx network / response failures
Hardest failure mode
JSONDecodeError is the right choice. It is the hardest because the model can return malformed JSON, wrapped markdown/code fences, or extra text around the JSON, so extraction is inherently fragile.
Why returning None makes sense
In this flow, failure is not a fatal system error.
Returning None lets the caller continue processing other inputs instead of crashing on one bad LLM response.
Note improvement
Fix typo: lenght → length
Fill in the JSONDecodeError line:
2. JSONDecodeError: malformed or wrapped LLM JSON output
Real system idea
summary and volume are good additions:
summary = why classification failed / what the LLM responded
volume = count of successes vs failures, or how many items processed
If you want, I can also update week1_notes.md with a cleaned Day 5 entry.
-----