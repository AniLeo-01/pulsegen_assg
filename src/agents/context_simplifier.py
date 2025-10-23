import os
import json
import time
import asyncio
import datetime as dt
from dataclasses import dataclass
from typing import List, Dict, Optional
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

SYSTEM_PROMPT = """You are a precise review-normalization assistant.
Given ONLY the raw user review text (possibly noisy, multilingual, Hinglish, code-mixed),
produce a compact English context that preserves the core complaint/request/feedback
without extra fluff. Do NOT invent facts. Keep negations intact.

Return STRICT JSON with keys:
- context: string  (<= 30 tokens; a single sentence in plain English; no emojis)
- stance: one of [issue, request, feedback, praise, bug, other]
- topic_hints: array of 3-6 short noun phrases (lowercase; no punctuation except hyphens)
- sentiment: one of [neg, neu, pos]
- language: ISO-like short code you infer from the original (e.g., en, hi, bn, mr, te, ta, unknown)

Rules:
- Translate to English if needed, but keep brand/product names as-is.
- If the user asks for refund/return/cancellation, mark stance=issue (unless it’s a polite suggestion -> request).
- If it’s a crash/technical malfunction, stance=bug.
- Keep the context genuinely short and clustering-friendly: mention the primary problem/request only.
- Never include personal data or the original full text.
"""

USER_TEMPLATE = """Raw review content:
{content}

Return only the JSON object and nothing else.
"""

@dataclass
class SimplifierConfig:
    raw_dir: str = "data/raw"
    out_dir: str = "data/processed"
    model: str = os.getenv("CONTEXT_MODEL", "gpt-5")
    batch_size: int = 20               # number of reviews to process concurrently
    max_retries: int = 3
    sleep_between_calls: float = 0.0   # throttle if needed (delay between batches)
    jsonl_only: bool = True            # also write parquet if False and pyarrow installed

class ContextSimplifierAgent:
    """
    Uses an LLM to build a concise, clustering-friendly context from review['content'] only.
    Saves day-wise JSONL at data/processed/YYYY-MM-DD.context.jsonl
    Uses AsyncOpenAI for concurrent processing.
    """

    def __init__(self, cfg: Optional[SimplifierConfig] = None, client: Optional[AsyncOpenAI] = None):
        self.cfg = cfg or SimplifierConfig()
        os.makedirs(self.cfg.out_dir, exist_ok=True)
        self.client = client or AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    async def _normalize_one(self, content: str) -> Optional[Dict]:
        if not content or not content.strip():
            return None

        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                resp = await self.client.chat.completions.create(
                    model=self.cfg.model,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": USER_TEMPLATE.format(content=content)},
                    ],
                )
                text = resp.choices[0].message.content.strip()
                data = json.loads(text)
                if not isinstance(data, dict):
                    raise ValueError("Non-dict JSON")
                for key in ["context", "stance", "topic_hints", "sentiment", "language"]:
                    if key not in data:
                        raise ValueError(f"Missing key: {key}")
                if not isinstance(data["topic_hints"], list):
                    raise ValueError("topic_hints must be list")
                return data
            except Exception as e:
                if attempt == self.cfg.max_retries:
                    raise
                await asyncio.sleep(0.8 * attempt)

        return None

    async def process_day(self, day_file: str, meta_passthrough: bool = True) -> str:
        """
        Read raw JSON list for a day, call LLM on each 'content' concurrently, write JSONL with normalized contexts.
        Note: LLM sees ONLY 'content'. We optionally pass through metadata in the output file for downstream joins.
        """
        date_key = os.path.basename(day_file).split(".")[0]  # YYYY-MM-DD
        out_jsonl = os.path.join(self.cfg.out_dir, f"{date_key}.context.jsonl")

        with open(day_file, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            raw = raw.get("reviews", []) or []

        # Filter out empty reviews
        items_with_content = [(item, (item or {}).get("content") or "") for item in raw if (item or {}).get("content", "").strip()]
        
        written = 0
        with open(out_jsonl, "w", encoding="utf-8") as w:
            for i in range(0, len(items_with_content), self.cfg.batch_size):
                batch = items_with_content[i:i + self.cfg.batch_size]
                tasks = [self._normalize_one(content) for _, content in batch]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                for (item, _), result in zip(batch, results):
                    if isinstance(result, Exception):
                        print(f"[!] Error processing review: {result}")
                        continue
                    if not result:
                        continue

                    record = {
                        "context": result["context"],
                        "stance": result["stance"],
                        "topic_hints": result["topic_hints"],
                        "sentiment": result["sentiment"],
                        "language": result["language"],
                        "date": date_key,
                    }
                    if meta_passthrough:
                        record.update({
                            "review_id": item.get("review_id") or item.get("internal_id"),
                            "rating": item.get("rating"),
                            "country": item.get("country"),
                            "store": item.get("store"),
                        })

                    w.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                
                if self.cfg.sleep_between_calls and i + self.cfg.batch_size < len(items_with_content):
                    await asyncio.sleep(self.cfg.sleep_between_calls)

        return out_jsonl

    async def process_range(self, start_date: str, end_date: Optional[str] = None) -> None:
        start = dt.datetime.strptime(start_date, "%Y-%m-%d").date()
        end = dt.datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else dt.date.today()
        for d in (start + dt.timedelta(n) for n in range((end - start).days + 1)):
            path = os.path.join(self.cfg.raw_dir, f"{d.strftime('%Y-%m-%d')}.json")
            if os.path.exists(path):
                try:
                    await self.process_day(path)
                except Exception as e:
                    print(f"Error processing day: {path}: {e}")
            else:
                print(f"Missing file: {path}")
