# main_context.py
import asyncio
from src.agents.context_simplifier import ContextSimplifierAgent, SimplifierConfig
import random

async def main():
    cfg = SimplifierConfig(
        raw_dir="data/raw",
        out_dir="data/processed",
        batch_size=50,
        max_retries=3,
        sleep_between_calls=random.uniform(0.0, 1.0),
        jsonl_only=True,
    )
    agent = ContextSimplifierAgent(cfg)
    await agent.process_range(start_date="2024-06-01", end_date="2024-08-15")

if __name__ == "__main__":
    asyncio.run(main())