# main_topics_range.py
import os
import datetime as dt
import asyncio
from src.agents.topic_agent import TopicPipeline, TopicConfig
import glob

def date_range(s, e):
    cur = s
    while cur <= e:
        yield cur
        cur += dt.timedelta(days=1)

async def main():
    context_dir = os.getenv("CONTEXT_DIR", "data/processed")
    out_dir = os.getenv("OUT_DIR", "data/topics")
    start = "2024-06-16"          
    end = "2024-06-30"              
    skip_missing = True

    if start:
        s = dt.datetime.strptime(start, "%Y-%m-%d").date()
    else:
        # default: from earliest available file
        files = sorted(glob.glob(f"{context_dir}/*.context.jsonl"))
        if not files:
            raise SystemExit(f"No context files in {context_dir}")
        s = dt.datetime.strptime(os.path.basename(files[0]).split(".")[0], "%Y-%m-%d").date()

    e = dt.datetime.strptime(end, "%Y-%m-%d").date() if end else dt.date.today()

    cfg = TopicConfig(context_dir=context_dir, out_dir=out_dir)
    pipe = TopicPipeline(cfg)

    for d in date_range(s, e):
        day = d.strftime("%Y-%m-%d")
        fpath = os.path.join(context_dir, f"{day}.context.jsonl")
        if not os.path.exists(fpath):
            if skip_missing:
                print(f"[skip] {day} (no file)")
                continue
            else:
                raise FileNotFoundError(fpath)
        print(f"[run] {day}")
        await pipe.run_for_day(day)

if __name__ == "__main__":
    asyncio.run(main())
