import os
import json
import glob
import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, OrderedDict

import pandas as pd


@dataclass
class TrendReportConfig:
    super_dir: str = "data/topics/_super"   # rewritten daily files + super_topics.json live here
    out_dir: str = "output"
    start_date: Optional[str] = None        # "YYYY-MM-DD"
    end_date: Optional[str] = None          # "YYYY-MM-DD" (inclusive)
    use_assignments_if_missing: bool = True # recompute counts if summary.json absent
    include_zero_rows: bool = False         # keep topics with all zeros in the window


def _daterange(start: dt.date, end: dt.date):
    cur = start
    while cur <= end:
        yield cur
        cur += dt.timedelta(days=1)


def _read_super_topics(super_dir: str) -> Dict[str, Dict]:
    """Load mapping super_topic_id -> {name, definition} from super_topics.json."""
    path = os.path.join(super_dir, "super_topics.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run catalog reclustering first.")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    topics = {}
    for c in data.get("super_topics", []):
        topics[c["super_topic_id"]] = {
            "name": c.get("super_topic"),
            "definition": c.get("definition", ""),
        }
    return topics


def _available_days(super_dir: str) -> List[str]:
    """Find days that have either summary.json or assignments.jsonl in _super."""
    days = set()
    for p in glob.glob(os.path.join(super_dir, "*.summary.json")):
        day = os.path.basename(p).split(".")[0]
        days.add(day)
    for p in glob.glob(os.path.join(super_dir, "*.assignments.jsonl")):
        day = os.path.basename(p).split(".")[0]
        days.add(day)
    return sorted(days)


def _load_summary_for_day(super_dir: str, day: str) -> Optional[Dict[str, int]]:
    """
    Load name->count map from summary.json and convert to id->count by reading assignments if needed.
    We prefer reading assignments to ensure id stability.
    """
    # Prefer assignments (id-based)
    asign = os.path.join(super_dir, f"{day}.assignments.jsonl")
    if os.path.exists(asign):
        counts: Dict[str, int] = defaultdict(int)
        with open(asign, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                a = json.loads(line)
                sid = a.get("topic_id")
                if sid and sid != "__uncertain__":
                    counts[sid] += 1
        return dict(counts)

    # Fallback to summary (name-based)
    summ = os.path.join(super_dir, f"{day}.summary.json")
    if os.path.exists(summ):
        with open(summ, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d.get("counts", {})
    return None


def _resolve_date_range(cfg: TrendReportConfig, days_available: List[str]) -> Tuple[dt.date, dt.date, List[str]]:
    if not days_available:
        raise RuntimeError(f"No daily files found in {cfg.super_dir}")

    if cfg.end_date:
        end = dt.datetime.strptime(cfg.end_date, "%Y-%m-%d").date()
    else:
        # default: latest day available
        end = dt.datetime.strptime(days_available[-1], "%Y-%m-%d").date()

    if cfg.start_date:
        start = dt.datetime.strptime(cfg.start_date, "%Y-%m-%d").date()
    else:
        # default: last 30 days window (inclusive)
        start = end - dt.timedelta(days=30)

    # Clamp to available span
    first = dt.datetime.strptime(days_available[0], "%Y-%m-%d").date()
    last  = dt.datetime.strptime(days_available[-1], "%Y-%m-%d").date()
    start = max(start, first)
    end   = min(end, last)

    want_days = [d.strftime("%Y-%m-%d") for d in _daterange(start, end)]
    return start, end, want_days


class SuperTrendReporter:
    """
    Builds a T-30 → T (or custom window) frequency table using super topics.
    Outputs:
      - output/trend_matrix_<start>_<end>.csv       (wide matrix)
      - output/trend_matrix_<start>_<end>.json      (long form with ids)
      - output/trend_topline_<start>_<end>.json     (totals by topic across window)
    """

    def __init__(self, cfg: TrendReportConfig):
        self.cfg = cfg
        os.makedirs(self.cfg.out_dir, exist_ok=True)

    def run(self) -> Tuple[str, str, str]:
        super_meta = _read_super_topics(self.cfg.super_dir)  # sid -> {name, definition}
        days_available = _available_days(self.cfg.super_dir)
        start, end, days = _resolve_date_range(self.cfg, days_available)

        # Build counts: dict[(sid, day)] = count
        idx = []
        counts = []
        for day in days:
            per = _load_summary_for_day(self.cfg.super_dir, day)
            if per is None:
                per = {}
            # per is id->count when reading from _super assignments
            for sid, c in per.items():
                idx.append((sid, day))
                counts.append(int(c))

        # Pivot to matrix
        if not idx:
            df = pd.DataFrame(columns=["topic_id", "topic", *days])
        else:
            df = pd.DataFrame(idx, columns=["topic_id", "date"])
            df["count"] = counts
            mat = df.pivot_table(index="topic_id", columns="date", values="count", aggfunc="sum", fill_value=0)
            for d in days:
                if d not in mat.columns:
                    mat[d] = 0
            # order columns chronologically
            mat = mat[sorted(mat.columns)]
            mat.insert(0, "topic", mat.index.map(lambda sid: super_meta.get(sid, {}).get("name") or super_meta.get(sid, {}).get("super_topic") if isinstance(super_meta.get(sid, {}), dict) else super_meta.get(sid, "")))
            mat.reset_index(names="topic_id", inplace=True)
            df = mat

        # drop all-zero rows
        if not self.cfg.include_zero_rows and len(df):
            day_cols = [c for c in df.columns if c not in ("topic_id", "topic")]
            df = df.loc[df[day_cols].sum(axis=1) > 0]

        csv_path = os.path.join(self.cfg.out_dir, f"trend_matrix_{start}_{end}.csv")
        df.to_csv(csv_path, index=False)

        long_rows = []
        for _, row in df.iterrows():
            sid = row["topic_id"]
            name = row["topic"]
            for d in [c for c in df.columns if c not in ("topic_id", "topic")]:
                long_rows.append({
                    "topic_id": sid,
                    "topic": name,
                    "date": d,
                    "count": int(row[d]),
                })
        json_path = os.path.join(self.cfg.out_dir, f"trend_matrix_{start}_{end}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"start": str(start), "end": str(end), "rows": long_rows}, f, ensure_ascii=False, indent=2)

        # Topline totals per topic
        totals = []
        if len(df):
            day_cols = [c for c in df.columns if c not in ("topic_id", "topic")]
            for _, row in df.iterrows():
                totals.append({
                    "topic_id": row["topic_id"],
                    "topic": row["topic"],
                    "total": int(sum(int(row[c]) for c in day_cols))
                })
            totals.sort(key=lambda x: -x["total"])
        topline_path = os.path.join(self.cfg.out_dir, f"trend_topline_{start}_{end}.json")
        with open(topline_path, "w", encoding="utf-8") as f:
            json.dump({"start": str(start), "end": str(end), "topics": totals}, f, ensure_ascii=False, indent=2)

        return csv_path, json_path, topline_path
