import os
import json
import uuid
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from collections import defaultdict

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from openai import AsyncOpenAI
from agents import Agent, function_tool, Runner
from src.agents.topic_catalog import TopicCatalog
from src.utils.embedding_utils import embed, cosine_sim
from dotenv import load_dotenv
load_dotenv()

LLM_MODEL = os.getenv("CLUSTERING_MODEL", "gpt-5")

PROPOSER_SYSTEM = """You are a high-recall topic proposer for app reviews.
Given short simplified contexts, propose canonical topics with crisp names.
Rules:
- Output NEW topics only if they are distinct from each other.
- Prefer generalizable names: e.g., "refund not received", "payment failure: upi/cards", "delivery partner rude".
- Keep names <= 6 words, lowercase, noun phrase.
- Provide 2-5 'seed_phrases' per topic from the inputs (short, normalized).
- Provide a 1-sentence 'definition' clarifying boundaries.
Return strict JSON:
{"topics":[{"name":str,"definition":str,"seed_phrases":[str,...]}...]}
"""

CONSOLIDATOR_SYSTEM = """You merge near-duplicate topics into canonical ones.
Given topic candidates with names, definitions, and seed phrases, return:
- merged list with final 'name' and short 'definition'
- for each merged topic, include 'aliases' (names collapsed) and 'seed_phrases' (deduplicated)
Naming rules:
- prefer the most general, widely applicable name
- keep <= 6 words, lowercase, noun phrase
Strict JSON:
{"topics":[{"name":str,"definition":str,"aliases":[str,...],"seed_phrases":[str,...]}...]}
"""

@dataclass
class TopicConfig:
    context_dir: str = "data/processed"
    out_dir: str = "data/topics"
    batch_size: int = 120
    assign_threshold: float = 0.62
    merge_threshold: float = 0.78
    use_llm_merge: bool = True
    min_topic_size: int = 3
    catalog_match_threshold: float = 0.80 

def read_contexts(day: str, ctx_dir: str) -> List[Dict[str, Any]]:
    # data/processed/YYYY-MM-DD.context.jsonl
    path = os.path.join(ctx_dir, f"{day}.context.jsonl")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

@function_tool
def sample_batch(contexts: List[str], max_items: int = 120) -> List[str]:
    """Return up to max_items contexts for proposal (simple head sample)."""
    return contexts[:max_items]

@function_tool
def pack_topic_candidates(names: List[str], definitions: List[str], seed_lists: List[List[str]]) -> List[Dict[str, Any]]:
    """Utility to pack topic candidates into a standard list of dicts."""
    out = []
    for i, n in enumerate(names):
        out.append({
            "name": n,
            "definition": definitions[i] if i < len(definitions) else "",
            "seed_phrases": seed_lists[i] if i < len(seed_lists) else []
        })
    return out

class ProposerAgent(Agent):
    """Agent that proposes canonical topics from simplified review contexts."""

    def __init__(self):
        super().__init__(
            name="proposer",
            instructions=PROPOSER_SYSTEM,
            model=LLM_MODEL,
            tools=[sample_batch, pack_topic_candidates],
        )


class ConsolidatorAgent(Agent):
    """Agent that merges similar or duplicate topics into canonical ones."""

    def __init__(self):
        super().__init__(
            name="consolidator",
            instructions=CONSOLIDATOR_SYSTEM,
            model=LLM_MODEL,
            tools=[],
        )


class TopicPipeline:
    def __init__(self, cfg: TopicConfig):
        self.cfg = cfg
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.proposer = ProposerAgent()
        self.consolidator = ConsolidatorAgent()
        self.runner = Runner()
        self.catalog_path = os.path.join(self.cfg.out_dir, "_global_catalog.json")
        self.catalog = TopicCatalog(self.catalog_path)

    def _contexts_to_strings(self, rows: List[Dict[str, Any]]) -> List[str]:
        def to_hint_str(hints):
            return ", ".join(hints[:5]) if hints else ""
        out = []
        for r in rows:
            # combine context + stance + hints to give proposer max signal
            s = r.get("stance") or ""
            hints = to_hint_str(r.get("topic_hints") or [])
            out.append(f"{r.get('context','')}; stance={s}; hints={hints}")
        return out

    async def _propose_topics(self, contexts: List[str]) -> List[Dict[str, Any]]:
        topics_all = []
        for i in range(0, len(contexts), self.cfg.batch_size):
            batch = contexts[i:i+self.cfg.batch_size]
            prompt = f"Propose topics for these {len(batch)} contexts:\n" + "\n".join([f"- {c}" for c in batch])
            result = await self.runner.run(self.proposer, prompt)
            output = result.final_output if result.final_output else "{}"
            data = json.loads(output) if isinstance(output, str) else output
            topics = data.get("topics", [])
            topics_all.extend(topics)
        return topics_all

    async def _merge_topics_embedding(self, topic_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not topic_list:
            return []
        names = [t["name"] for t in topic_list]
        defs  = [t.get("definition","") for t in topic_list]
        seeds = [", ".join(t.get("seed_phrases", [])[:5]) for t in topic_list]
        texts = [f"{n}. {d}. {s}" for n, d, s in zip(names, defs, seeds)]
        X = await embed(texts)

        # simple agglomerative merge by cosine distance
        sim = cosine_sim(X, X)
        # convert to distance
        dist = 1.0 - sim
        # ensure diagonal 0
        np.fill_diagonal(dist, 0.0)

        # Agglomerative on precomputed distances
        # Pick n_clusters=None with distance_threshold to auto-merge
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=1.0 - self.cfg.merge_threshold
        ).fit(dist)

        groups = defaultdict(list)
        for idx, lab in enumerate(clustering.labels_):
            groups[lab].append(idx)

        merged = []
        for gidx, idxs in groups.items():
            if len(idxs) == 1:
                merged.append(topic_list[idxs[0]])
                continue
            # choose representative by highest average sim
            best = max(idxs, key=lambda i: float(sim[i, idxs].mean()))
            aliases = list({topic_list[i]["name"] for i in idxs})
            seed_phrases = sorted(list({p for i in idxs for p in topic_list[i].get("seed_phrases", [])}))
            merged.append({
                "name": topic_list[best]["name"],
                "definition": topic_list[best].get("definition",""),
                "aliases": [a for a in aliases if a != topic_list[best]["name"]],
                "seed_phrases": seed_phrases
            })
        return merged

    async def _merge_topics_llm(self, topic_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Use embedding merge first (to shrink), then ask ConsolidatorAgent for final pass
        prelim = await self._merge_topics_embedding(topic_list)
        payload = {"topics": prelim}
        result = await self.runner.run(self.consolidator, json.dumps(payload))
        output = result.final_output if result.final_output else "{}"
        data = json.loads(output) if isinstance(output, str) else output
        return data.get("topics", prelim)

    async def _build_topic_centroids(self, topics: List[Dict[str, Any]]) -> Tuple[List[str], np.ndarray]:
        # centroid from name + definition + seeds
        texts = []
        names = []
        for t in topics:
            name = t["name"]
            names.append(name)
            txt = name + ". " + t.get("definition","")
            if t.get("seed_phrases"):
                txt += ". " + "; ".join(t["seed_phrases"][:8])
            texts.append(txt)
        vecs = await embed(texts)
        return names, vecs

    async def _assign_reviews(self, rows: List[Dict[str, Any]], topic_names: List[str], topic_vecs: np.ndarray) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        # embed review strings
        review_texts = [r["context"] for r in rows]
        R = await embed(review_texts)
        S = cosine_sim(R, topic_vecs)  # [N_reviews, N_topics]
        winners = np.argmax(S, axis=1)
        scores = S[np.arange(S.shape[0]), winners]

        assignments = []
        counts = defaultdict(int)
        for r, wi, sc in zip(rows, winners, scores):
            topic = topic_names[int(wi)]
            assigned = topic if sc >= self.cfg.assign_threshold else "__uncertain__"
            assignments.append({
                "review_id": r.get("review_id"),
                "date": r.get("date"),
                "topic": assigned,
                "score": float(sc),
                "context": r.get("context"),
                "stance": r.get("stance"),
                "sentiment": r.get("sentiment"),
                "rating": r.get("rating"),
            })
            if assigned != "__uncertain__":
                counts[assigned] += 1
        return assignments, counts

    async def run_for_day(self, day: str):
        rows = read_contexts(day, self.cfg.context_dir)
        if not rows:
            raise RuntimeError(f"No contexts for {day}")

        # 1) Propose topics from today's contexts
        contexts_for_llm = self._contexts_to_strings(rows)
        proposals = await self._propose_topics(contexts_for_llm)

        # 2) Locally merge near-duplicates (LLM+emb)
        merged_today = await self._merge_topics_llm(proposals) if self.cfg.use_llm_merge else await self._merge_topics_embedding(proposals)

        # 3) Reconcile with GLOBAL catalog -> stable topic_ids
        #    (size hints improve centroid update; we'll estimate sizes post-assignment too)
        for t in merged_today:
            t.setdefault("aliases", [])
            t.setdefault("seed_phrases", [])
            t.setdefault("size", 0)
        resolved_today = await self.catalog.reconcile(merged_today, threshold=self.cfg.catalog_match_threshold)

        # 4) Build assignment targets from the GLOBAL catalog (not just today's)
        tgt_texts, tgt_names, tgt_vecs, tgt_ids = self.catalog.assignment_targets()

        # 5) Assign reviews to topics (global set)
        review_texts = [r["context"] for r in rows]
        if len(tgt_vecs) == 0:
            raise RuntimeError("Global catalog is empty after reconciliation.")
        from src.utils.embedding_utils import embed, cosine_sim
        R = await embed(review_texts)
        S = cosine_sim(R, tgt_vecs)  # [N_reviews, N_topics]
        winners = np.argmax(S, axis=1)
        scores = S[np.arange(S.shape[0]), winners]

        assignments = []
        counts = {tid: 0 for tid in tgt_ids}
        for r, wi, sc in zip(rows, winners, scores):
            idx = int(wi)
            topic_id = tgt_ids[idx]
            topic_name = tgt_names[idx]
            assigned = topic_id if sc >= self.cfg.assign_threshold else "__uncertain__"
            assignments.append({
                "review_id": r.get("review_id"),
                "date": r.get("date"),
                "topic_id": assigned,
                "topic_name": topic_name if assigned != "__uncertain__" else None,
                "score": float(sc),
                "context": r.get("context"),
                "stance": r.get("stance"),
                "sentiment": r.get("sentiment"),
                "rating": r.get("rating"),
            })
            if assigned != "__uncertain__":
                counts[topic_id] += 1

        # 6) Update catalog sizes/last_seen using today’s assignments
        #    (not changing centroids here—already averaged during reconcile)
        touched = set()
        for t in self.catalog.topics():
            tid = t["topic_id"]
            inc = int(counts.get(tid, 0))
            if inc > 0:
                t["size_total"] = int(t.get("size_total", 0)) + inc
                t["last_seen"] = day
                touched.add(tid)
        self.catalog.save()

        # 7) Emit per-day outputs (topics for the day = only those that appeared today)
        used_today = [t for t in self.catalog.topics() if counts.get(t["topic_id"], 0) > 0]
        topic_catalog = [{
            "topic_id": t["topic_id"],
            "topic": t["name"],
            "definition": t.get("definition",""),
            "aliases": t.get("aliases", []),
            "seed_phrases": t.get("seed_phrases", []),
            "size_today": int(counts[t["topic_id"]]),
            "size_total": int(t.get("size_total", 0)),
        } for t in used_today]

        os.makedirs(self.cfg.out_dir, exist_ok=True)
        topics_path  = os.path.join(self.cfg.out_dir, f"{day}.topics.json")
        assign_path  = os.path.join(self.cfg.out_dir, f"{day}.assignments.jsonl")
        summary_path = os.path.join(self.cfg.out_dir, f"{day}.summary.json")

        with open(assign_path, "w", encoding="utf-8") as w:
            for a in assignments:
                w.write(json.dumps(a, ensure_ascii=False) + "\n")

        def _counts_by_name():
            out = {}
            for t in used_today:
                out[t["name"]] = int(counts[t["topic_id"]])
            return out

        with open(topics_path, "w", encoding="utf-8") as f:
            json.dump({"day": day, "topics": topic_catalog}, f, ensure_ascii=False, indent=2)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({"day": day, "counts": _counts_by_name()}, f, ensure_ascii=False, indent=2)

        return topics_path, assign_path, summary_path
