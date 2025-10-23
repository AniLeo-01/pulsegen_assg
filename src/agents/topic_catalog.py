# src/agents/topic_catalog.py
import os, json, datetime as dt
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

from src.utils.embedding_utils import embed, cosine_sim
from dotenv import load_dotenv
load_dotenv()

CATALOG_VERSION = "1"

def _now_date() -> str:
    return dt.date.today().isoformat()

class TopicCatalog:
    """
    Persistent catalog of canonical topics with stable topic_ids.
    Stores centroid embeddings to allow fast matching for new daily topics.
    JSON schema:
    {
      "version": "1",
      "updated": "YYYY-MM-DD",
      "topics": [
        {
          "topic_id": "abcd1234",
          "name": "delivery partner rude",
          "definition": "rude/impolite behaviour by courier",
          "aliases": ["impolite delivery", "rude delivery boy"],
          "seed_phrases": ["rude behaviour","impolite"],
          "centroid": [floats...],  # L2 normalized
          "size_total": 123,
          "created": "2024-06-05",
          "last_seen": "2025-10-21"
        }, ...
      ]
    }
    """

    def __init__(self, path: str):
        self.path = path
        self.data = {"version": CATALOG_VERSION, "updated": _now_date(), "topics": []}
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                self.data = json.load(f)

        # normalize centroids to np arrays in memory
        for t in self.data["topics"]:
            if isinstance(t.get("centroid"), list):
                vec = np.asarray(t["centroid"], dtype=np.float32)
                n = np.linalg.norm(vec) + 1e-9
                t["centroid"] = (vec / n).tolist()

    def save(self):
        self.data["updated"] = _now_date()
        for t in self.data["topics"]:
            if isinstance(t.get("centroid"), np.ndarray):
                t["centroid"] = t["centroid"].tolist()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def topics(self) -> List[Dict[str, Any]]:
        return self.data["topics"]

    def _pack_text(self, topic: Dict[str, Any]) -> str:
        name = topic["name"]
        d = topic.get("definition", "")
        seeds = "; ".join(topic.get("seed_phrases", [])[:8])
        return f"{name}. {d}. {seeds}".strip()

    async def _embed_topic_text(self, topic: Dict[str, Any]) -> np.ndarray:
        txt = self._pack_text(topic)
        v = (await embed([txt]))[0]
        n = np.linalg.norm(v) + 1e-9
        return (v / n).astype(np.float32)

    async def _centroids_matrix(self) -> Tuple[np.ndarray, List[int]]:
        vecs, idxs = [], []
        for i, t in enumerate(self.data["topics"]):
            c = np.asarray(t["centroid"], dtype=np.float32) if t.get("centroid") is not None else None
            if c is None or c.size == 0:
                c = await self._embed_topic_text(t)
                t["centroid"] = c.tolist()
            vecs.append(c)
            idxs.append(i)
        if not vecs:
            return np.zeros((0, 3072), dtype=np.float32), []
        return np.vstack(vecs), idxs

    async def match(self, topic: Dict[str, Any], threshold: float) -> Tuple[Optional[Dict[str, Any]], float]:
        """Return (matched_topic, score) or (None, 0)."""
        if not self.data["topics"]:
            return None, 0.0
        cand_vec = (await self._embed_topic_text(topic))[None, :]
        C, idxs = await self._centroids_matrix()
        sims = cosine_sim(cand_vec, C)[0]
        j = int(np.argmax(sims))
        score = float(sims[j])
        return (self.data["topics"][idxs[j]], score) if score >= threshold else (None, score)

    async def upsert(self, topic: Dict[str, Any], match: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Insert new or merge with existing; update centroid by averaging then renormalizing."""
        if match is None:
            topic_id = topic.get("topic_id") or os.urandom(4).hex()
            new_entry = {
                "topic_id": topic_id,
                "name": topic["name"],
                "definition": topic.get("definition", ""),
                "aliases": list({a for a in topic.get("aliases", [])}),
                "seed_phrases": list({s for s in topic.get("seed_phrases", [])}),
                "centroid": (await self._embed_topic_text(topic)).tolist(),
                "size_total": int(topic.get("size", 0)),
                "created": _now_date(),
                "last_seen": _now_date(),
            }
            self.data["topics"].append(new_entry)
            return new_entry

        # merge with match
        match["aliases"] = list({*match.get("aliases", []), *topic.get("aliases", []), topic["name"]} - {match["name"]})
        match["seed_phrases"] = list({*match.get("seed_phrases", []), *topic.get("seed_phrases", [])})
        match["definition"] = match.get("definition") or topic.get("definition", "")
        match["size_total"] = int(match.get("size_total", 0)) + int(topic.get("size", 0))
        match["last_seen"] = _now_date()

        # centroid update = average(old, new), then renorm
        old = np.asarray(match["centroid"], dtype=np.float32)
        new = await self._embed_topic_text(topic)
        avg = old + new
        avg /= (np.linalg.norm(avg) + 1e-9)
        match["centroid"] = avg.tolist()
        return match

    async def reconcile(self, new_topics: List[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
        """
        For each new topic dict with fields: name, definition, seed_phrases, aliases?, size?
        -> returns same list but with 'topic_id' filled from catalog (existing or newly created)
        and updates catalog on disk.
        """
        resolved = []
        for t in new_topics:
            m, sc = await self.match(t, threshold=threshold)
            merged = await self.upsert(t, m)
            t["topic_id"] = merged["topic_id"]
            resolved.append(t)
        self.save()
        return resolved

    def assignment_targets(self) -> Tuple[List[str], List[str], np.ndarray, List[str]]:
        """
        Returns: (texts, names, vectors, topic_ids) for assigning reviews.
        Texts are name+definition+seeds, vectors are normalized centroids.
        """
        if not self.data["topics"]:
            return [], [], np.zeros((0, 3072), dtype=np.float32), []
        names, texts, ids, vecs = [], [], [], []
        for t in self.data["topics"]:
            names.append(t["name"])
            texts.append(self._pack_text(t))
            ids.append(t["topic_id"])
            vec = np.asarray(t["centroid"], dtype=np.float32)
            n = np.linalg.norm(vec) + 1e-9
            vecs.append((vec / n))
        return texts, names, np.vstack(vecs), ids
