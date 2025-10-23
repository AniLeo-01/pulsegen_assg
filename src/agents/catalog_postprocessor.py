import os
import json
import glob
import uuid
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple
from collections import defaultdict, Counter

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from src.utils.embedding_utils import embed 

@dataclass
class CatalogReclusterConfig:
    topics_dir: str = "data/topics"          
    out_dir: str = "data/topics/_super"      
    threshold: float = 0.82                  
    min_cluster_size: int = 1                


class CatalogRecluster:
    """
    Recluster topics from _global_catalog.json into super topics and
    rewrite per-day outputs to use super topics (no LLM reranking).
    """

    def __init__(self, cfg: CatalogReclusterConfig):
        self.cfg = cfg
        os.makedirs(self.cfg.out_dir, exist_ok=True)

    def _load_catalog(self) -> Dict[str, Any]:
        path = os.path.join(self.cfg.topics_dir, "_global_catalog.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing catalog: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "topics" not in data:
            raise ValueError("Invalid catalog: missing 'topics'")
        return data

    def _daily_assign_files(self) -> List[str]:
        return sorted(glob.glob(os.path.join(self.cfg.topics_dir, "*.assignments.jsonl")))

    def _daily_summary_files(self) -> List[str]:
        return sorted(glob.glob(os.path.join(self.cfg.topics_dir, "*.summary.json")))

    @staticmethod
    def _pack_text(topic: Dict[str, Any]) -> str:
        name = topic.get("name") or topic.get("topic") or ""
        definition = topic.get("definition") or ""
        aliases = topic.get("aliases") or []
        alias_str = ", ".join([a for a in aliases if a])
        txt = name
        if definition:
            txt += f". {definition}"
        if alias_str:
            txt += f". aliases: {alias_str}"
        return txt

    async def _catalog_nodes(self, catalog: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        topics = catalog.get("topics", [])
        if not topics:
            return [], np.zeros((0, 3072), dtype=np.float32)

        texts = [self._pack_text(t) for t in topics]
        V = await embed(texts)
        # L2 normalize (so cosine = dot)
        V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)

        nodes = []
        for t, text in zip(topics, texts):
            nodes.append({
                "topic_id": t["topic_id"],
                "name": t.get("name") or "",
                "definition": t.get("definition", ""),
                "aliases": t.get("aliases", []),
                "size_total": int(t.get("size_total", 0)),
                "embed_text": text,
            })
        return nodes, V

    def _cluster_labels(self, V: np.ndarray) -> np.ndarray:
        if V.shape[0] == 0:
            return np.zeros((0,), dtype=int)
        # cosine distance = 1 - dot product (cosine similarity)
        D = 1.0 - (V @ V.T)
        np.fill_diagonal(D, 0.0)
        model = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=1.0 - self.cfg.threshold
        ).fit(D)
        return model.labels_

    def _build_super_topics(self, nodes: List[Dict[str, Any]], V: np.ndarray, labels: np.ndarray) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
        groups: Dict[int, List[int]] = defaultdict(list)
        for i, lab in enumerate(labels):
            groups[int(lab)].append(i)

        S = V @ V.T
        super_topics: List[Dict[str, Any]] = []
        topic_to_super: Dict[str, str] = {}

        for lab, idxs in groups.items():
            # pick representative by highest mean similarity
            if len(idxs) == 1:
                rep = idxs[0]
            else:
                rep = max(idxs, key=lambda i: float(S[i, idxs].mean()))

            rep_node = nodes[rep]
            member_ids = [nodes[i]["topic_id"] for i in idxs]
            member_names = [nodes[i]["name"] for i in idxs]
            member_aliases = sorted(list({a for i in idxs for a in nodes[i]["aliases"]}))
            member_defs = [nodes[i]["definition"] for i in idxs if nodes[i]["definition"]]

            canonical_name = rep_node["name"] or (member_names[0] if member_names else "untitled")
            canonical_def = rep_node["definition"] or (member_defs[0] if member_defs else "")

            size_total = int(sum(nodes[i]["size_total"] for i in idxs))
            if size_total < self.cfg.min_cluster_size:
                continue

            super_id = str(uuid.uuid4())[:8]
            super_rec = {
                "super_topic_id": super_id,
                "super_topic": canonical_name,
                "definition": canonical_def,
                "aliases": sorted(list({*member_aliases, *member_names} - {canonical_name})),
                "member_topic_ids": member_ids,
                "size_total": size_total
            }
            super_topics.append(super_rec)
            for tid in member_ids:
                topic_to_super[tid] = super_id

        return super_topics, topic_to_super

    def _rewrite_days(self, topic_to_super: Dict[str, str], super_topics: List[Dict[str, Any]]) -> None:
        sid2name = {c["super_topic_id"]: c["super_topic"] for c in super_topics}

        # Rewrite assignments (topic_id -> super_topic_id)
        for p in self._daily_assign_files():
            day = os.path.basename(p).split(".")[0]
            out_assign = os.path.join(self.cfg.out_dir, f"{day}.assignments.jsonl")
            os.makedirs(self.cfg.out_dir, exist_ok=True)

            with open(p, "r", encoding="utf-8") as f_in, open(out_assign, "w", encoding="utf-8") as f_out:
                for line in f_in:
                    if not line.strip():
                        continue
                    a = json.loads(line)
                    old_tid = a.get("topic_id")
                    if old_tid and old_tid != "__uncertain__":
                        sid = topic_to_super.get(old_tid)
                        if sid:
                            a["topic_id"] = sid
                            a["topic_name"] = sid2name.get(sid)
                        else:
                            a["topic_id"] = "__uncertain__"
                            a["topic_name"] = None
                    f_out.write(json.dumps(a, ensure_ascii=False) + "\n")

        # Recompute per-day topics & summaries from rewritten assignments
        for p in self._daily_summary_files():
            day = os.path.basename(p).split(".")[0]

            reassigned_path = os.path.join(self.cfg.out_dir, f"{day}.assignments.jsonl")
            if not os.path.exists(reassigned_path):
                # No assignments for that day
                with open(os.path.join(self.cfg.out_dir, f"{day}.topics.json"), "w", encoding="utf-8") as f:
                    json.dump({"day": day, "topics": []}, f, ensure_ascii=False, indent=2)
                with open(os.path.join(self.cfg.out_dir, f"{day}.summary.json"), "w", encoding="utf-8") as f:
                    json.dump({"day": day, "counts": {}}, f, ensure_ascii=False, indent=2)
                continue

            counts: Dict[str, int] = Counter()
            with open(reassigned_path, "r", encoding="utf-8") as f:
                for line in f:
                    a = json.loads(line)
                    sid = a.get("topic_id")
                    if sid and sid != "__uncertain__":
                        counts[sid] += 1

            # topics.json
            out_topics = os.path.join(self.cfg.out_dir, f"{day}.topics.json")
            topics_for_day = []
            for sid, c in sorted(counts.items(), key=lambda kv: -kv[1]):
                topics_for_day.append({
                    "topic_id": sid,
                    "topic": sid2name.get(sid),
                    "definition": "",
                    "aliases": [],
                    "seed_phrases": [],
                    "size_today": int(c),
                    "size_total": None
                })
            with open(out_topics, "w", encoding="utf-8") as f:
                json.dump({"day": day, "topics": topics_for_day}, f, ensure_ascii=False, indent=2)

            # summary.json
            out_summary = os.path.join(self.cfg.out_dir, f"{day}.summary.json")
            name_counts = {sid2name.get(sid): int(c) for sid, c in counts.items()}
            with open(out_summary, "w", encoding="utf-8") as f:
                json.dump({"day": day, "counts": name_counts}, f, ensure_ascii=False, indent=2)

    async def run(self) -> Tuple[str, str, str]:
        catalog = self._load_catalog()
        nodes, V = await self._catalog_nodes(catalog)
        if not nodes:
            raise RuntimeError("Catalog has no topics to recluster.")

        labels = self._cluster_labels(V)
        super_topics, topic_to_super = self._build_super_topics(nodes, V, labels)

        # Persist super topics and mapping
        path_super = os.path.join(self.cfg.out_dir, "super_topics.json")
        path_map = os.path.join(self.cfg.out_dir, "mapping_topic_to_super.json")
        with open(path_super, "w", encoding="utf-8") as f:
            json.dump({"super_topics": super_topics}, f, ensure_ascii=False, indent=2)
        with open(path_map, "w", encoding="utf-8") as f:
            json.dump(topic_to_super, f, ensure_ascii=False, indent=2)

        # Rewrite all daily files to super topics
        self._rewrite_days(topic_to_super, super_topics)

        return path_super, path_map, self.cfg.out_dir
