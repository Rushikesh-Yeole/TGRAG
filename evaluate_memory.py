"""Evaluation harness for multi-hop temporal memory retrieval systems."""

from __future__ import annotations

import logging
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("tgrag.evaluate")

# Embedding backbone
try:
    _ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as exc:
    logger.critical("Failed to load sentence-transformers model: %s", exc)
    sys.exit(1)


@dataclass
class AgentSession:
    """A single daily operational log entry from an autonomous agent."""

    day: int
    domain: str
    action: str
    status: str
    text: str
    is_anomaly_root: bool = False
    is_anomaly_effect: bool = False
    is_red_herring: bool = False

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgentSession":
        """Constructs an AgentSession from a dictionary."""
        return cls(
            day=int(d.get("day", 0)),
            domain=str(d.get("domain", "system")),
            action=str(d.get("action", "operation")),
            status=str(d.get("status", "ok")),
            text=str(d.get("text", d.get("summary", ""))),
            is_anomaly_root=bool(d.get("is_anomaly_root", False)),
            is_anomaly_effect=bool(d.get("is_anomaly_effect", False)),
            is_red_herring=bool(d.get("is_red_herring", False)),
        )


class VectorRAG:
    """Flat dense retrieval over session embeddings using top-k cosine similarity."""

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k
        self.docs: List[str] = []
        self.days: List[int] = []
        self._matrix: Optional[np.ndarray] = None

    def ingest(self, sessions: List[AgentSession]) -> None:
        """Encodes session texts into a flat embedding matrix."""
        self.docs = [s.text for s in sessions]
        self.days = [s.day for s in sessions]
        self._matrix = _ST_MODEL.encode(
            self.docs, show_progress_bar=False, batch_size=64
        )

    def retrieve(self, query: str) -> Tuple[List[int], str]:
        """Returns retrieved days and concatenated context for a query."""
        sims = cosine_similarity(
            _ST_MODEL.encode([query], show_progress_bar=False), self._matrix
        )[0]
        top_idx = np.argsort(sims)[::-1][: self.top_k]
        return (
            [self.days[i] for i in top_idx],
            "\n---\n".join(self.docs[i] for i in top_idx),
        )

    @property
    def active_nodes(self) -> int:
        return len(self.docs)


class StaticGraphRAG:
    """Time-agnostic ontological graph over categorical action nodes."""

    def __init__(self, bfs_depth: int = 2, top_k_seeds: int = 3) -> None:
        self.bfs_depth = bfs_depth
        self.top_k_seeds = top_k_seeds
        self.G: nx.DiGraph = nx.DiGraph()
        self._prev_node: Optional[str] = None
        self._node_embeddings: Optional[np.ndarray] = None

    @staticmethod
    def _node_id(s: AgentSession) -> str:
        return f"{s.domain}::{s.action}"

    def ingest(self, sessions: List[AgentSession]) -> None:
        """Builds the categorical ontology graph from logs."""
        for s in sessions:
            nid = self._node_id(s)
            if not self.G.has_node(nid):
                self.G.add_node(nid, texts=[], days=[], embedding=None)
            self.G.nodes[nid]["texts"].append(s.text)
            self.G.nodes[nid]["days"].append(s.day)
            if self._prev_node and self._prev_node != nid:
                if self.G.has_edge(self._prev_node, nid):
                    self.G[self._prev_node][nid]["weight"] += 1
                else:
                    self.G.add_edge(self._prev_node, nid, weight=1)
            self._prev_node = nid
        nids = list(self.G.nodes)
        if nids:
            self._node_embeddings = _ST_MODEL.encode(
                nids, show_progress_bar=False
            )

    def retrieve(self, query: str) -> Tuple[List[int], str]:
        """Expands BFS from semantically matched seed nodes."""
        if self._node_embeddings is None:
            return [], ""
        q_emb = _ST_MODEL.encode([query], show_progress_bar=False)
        sims = cosine_similarity(q_emb, self._node_embeddings)[0]
        seeds = [
            list(self.G.nodes)[i]
            for i in np.argsort(sims)[::-1][: self.top_k_seeds]
        ]
        visited: Set[str] = set()
        queue = deque([(s, 0) for s in seeds])
        nodes: List[str] = []
        while queue:
            node, depth = queue.popleft()
            if node in visited or depth > self.bfs_depth:
                continue
            visited.add(node)
            nodes.append(node)
            for nb in list(self.G.predecessors(node)) + list(
                self.G.successors(node)
            ):
                queue.append((nb, depth + 1))
        ret_days: List[int] = []
        chunks: List[str] = []
        for nid in nodes:
            for day, txt in zip(
                self.G.nodes[nid]["days"], self.G.nodes[nid]["texts"]
            ):
                ret_days.append(day)
                chunks.append(txt)
        return sorted(set(ret_days)), "\n---\n".join(chunks)

    @property
    def active_nodes(self) -> int:
        return self.G.number_of_nodes()


@dataclass
class TGNode:
    """A node in the spatio-temporally gated knowledge graph."""

    nid: str
    label: str
    texts: List[str] = field(default_factory=list)
    days: List[int] = field(default_factory=list)
    anomaly_flags: List[bool] = field(default_factory=list)
    weight: float = 1.0
    embedding: Optional[np.ndarray] = None
    causal_central: bool = False


class TemporalGraphRAG:
    """Spatio-temporally gated graph memory with dynamic merging."""

    THETA_MERGE: float = 0.82
    TAU_WINDOW: int = 5
    LAMBDA_RETR: float = 0.01
    DECAY_THRESH: float = 0.85

    def __init__(self, bfs_depth: int = 2, merge_every: int = 25) -> None:
        self.G: nx.DiGraph = nx.DiGraph()
        self._nodes: Dict[str, TGNode] = {}
        self._session_t: int = 0
        self._prev_nid: Optional[str] = None
        self.bfs_depth = bfs_depth
        self.merge_every = merge_every

    def ingest(self, sessions: List[AgentSession]) -> None:
        """Ingests logs and builds the temporal graph with periodic merging."""
        embs = _ST_MODEL.encode(
            [s.text for s in sessions],
            show_progress_bar=False,
            batch_size=64,
        )
        for i, s in enumerate(sessions):
            nid = f"{s.domain}::{s.action}::d{s.day}"
            is_anom = s.is_anomaly_root or s.is_anomaly_effect
            if nid not in self._nodes:
                node = TGNode(nid=nid, label=nid, embedding=embs[i])
                self._nodes[nid] = node
                self.G.add_node(nid, obj=node)
            else:
                node = self._nodes[nid]
                node.embedding = 0.8 * node.embedding + 0.2 * embs[i]
            node.texts.append(s.text)
            node.days.append(s.day)
            node.anomaly_flags.append(is_anom)
            if is_anom:
                node.causal_central = True
            if self._prev_nid and self._prev_nid != nid:
                if not self.G.has_edge(self._prev_nid, nid):
                    self.G.add_edge(self._prev_nid, nid, weight=1.0)
            self._prev_nid = nid
            self._session_t += 1
            if self._session_t % self.merge_every == 0:
                self._try_merge()
        self._mark_causal_central()

    def _try_merge(self) -> None:
        """Fuses nodes satisfying semantic and temporal proximity."""
        nids = list(self._nodes.keys())
        if not nids:
            return
        embs = np.array([self._nodes[nid].embedding for nid in nids])
        sims = cosine_similarity(embs)
        to_remove: Set[str] = set()
        for i in range(len(nids)):
            if nids[i] in to_remove:
                continue
            for j in range(i + 1, len(nids)):
                if nids[j] in to_remove:
                    continue
                if sims[i, j] > self.THETA_MERGE:
                    a, b = nids[i], nids[j]
                    na, nb = self._nodes[a], self._nodes[b]
                    mean_a = sum(na.days) / len(na.days)
                    mean_b = sum(nb.days) / len(nb.days)
                    if abs(mean_a - mean_b) < self.TAU_WINDOW:
                        na.texts.extend(nb.texts)
                        na.days.extend(nb.days)
                        na.anomaly_flags.extend(nb.anomaly_flags)
                        na.causal_central |= nb.causal_central
                        self.G.remove_node(b)
                        del self._nodes[b]
                        to_remove.add(b)

    def _mark_causal_central(self) -> None:
        """Propagates causal centrality along shortest paths."""
        roots = [
            nid for nid, n in self._nodes.items()
            if any(f for f in n.anomaly_flags)
        ]
        for nid in roots:
            self._nodes[nid].causal_central = True
        for r in roots:
            for e in roots:
                if r == e:
                    continue
                try:
                    for nid in nx.shortest_path(self.G, r, e):
                        if nid in self._nodes:
                            self._nodes[nid].causal_central = True
                except nx.NetworkXNoPath:
                    pass

    def retrieve(self, query: str, query_day: int = 100) -> Tuple[List[int], str]:
        """Retrieves temporally-weighted causal context for a query."""
        q_emb = _ST_MODEL.encode([query], show_progress_bar=False)[0]
        scored = sorted(
            [
                (cosine_similarity([q_emb], [n.embedding])[0][0], nid)
                for nid, n in self._nodes.items()
            ],
            reverse=True,
        )
        seeds = [nid for _, nid in scored[:3]]
        visited: Set[str] = set()
        queue = deque([(s, 0) for s in seeds])
        collected: List[str] = []
        while queue:
            nid, depth = queue.popleft()
            if nid in visited or depth > self.bfs_depth:
                continue
            if nid not in self._nodes:
                continue
            visited.add(nid)
            collected.append(nid)
            for nb in list(self.G.predecessors(nid)) + list(
                self.G.successors(nid)
            ):
                if nb in self._nodes:
                    queue.append((nb, depth + 1))

        _sentinel = TGNode(nid="", label="")
        if any(
            self._nodes.get(nid, _sentinel).causal_central
            for nid in collected
        ):
            for nid, n in self._nodes.items():
                if n.causal_central and nid not in visited:
                    collected.append(nid)

        ret_days: List[int] = []
        summaries: List[str] = []
        for nid in collected:
            node = self._nodes.get(nid)
            if not node:
                continue
            for day, text, is_anom in zip(
                node.days, node.texts, node.anomaly_flags
            ):
                w = max(0.0, 1.0 - self.LAMBDA_RETR * abs(query_day - day))
                if w > self.DECAY_THRESH or is_anom:
                    ret_days.append(day)
                    summaries.append(f"[{node.nid}] {text[:200]}")
        return sorted(set(ret_days)), "\n".join(summaries)

    @property
    def active_nodes(self) -> int:
        return len(self._nodes)


PENALTY_WEIGHT: float = 5.0


def compute_causal_f1(
    retrieved_days: List[int],
    target_days: Set[int],
    red_herring_days: Set[int],
) -> Tuple[float, float, float]:
    """Computes precision, recall, and F1 with a red-herring penalty."""
    ret_set = set(retrieved_days)
    tp = len(ret_set & target_days)
    rh_hits = len(ret_set & red_herring_days)
    fp = len(ret_set - target_days)
    effective_fp = fp + (rh_hits * PENALTY_WEIGHT)
    precision = tp / (tp + effective_fp) if (tp + effective_fp) > 0 else 0.0
    recall = tp / len(target_days) if target_days else 1.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def run_evaluation(
    sessions: List[AgentSession],
    ground_truth: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Runs the multi-query causal retrieval benchmark."""
    causal_agents = [g for g in ground_truth if g["type"] == "causal_chain"]
    red_herrings: Set[int] = set()
    for g in ground_truth:
        if g["type"] == "point_blank":
            red_herrings.update(g["red_herring_days"])

    systems: Dict[str, Any] = {
        "VectorRAG (Dense)": VectorRAG(top_k=5),
        "StaticGraphRAG": StaticGraphRAG(bfs_depth=2),
        "TemporalGraphRAG": TemporalGraphRAG(bfs_depth=2, merge_every=25),
    }

    logger.info(
        "Embedding and graph induction for %d temporal nodes...",
        len(sessions),
    )
    for name, sys_obj in systems.items():
        sys_obj.ingest(sessions)

    header = f"  {'Retrieval System':<25} {'Avg F1':>10} {'Avg Prec':>10} {'Avg Rec':>10} {'Nodes':>10}"
    print("\n  " + "═" * 78)
    print(header)
    print("  " + "─" * 78)

    results_dict: Dict[str, Dict[str, float]] = {}
    for name, sys_obj in systems.items():
        if not causal_agents:
            continue
        precs, recs, f1s = [], [], []
        for agent in causal_agents:
            query = (
                f"What sequence of events led to the connection dropped "
                f"failure for {agent['agent_id']}?"
            )
            target = set(agent["target_days"])
            days, _context = sys_obj.retrieve(query)
            p, r, f1 = compute_causal_f1(days, target, red_herrings)
            precs.append(p)
            recs.append(r)
            f1s.append(f1)

        avg_f1 = sum(f1s) / len(f1s) if f1s else 0.0
        avg_prec = sum(precs) / len(precs) if precs else 0.0
        avg_rec = sum(recs) / len(recs) if recs else 0.0
        print(
            f"  {name:<25} {avg_f1:>10.4f} {avg_prec:>10.4f} "
            f"{avg_rec:>10.4f} {sys_obj.active_nodes:>10d}"
        )
        results_dict[name] = {
            "avg_f1": round(avg_f1, 4),
            "avg_precision": round(avg_prec, 4),
            "avg_recall": round(avg_rec, 4),
            "active_nodes": sys_obj.active_nodes,
        }

    print("  " + "═" * 78)
    return results_dict


if __name__ == "__main__":
    print("Run via run_experiment.py instead.")
