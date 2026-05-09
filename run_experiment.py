#!/usr/bin/env python3
"""Orchestrator for the T-GraphRAG benchmark pipeline."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="  %(message)s",
)
logger = logging.getLogger("tgrag")


def generate_dataset() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generates stochastic multi-agent trajectories."""
    logger.info("[Phase I]  Trajectory synthesis")
    import AgentDays_10K_dataset as gen

    dataset, ground_truth = gen.build_dataset()
    return dataset, ground_truth


def tokenize_sessions(raw_dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flattens agent trajectories into evaluation-ready dictionaries."""
    logger.info("[Phase II] Tokenisation and structuring")
    flat_sessions: List[Dict[str, Any]] = []
    for agent in raw_dataset:
        agent_id = agent["agent_id"]
        for sess in agent["sessions"]:
            sid = sess.get("session_id", "sess_000")
            match = re.search(r"(\d+)", sid)
            day = int(match.group(1)) if match else 0
            flat_sessions.append({
                "day": day,
                "domain": sess.get("domain", "system"),
                "action": sess.get("action", "operation"),
                "status": sess.get("observation", ""),
                "text": sess.get("summary", ""),
                "is_anomaly_root": bool(sess.get("anomaly_seed", False)),
                "is_anomaly_effect": bool(sess.get("anomaly_trigger", False)),
                "is_red_herring": bool(sess.get("is_red_herring", False)),
                "agent_id": agent_id,
            })
    logger.info("  → %d temporal nodes", len(flat_sessions))
    return flat_sessions


def evaluate(
    flat_sessions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Runs the multi-query causal retrieval benchmark."""
    logger.info("[Phase III] Causal retrieval evaluation")
    import evaluate_memory as em

    sessions = [em.AgentSession.from_dict(d) for d in flat_sessions]
    return em.run_evaluation(sessions, ground_truth)


def append_results(results_dict: Dict[str, Dict[str, float]]) -> None:
    """Appends run metrics to the experiment history file."""
    output_file = "results/experiment_history.json"
    os.makedirs("results", exist_ok=True)

    history: List[Dict[str, Any]] = []
    if os.path.exists(output_file):
        try:
            with open(output_file, "r") as f:
                history = json.load(f)
        except (json.JSONDecodeError, IOError):
            pass

    entry: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "num_agents": int(os.getenv("NUM_AGENTS", "100")),
            "sessions_per_agent": int(os.getenv("SESSIONS_PER_AGENT", "100")),
            "failure_rate": float(os.getenv("FAILURE_RATE", "0.40")),
            "causal_chain_rate": float(os.getenv("CAUSAL_CHAIN_RATE", "0.25")),
            "random_seed": int(os.getenv("RANDOM_SEED", "42")),
        },
        "metrics": results_dict,
    }

    history.append(entry)
    with open(output_file, "w") as f:
        json.dump(history, f, indent=2)
    logger.info("Results appended to %s", output_file)


if __name__ == "__main__":
    t0 = time.perf_counter()
    print()
    print("━" * 78)
    print("  T-GraphRAG — Long-Horizon Causal Memory Retrieval Benchmark")
    print("━" * 78)

    dataset, ground_truth = generate_dataset()
    flat = tokenize_sessions(dataset)
    results = evaluate(flat, ground_truth)
    append_results(results)

    elapsed = time.perf_counter() - t0
    print("━" * 78)
    print(f"  Completed in {elapsed:.2f}s")
    print("━" * 78)
    print()
