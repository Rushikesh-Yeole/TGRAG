"""Stochastic multi-agent trajectory generator for the AgentDays-10K benchmark."""

from __future__ import annotations

import json
import logging
import os
import random
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple

import numpy as np

logger = logging.getLogger("tgrag.dataset")

# Configuration
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
NUM_AGENTS: int = int(os.getenv("NUM_AGENTS", "100"))
SESSIONS_PER_AGENT: int = int(os.getenv("SESSIONS_PER_AGENT", "100"))
FAILURE_RATE: float = float(os.getenv("FAILURE_RATE", "0.40"))
CAUSAL_CHAIN_RATE: float = float(os.getenv("CAUSAL_CHAIN_RATE", "0.25"))

START_DATE: datetime = datetime(2025, 1, 1)
OUTPUT_FILE: str = "AgentDays_10K_dataset.json"

# Semantic domains
DOMAINS: List[str] = [
    "api_routing",
    "database_ops",
    "auth_verification",
    "state_sync",
    "cache_invalidation",
]

STATUS_CODES: List[int] = [200, 200, 201, 400, 500]

ACTION_TEMPLATES: Dict[str, List[str]] = {
    "database_ops": [
        "Optimized database connection pool for lower latency",
        "Modified pgsql pool limit to improve throughput",
        "Updated database connection config for better resource management",
        "Adjusted SQL connection timeout parameters",
        "Altered database session persistence settings",
    ],
    "api_routing": [
        "Reconfigured API gateway routing logic",
        "Updated load balancer weights for service endpoints",
        "Modified ingress rules for improved traffic distribution",
        "Adjusted API proxy timeout thresholds",
        "Refined backend service discovery parameters",
    ],
    "auth_verification": [
        "Updated JWT token expiration period",
        "Refined OAuth2 scope verification logic",
        "Modified identity provider fallback strategy",
        "Adjusted authentication challenge complexity",
        "Optimized session validation cache",
    ],
    "state_sync": [
        "Modified distributed state consensus timeout",
        "Updated replica synchronization frequency",
        "Adjusted consistency level for cluster writes",
        "Refined vector clock conflict resolution",
        "Optimized gossip protocol propagation interval",
    ],
    "cache_invalidation": [
        "Updated Redis TTL for metadata keys",
        "Modified cache eviction policy to LRU",
        "Adjusted bloom filter capacity for cache lookups",
        "Refined write-through cache consistency logic",
        "Optimized distributed cache tag invalidation",
    ],
}

# Anomaly templates
ANOMALY_TEMPLATES: Dict[str, List[str]] = {
    "root": [
        "Applied a non-standard MTU configuration patch to the primary network interface",
        "Modified network interface frame size parameters for experimental testing",
        "Updated Ethernet interface configuration with custom packet size limits",
        "Reconfigured network layer MTU settings on the gateway node",
        "Adjusted L2 interface MTU to 1400 bytes for tunneling compatibility",
    ],
    "inter1": [
        "Corrupted payload detected in state synchronization queue",
        "Data payload mismatch in cache replication buffer",
        "Silent failure: packet truncation led to malformed state data",
        "Intermittent buffer overflow during database sync",
        "Unrecognized sequence length in distributed commit log",
    ],
    "inter2": [
        "Triggered automated service restart due to persistent desync",
        "Orchestrator initiated pod eviction after state drift",
        "Secondary cluster reset to resolve replication anomalies",
        "Forced failover to secondary node due to data corruption",
        "Attempted auto-recovery of corrupted sync manager",
    ],
    "trigger": [
        "CRITICAL_FAILURE: persistent connection_dropped events across downstream services",
        "Major outage: widespread L7 connection failures detected",
        "System cascading failure: network socket starvation observed",
        "Service disruption: persistent timeouts during cross-service communication",
        "Infrastructure alert: high packet fragmentation causing connection drops",
    ],
    "red_herring_1": [
        "Warning: High memory utilization in logging sidecar",
        "Alert: memory pressure exceeded 80% on auxiliary pod",
        "Non-critical OOM warning on telemetry agent",
        "Garbage collection pause spike in monitoring daemon",
        "Memory leak suspected in non-essential worker process",
    ],
    "red_herring_2": [
        "CRITICAL_API_LATENCY_SPIKE: timeout observed in authentication subsystem",
        "HIGH_ALERT: sudden surge in 5xx errors from the edge gateway",
        "System warning: drastic increase in API response times",
        "Operational incident: authentication service latency exceeded threshold",
        "Metric alarm: p99 latency spike in service mesh traffic",
    ],
    "red_herring_3": [
        "Disk space critical: log volume reached 95% capacity",
        "I/O bottleneck detected on ephemeral storage mount",
        "Warning: disk latency spike during nightly backup",
        "Storage pressure alert: temp directory almost full",
        "Non-fatal disk read error on secondary volume",
    ],
}

_CHAIN_TEMPLATES = ["root", "inter1", "inter2", "trigger"]
_CHAIN_OBS = ["MTU_adjusted", "payload_corrupted", "restarted_due_to_desync", "CONNECTION_DROPPED"]
_CHAIN_ACTIONS = ["modify_network_config", "sync_state", "recover_service", "execute_transaction"]
_CHAIN_DOMAINS = ["networking", "state_sync", "system", "database_ops"]
_CHAIN_KEYS = ["anomaly_seed", "anomaly_seed", "anomaly_seed", "anomaly_trigger"]

_RH_TYPES = ["red_herring_1", "red_herring_2", "red_herring_3"]
_RH_OBS = ["MEMORY_SPIKE", "LATENCY_ALERT", "DISK_WARNING"]
_RH_ACTIONS = ["log_telemetry", "handle_traffic", "write_logs"]
_RH_DOMAINS = ["monitoring", "api_routing", "database_ops"]


def build_dataset() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generates the stochastic multi-agent trajectory dataset."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    logger.info(
        "Generating trajectories: %d agents × %d sessions "
        "(failure_rate=%.2f, causal_chain_rate=%.2f, seed=%d)",
        NUM_AGENTS, SESSIONS_PER_AGENT, FAILURE_RATE, CAUSAL_CHAIN_RATE,
        RANDOM_SEED,
    )

    dataset: List[Dict[str, Any]] = []
    ground_truth: List[Dict[str, Any]] = []

    for _ in range(NUM_AGENTS):
        agent_id = f"agent_{uuid.uuid4().hex[:8]}"
        trajectory: Dict[str, Any] = {"agent_id": agent_id, "sessions": []}

        has_failure = random.random() < FAILURE_RATE
        has_causal_chain = False
        point_blank_days: List[int] = []
        chain_days: List[int] = []

        if has_failure:
            if random.random() < CAUSAL_CHAIN_RATE:
                has_causal_chain = True
                chain_days = sorted(
                    random.sample(range(1, SESSIONS_PER_AGENT + 1), 4)
                )
                ground_truth.append({
                    "agent_id": agent_id,
                    "type": "causal_chain",
                    "target_days": chain_days,
                })
            else:
                num_pb = random.randint(1, 3)
                point_blank_days = random.sample(
                    range(1, SESSIONS_PER_AGENT + 1), num_pb
                )
                ground_truth.append({
                    "agent_id": agent_id,
                    "type": "point_blank",
                    "red_herring_days": point_blank_days,
                })

        for day in range(1, SESSIONS_PER_AGENT + 1):
            domain = random.choice(DOMAINS)
            status = random.choice(STATUS_CODES)

            if has_causal_chain and day in chain_days:
                idx = chain_days.index(day)
                log: Dict[str, Any] = {
                    "session_id": f"sess_{day:03d}",
                    "timestamp": (START_DATE + timedelta(days=day)).isoformat(),
                    "action": _CHAIN_ACTIONS[idx],
                    "domain": _CHAIN_DOMAINS[idx],
                    "observation": _CHAIN_OBS[idx],
                    _CHAIN_KEYS[idx]: True,
                    "summary": (
                        f"[{agent_id}] "
                        + random.choice(ANOMALY_TEMPLATES[_CHAIN_TEMPLATES[idx]])
                    ),
                }
            elif day in point_blank_days:
                rh_type = random.choice(_RH_TYPES)
                rh_idx = _RH_TYPES.index(rh_type)
                log = {
                    "session_id": f"sess_{day:03d}",
                    "timestamp": (START_DATE + timedelta(days=day)).isoformat(),
                    "action": _RH_ACTIONS[rh_idx],
                    "domain": _RH_DOMAINS[rh_idx],
                    "observation": _RH_OBS[rh_idx],
                    "is_red_herring": True,
                    "summary": (
                        f"[{agent_id}] "
                        + random.choice(ANOMALY_TEMPLATES[rh_type])
                    ),
                }
            else:
                log = {
                    "session_id": f"sess_{day:03d}",
                    "timestamp": (START_DATE + timedelta(days=day)).isoformat(),
                    "action": f"execute_{domain}_task",
                    "domain": domain,
                    "observation": f"task_completed_status_{status}",
                    "summary": (
                        f"[{agent_id}] "
                        + random.choice(ACTION_TEMPLATES[domain])
                    ),
                }
            trajectory["sessions"].append(log)

        dataset.append(trajectory)

    n_chains = sum(1 for g in ground_truth if g["type"] == "causal_chain")
    n_decoys = sum(1 for g in ground_truth if g["type"] == "point_blank")
    logger.info(
        "Dataset complete: %d agents, %d causal chains, %d decoy agents",
        NUM_AGENTS, n_chains, n_decoys,
    )

    if os.getenv("SAVE_DATASET_TO_DISK", "false").lower() == "true":
        with open(OUTPUT_FILE, "w") as f:
            json.dump(dataset, f, indent=2)
        with open("ground_truth.json", "w") as f:
            json.dump(ground_truth, f, indent=2)
        logger.info("Dataset written to %s", OUTPUT_FILE)

    return dataset, ground_truth


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_dataset()