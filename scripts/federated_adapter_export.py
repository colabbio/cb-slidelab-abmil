#!/usr/bin/env python3
"""Adapter-only federated delta export with L2 norm clipping and optional DP noise
for GatedAttentionMIL and MammothProjection layers (CB-SPEC-081 Batch 2).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Dict, Iterable, List, Tuple

ADAPTER_LAYER_PREFIXES = ("attention.", "classifier.", "mammoth_projection.", "lora_")


def extract_adapter_delta(
    base_state: Dict[str, List[float]],
    updated_state: Dict[str, List[float]],
    prefixes: Tuple[str, ...] = ADAPTER_LAYER_PREFIXES,
) -> Dict[str, List[float]]:
    """Return parameter deltas strictly for trainable adapter/head layers."""
    deltas: Dict[str, List[float]] = {}
    for key, updated_vals in updated_state.items():
        if not any(key.startswith(p) for p in prefixes):
            continue
        base_vals = base_state.get(key)
        if base_vals is None or len(base_vals) != len(updated_vals):
            raise ValueError(f"Mismatched or missing base parameter for adapter layer {key}")
        deltas[key] = [float(u) - float(b) for u, b in zip(updated_vals, base_vals)]
    return deltas


def clip_l2_norm(deltas: Dict[str, List[float]], max_grad_norm: float) -> Tuple[Dict[str, List[float]], float, bool]:
    """Clip the global L2 norm of all adapter delta vectors to max_grad_norm."""
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be > 0")
    total_sq = sum(v * v for vec in deltas.values() for v in vec)
    norm = math.sqrt(total_sq)
    if norm <= max_grad_norm or norm == 0.0:
        return {k: list(v) for k, v in deltas.items()}, norm, False

    scale = max_grad_norm / norm
    clipped = {k: [v * scale for v in vec] for k, vec in deltas.items()}
    return clipped, max_grad_norm, True


def export_adapter_package(
    study_id: str,
    node_id: str,
    base_state: Dict[str, List[float]],
    updated_state: Dict[str, List[float]],
    max_grad_norm: float = 1.0,
    dp_epsilon: float | None = None,
    dp_delta: float = 1e-5,
) -> dict:
    """Extract adapter-only delta, clip L2 norm, optionally add Gaussian DP noise, and compute SHA-256."""
    raw_deltas = extract_adapter_delta(base_state, updated_state)
    clipped, effective_norm, was_clipped = clip_l2_norm(raw_deltas, max_grad_norm)

    if dp_epsilon is not None and dp_epsilon > 0:
        sigma = (max_grad_norm * math.sqrt(2.0 * math.log(1.25 / dp_delta))) / dp_epsilon
        rng = random.Random()
        clipped = {
            k: [v + rng.gauss(0.0, sigma) for v in vec]
            for k, vec in clipped.items()
        }

    canonical = json.dumps({"studyId": study_id, "nodeId": node_id, "deltas": clipped}, sort_keys=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "studyId": study_id,
        "nodeId": node_id,
        "adapterLayers": sorted(clipped.keys()),
        "l2Norm": effective_norm,
        "wasClipped": was_clipped,
        "dpEpsilon": dp_epsilon,
        "sha256": digest,
        "deltas": clipped,
    }
