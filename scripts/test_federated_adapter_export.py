#!/usr/bin/env python3
"""Unit tests for CB-SPEC-081 adapter-only export and L2 clipping."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from federated_adapter_export import export_adapter_package


def test_adapter_only_export_and_l2_clipping() -> None:
    base = {
        "backbone.layer1.weight": [1.0, 2.0, 3.0],
        "attention.V.weight": [0.0, 0.0],
        "mammoth_projection.0.weight": [0.0, 0.0],
    }
    updated = {
        "backbone.layer1.weight": [9.0, 9.0, 9.0],  # Must be excluded!
        "attention.V.weight": [3.0, 0.0],
        "mammoth_projection.0.weight": [0.0, 4.0],
    }
    pkg = export_adapter_package("study-prad-fed", "hospital-a", base, updated, max_grad_norm=1.0)
    assert pkg["adapterLayers"] == ["attention.V.weight", "mammoth_projection.0.weight"]
    assert "backbone.layer1.weight" not in pkg["deltas"]
    assert pkg["wasClipped"] is True
    assert math.isclose(pkg["l2Norm"], 1.0, rel_tol=1e-6)
    assert len(pkg["sha256"]) == 64
    print("[PASS] Adapter-only export excluded backbone and clipped L2 norm to 1.0")


if __name__ == "__main__":
    test_adapter_only_export_and_l2_clipping()
