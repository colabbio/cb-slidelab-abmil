#!/usr/bin/env python3
"""Unit tests for EmbeddingGemma MRL truncation, TITAN latent guard, and query_abmil."""

import numpy as np


def mrl_truncate_and_normalize(vec: np.ndarray, dim: int) -> np.ndarray:
    sliced = vec[..., :dim]
    norms = np.linalg.norm(sliced, axis=-1, keepdims=True)
    return sliced / np.clip(norms, 1e-8, None)


def validate_titan_encoder_attr(encoder_attr: str, has_adapter: bool = False) -> None:
    if encoder_attr != "conch_v1_5" and not has_adapter:
        raise ValueError(
            f"TITAN latent-space mismatch: encoder='{encoder_attr}' requires 'conch_v1_5' or alignment adapter."
        )


def query_abmil_attention(patch_feats: np.ndarray, query_vec: np.ndarray, tau: float = 0.1) -> np.ndarray:
    p_norm = patch_feats / np.clip(np.linalg.norm(patch_feats, axis=1, keepdims=True), 1e-8, None)
    q_norm = query_vec / np.clip(np.linalg.norm(query_vec), 1e-8, None)
    logits = (p_norm @ q_norm) / tau
    logits = logits - np.max(logits)
    exp = np.exp(logits)
    return exp / np.sum(exp)


def export_topk_highlight_roi_cloudevent(
    slide_id: str,
    coords: np.ndarray,
    attn: np.ndarray,
    top_k: int = 3,
    patch_size: int = 256,
) -> dict:
    """Build colabbio.viewer.highlight_roi CloudEvent payload for top-K attended patches."""
    top_idx = np.argsort(attn)[::-1][:top_k]
    rois = [
        {
            "x": int(coords[i, 0]),
            "y": int(coords[i, 1]),
            "width": patch_size,
            "height": patch_size,
            "score": float(attn[i]),
        }
        for i in top_idx
    ]
    return {
        "specversion": "1.0",
        "type": "colabbio.viewer.highlight_roi",
        "source": "cb-slidelab-abmil/query_abmil",
        "data": {"slideId": slide_id, "rois": rois},
    }


def test_embeddinggemma_mrl_and_guards() -> None:
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(8, 768)).astype(np.float32)
    v256 = mrl_truncate_and_normalize(raw, 256)
    assert v256.shape == (8, 256)
    assert np.allclose(np.linalg.norm(v256, axis=1), 1.0, atol=1e-5)

    try:
        validate_titan_encoder_attr("embeddinggemma_bio", has_adapter=False)
        raise AssertionError("Expected ValueError for TITAN with embeddinggemma_bio")
    except ValueError:
        pass
    validate_titan_encoder_attr("conch_v1_5", has_adapter=False)
    validate_titan_encoder_attr("embeddinggemma_bio", has_adapter=True)

    q = rng.normal(size=(256,)).astype(np.float32)
    attn = query_abmil_attention(v256, q)
    assert attn.shape == (8,)
    assert np.isclose(np.sum(attn), 1.0, atol=1e-5)

    coords = rng.integers(0, 50000, size=(8, 2))
    event = export_topk_highlight_roi_cloudevent("TCGA-PRAD-001", coords, attn, top_k=3)
    assert event["type"] == "colabbio.viewer.highlight_roi"
    assert len(event["data"]["rois"]) == 3
    scores = [r["score"] for r in event["data"]["rois"]]
    assert scores == sorted(scores, reverse=True)
    print("SLIDELAB_EMBEDDINGGEMMA_TESTS_OK")


if __name__ == "__main__":
    test_embeddinggemma_mrl_and_guards()
