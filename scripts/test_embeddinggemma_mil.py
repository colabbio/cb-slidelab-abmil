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
    print("SLIDELAB_EMBEDDINGGEMMA_TESTS_OK")


if __name__ == "__main__":
    test_embeddinggemma_mrl_and_guards()
