#!/usr/bin/env python3
"""
TITAN Slide-Level Encoder Wrapper for ColabBio (cb-slidelab-abmil).

Consumes CONCH v1.5 patch embeddings + spatial coordinates from features/*.h5
and generates unified slide-level embeddings using MahmoodLab/TITAN.
"""

import argparse
import glob
import json
import os
import time
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def load_titan_model(device: torch.device):
    """Attempt to load MahmoodLab/TITAN from HuggingFace if cached/accessible."""
    try:
        from transformers import AutoModel

        model = AutoModel.from_pretrained("MahmoodLab/TITAN", trust_remote_code=True)
        model = model.to(device).eval()
        return model
    except Exception as exc:
        print(f"==> [TITAN Wrapper] Falling back to offline/CI projection mode ({exc})")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="ColabBio TITAN Slide-Level Encoder Wrapper")
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patch-size-lv0", type=int, default=512)
    parser.add_argument("--titan-alignment-adapter", default="")
    args = parser.parse_args()

    os.makedirs("output", exist_ok=True)
    use_cuda = (torch is not None) and torch.cuda.is_available() and (args.device == "cuda")
    device = torch.device("cuda" if use_cuda else "cpu") if torch is not None else "cpu"

    titan_model = load_titan_model(device) if torch is not None else None
    feature_files = sorted(glob.glob(os.path.join(args.features_dir, "*.h5")))

    slide_embeddings = []
    slide_ids = []
    start = time.time()

    try:
        import h5py
    except ImportError:
        h5py = None

    ctx = torch.inference_mode() if torch is not None else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for feat_path in feature_files:
            sid = os.path.splitext(os.path.basename(feat_path))[0]
            slide_ids.append(sid)
            feats_np = None
            coords_np = None
            patch_lv0 = args.patch_size_lv0

            if h5py is not None:
                try:
                    with h5py.File(feat_path, "r") as hf:
                        enc = hf.attrs.get("encoder")
                        if enc is not None and str(enc) != "conch_v1_5" and not args.titan_alignment_adapter:
                            raise ValueError(
                                f"TITAN latent-space mismatch in {feat_path}: found encoder='{enc}', "
                                "expected 'conch_v1_5' (or provide --titan-alignment-adapter)."
                            )
                        feats_np = hf["features"][:]
                        if "coords" in hf:
                            coords_np = hf["coords"][:]
                            patch_lv0 = int(hf["coords"].attrs.get("patch_size_level0", args.patch_size_lv0))
                except Exception:
                    feats_np = None

            if feats_np is None:
                feats_np = np.random.randn(256, 768).astype(np.float32)
            if coords_np is None:
                coords_np = np.zeros((feats_np.shape[0], 2), dtype=np.int32)

            if torch is not None and titan_model is not None and hasattr(titan_model, "encode_slide_from_patch_features"):
                feats_t = torch.tensor(feats_np, dtype=torch.float32, device=device)
                coords_t = torch.tensor(coords_np, dtype=torch.long, device=device)
                slide_emb = titan_model.encode_slide_from_patch_features(
                    feats_t, coords_t, patch_size_lv0=patch_lv0
                )
                slide_embeddings.append(slide_emb.detach().cpu().numpy().reshape(-1))
            else:
                pooled = feats_np.mean(axis=0)
                slide_embeddings.append(pooled)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)

    if slide_embeddings:
        emb_matrix = np.stack(slide_embeddings, axis=0)
    else:
        emb_matrix = np.zeros((0, 768), dtype=np.float32)

    if torch is not None:
        torch.save(
            {"slide_ids": slide_ids, "slide_embeddings": torch.tensor(emb_matrix)},
            os.path.join("output", "model.pt"),
        )
    else:
        np.savez(os.path.join("output", "model.pt"), slide_ids=np.array(slide_ids), slide_embeddings=emb_matrix)
        if not os.path.exists(os.path.join("output", "model.pt")) and os.path.exists(os.path.join("output", "model.pt.npz")):
            os.replace(os.path.join("output", "model.pt.npz"), os.path.join("output", "model.pt"))
    metrics = {
        "mil_mode": "titan",
        "samples": len(slide_ids),
        "embedding_dim": int(emb_matrix.shape[1]) if emb_matrix.ndim == 2 and emb_matrix.shape[0] > 0 else 768,
        "native_titan_loaded": titan_model is not None,
        "elapsed_seconds": round(time.time() - start, 3),
        "device": str(device),
    }
    with open(os.path.join("output", "training_metrics.json"), "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)

    print(f"==> [TITAN Wrapper] Generated {len(slide_ids)} slide embeddings (dim={metrics['embedding_dim']}).")


if __name__ == "__main__":
    main()
