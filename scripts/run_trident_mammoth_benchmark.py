#!/usr/bin/env python3
"""
Unified 4-Axis Encoder-Matched Benchmark Runner for SlideLab, TRIDENT, MAMMOTH, and TITAN.

Eliminates the encoder-vs-extractor confounder by evaluating SlideLab (QC ± Macenko,
zero-disk MedVFS streaming) and TRIDENT (Otsu / HEST) across identical foundation
encoders (resnet50, uni_v1, conch_v1_5, h_optimus_0) and MIL / slide heads
(abmil, mammoth, titan), reporting:
  1. Preprocessing & QC (extractor, segmenter, encoder, avg_tiles)
  2. Systems Performance (wall_seconds, disk_written_mb, peak_rss_mb, peak_vram_mb)
  3. Training Accuracy, Calibration & PAC (roc_auc, f1_score, ece, brier_score, pac_certainty, pac_p99_p1_gap)
  4. Interoperability & Governance (embedding_dim, projection_backend, h5_titan_compat, license_tier)
"""

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import time


ENCODER_LICENSES = {
    "resnet50": "Apache-2.0 / BSD-3",
    "embeddinggemma_bio": "Apache-2.0 / Gemma-Terms",
    "h_optimus_0": "CC-BY-NC-ND-4.0 (Research)",
    "uni_v1": "CC-BY-NC-ND-4.0 (MahmoodLab)",
    "uni_v2": "CC-BY-NC-ND-4.0 (MahmoodLab)",
    "conch_v1_5": "CC-BY-NC-ND-4.0 (MahmoodLab)",
    "virchow": "CC-BY-NC-ND-4.0",
}


def resolve_python_bin(project_dir: str, override: str = "") -> str:
    if override:
        return override
    for candidate in (
        os.path.abspath(os.path.join(project_dir, "..", "WSI_MIL", ".venv", "bin", "python")),
        os.path.expanduser("~/bench-venv/bin/python"),
    ):
        if os.path.exists(candidate):
            return candidate
    return "python3"


def resolve_license_tier(extractor: str, encoder: str, mil_mode: str) -> str:
    enc_lic = ENCODER_LICENSES.get(encoder, "Custom")
    if extractor == "trident" or mil_mode in ("mammoth", "titan") or "CC-BY-NC" in enc_lic:
        return f"Academic-NC ({enc_lic})"
    return f"Permissive ({enc_lic})"


def build_matrix(preset: str, encoders_filter: list[str] | None = None) -> list[tuple[str, str, str, str, bool]]:
    """Return tuples of (extractor, segmenter_label, encoder, mil_mode, macenko_norm)."""
    if preset == "smoke":
        cells = [
            ("slidelab", "otsu_qc_macenko", "uni_v1", "abmil", True),
            ("slidelab", "otsu_qc_macenko", "uni_v1", "mammoth", True),
            ("trident", "hest", "uni_v1", "abmil", False),
            ("trident", "hest", "uni_v1", "mammoth", False),
            ("slidelab", "otsu_qc_macenko", "conch_v1_5", "titan", True),
            ("trident", "hest", "conch_v1_5", "titan", False),
        ]
    else:
        # Full encoder-controlled factorial matrix for Paper 1 (SlideLab) & Paper 2 (PAC)
        encoders = ["resnet50", "uni_v1", "conch_v1_5", "h_optimus_0"]
        cells = []
        for enc in encoders:
            for mil in ("abmil", "mammoth"):
                cells.append(("slidelab", "otsu_qc_macenko", enc, mil, True))
                cells.append(("slidelab", "otsu_qc_only", enc, mil, False))
                cells.append(("trident", "hest", enc, mil, False))
        # Slide-level TITAN interoperability across both SlideLab+MedVFS and TRIDENT
        cells.append(("slidelab", "otsu_qc_macenko", "conch_v1_5", "titan", True))
        cells.append(("trident", "hest", "conch_v1_5", "titan", False))

    if encoders_filter:
        allowed = {e.strip() for e in encoders_filter if e.strip()}
        cells = [c for c in cells if c[2] in allowed]
    return cells


def aggregate_slide_metrics(cell_work: str) -> dict:
    slide_files = glob.glob(os.path.join(cell_work, "*", "*", "metrics", "*_metrics.json"))
    if not slide_files:
        return {"avg_tiles": "-", "disk_written_mb": "-", "ext_rss_mb": 0.0, "ext_vram_mb": 0.0}

    # Deduplicate by patient filename keeping newest work dir
    by_name: dict[str, str] = {}
    for path in slide_files:
        bn = os.path.basename(path)
        if bn not in by_name or os.path.getmtime(path) > os.path.getmtime(by_name[bn]):
            by_name[bn] = path

    tiles = []
    total_bytes = 0
    max_rss = 0.0
    max_vram = 0.0
    for path in by_name.values():
        try:
            with open(path, "r", encoding="utf-8") as mf:
                data = json.load(mf)
            if isinstance(data.get("tiles_processed"), (int, float)):
                tiles.append(float(data["tiles_processed"]))
            total_bytes += int(data.get("disk_bytes_written", 0))
            max_rss = max(max_rss, float(data.get("peak_rss_mb", 0.0)))
            max_vram = max(max_vram, float(data.get("peak_vram_mb", 0.0)))
        except Exception:
            pass

    return {
        "avg_tiles": round(sum(tiles) / len(tiles), 1) if tiles else "-",
        "disk_written_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "ext_rss_mb": max_rss,
        "ext_vram_mb": max_vram,
    }


def run_matrix_cell(
    project_dir: str,
    nextflow_bin: str,
    profile: str,
    cohort_csv: str,
    vfs_mount: str,
    extractor: str,
    segmenter: str,
    encoder: str,
    mil_mode: str,
    macenko_norm: bool,
    epochs: int,
    work_root: str,
    python_bin: str,
    device: str,
) -> dict:
    cell_name = f"{extractor}__{segmenter}__{encoder}__{mil_mode}"
    cell_work = os.path.join(work_root, cell_name)
    os.makedirs(cell_work, exist_ok=True)

    trident_seg = segmenter if extractor == "trident" else "otsu"
    cmd = [
        nextflow_bin,
        "run",
        os.path.join(project_dir, "main.nf"),
        "-profile",
        profile,
        "-w",
        cell_work,
        "--vfs_mount",
        vfs_mount,
        "--cohort_csv",
        cohort_csv,
        "--extractor",
        extractor,
        "--slidelab_encoder",
        encoder,
        "--macenko_norm",
        "true" if macenko_norm else "false",
        "--trident_segmenter",
        trident_seg,
        "--trident_encoder",
        encoder,
        "--mil_mode",
        mil_mode,
        "--epochs",
        str(epochs),
        "--python_bin",
        python_bin,
        "--device",
        device,
    ]
    start = time.time()
    proc = subprocess.run(cmd, cwd=project_dir, capture_output=True, text=True, check=False)
    wall_s = round(time.time() - start, 2)

    train_metrics = {}
    metric_files = glob.glob(os.path.join(cell_work, "*", "*", "output", "training_metrics.json"))
    if metric_files:
        latest = max(metric_files, key=os.path.getmtime)
        try:
            with open(latest, "r", encoding="utf-8") as mf:
                train_metrics = json.load(mf)
        except Exception:
            pass

    slide_agg = aggregate_slide_metrics(cell_work)
    peak_rss = max(
        float(slide_agg["ext_rss_mb"]),
        float(train_metrics.get("peak_rss_mb", 0.0) or 0.0),
    )
    peak_vram = max(
        float(slide_agg["ext_vram_mb"]),
        float(train_metrics.get("peak_vram_mb", 0.0) or 0.0),
    )

    return {
        "cell": cell_name,
        "extractor": extractor,
        "segmenter": segmenter,
        "encoder": encoder,
        "mil_mode": mil_mode,
        "projection_backend": train_metrics.get("projection_backend", mil_mode),
        "status": "PASS" if proc.returncode == 0 else f"FAIL({proc.returncode})",
        "wall_seconds": wall_s,
        "samples": train_metrics.get("samples", "-"),
        "avg_tiles": slide_agg["avg_tiles"],
        "disk_written_mb": slide_agg["disk_written_mb"],
        "peak_rss_mb": round(peak_rss, 2) if peak_rss > 0 else "-",
        "peak_vram_mb": round(peak_vram, 2),
        "roc_auc": train_metrics.get("roc_auc", "-"),
        "f1_score": train_metrics.get("f1_score", "-"),
        "ece": train_metrics.get("ece", "-"),
        "brier_score": train_metrics.get("brier_score", "-"),
        "pac_certainty": train_metrics.get("pac_certainty", "-"),
        "pac_p99_p1_gap": train_metrics.get("pac_p99_p1_gap", "-"),
        "embedding_dim": train_metrics.get("embedding_dim", "-"),
        "h5_titan_compat": "YES" if encoder == "conch_v1_5" else "ADAPTER_REQ",
        "license_tier": resolve_license_tier(extractor, encoder, mil_mode),
    }


def write_reports(rows: list[dict], out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "benchmark_summary.csv")
    md_path = os.path.join(out_dir, "benchmark_summary.md")

    fieldnames = [
        "cell",
        "extractor",
        "segmenter",
        "encoder",
        "mil_mode",
        "projection_backend",
        "status",
        "wall_seconds",
        "samples",
        "avg_tiles",
        "disk_written_mb",
        "peak_rss_mb",
        "peak_vram_mb",
        "roc_auc",
        "f1_score",
        "ece",
        "brier_score",
        "pac_certainty",
        "pac_p99_p1_gap",
        "embedding_dim",
        "h5_titan_compat",
        "license_tier",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("# SlideLab / TRIDENT / MAMMOTH / TITAN 4-Axis Encoder-Matched Benchmark\n\n")
        mf.write(
            "| Extractor | QC / Segmenter | Encoder | MIL / Head | Backend | Status | "
            "Wall (s) | Avg Tiles | Disk (MB) | Peak RSS (MB) | ROC AUC | F1 | ECE | Brier | "
            "PAC | PAC P99-P1 | Dim | TITAN H5 | License |\n"
        )
        mf.write("|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|\n")
        for r in rows:
            mf.write(
                f"| {r['extractor']} | {r['segmenter']} | {r['encoder']} | {r['mil_mode']} | "
                f"{r['projection_backend']} | {r['status']} | {r['wall_seconds']} | {r['avg_tiles']} | "
                f"{r['disk_written_mb']} | {r['peak_rss_mb']} | {r['roc_auc']} | {r['f1_score']} | "
                f"{r['ece']} | {r['brier_score']} | {r['pac_certainty']} | {r['pac_p99_p1_gap']} | "
                f"{r['embedding_dim']} | {r['h5_titan_compat']} | {r['license_tier']} |\n"
            )
    return csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="ColabBio 4-Axis Encoder-Matched Benchmark Runner")
    parser.add_argument("--project-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    parser.add_argument("--nextflow-bin", default=shutil.which("nextflow") or "/home/jmolmo/bin/nextflow")
    parser.add_argument("--profile", default="standalone")
    parser.add_argument("--preset", choices=["smoke", "paper_matrix"], default="paper_matrix")
    parser.add_argument("--encoders", default="", help="Optional comma-separated encoder filter (e.g., uni_v1,conch_v1_5)")
    parser.add_argument("--epochs", type=int, default=0, help="Override MIL epochs (default: 20 for smoke, 100 for paper_matrix)")
    parser.add_argument("--cohort-csv", default="conf/test_cohort.csv")
    parser.add_argument("--vfs-mount", default="/data/vfs")
    parser.add_argument("--output-dir", default="/tmp/cb_dual_benchmark")
    parser.add_argument("--work-root", default="/tmp/cb_dual_benchmark_work")
    parser.add_argument("--python-bin", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    enc_filter = [e for e in args.encoders.split(",") if e.strip()] if args.encoders else None
    matrix = build_matrix(args.preset, enc_filter)
    epochs = args.epochs if args.epochs > 0 else (20 if args.preset == "smoke" else 100)

    python_bin = resolve_python_bin(args.project_dir, args.python_bin)
    rows = []
    for extractor, segmenter, encoder, mil_mode, macenko_norm in matrix:
        print(
            f"==> Running cell: extractor={extractor}, segmenter={segmenter}, "
            f"encoder={encoder}, mil_mode={mil_mode}, macenko={macenko_norm}"
        )
        row = run_matrix_cell(
            project_dir=args.project_dir,
            nextflow_bin=args.nextflow_bin,
            profile=args.profile,
            cohort_csv=args.cohort_csv,
            vfs_mount=args.vfs_mount,
            extractor=extractor,
            segmenter=segmenter,
            encoder=encoder,
            mil_mode=mil_mode,
            macenko_norm=macenko_norm,
            epochs=epochs,
            work_root=args.work_root,
            python_bin=python_bin,
            device=args.device,
        )
        print(
            f"    status={row['status']} ({row['wall_seconds']}s) backend={row['projection_backend']} "
            f"AUC={row['roc_auc']} ECE={row['ece']} PAC={row['pac_certainty']} ΔPAC={row['pac_p99_p1_gap']}"
        )
        rows.append(row)

    csv_path, md_path = write_reports(rows, args.output_dir)
    print(f"==> Benchmark complete. Summary written to:\n    CSV: {csv_path}\n    MD:  {md_path}")

    if not args.keep_work and os.path.exists(args.work_root):
        shutil.rmtree(args.work_root, ignore_errors=True)

    failed = [r for r in rows if not str(r["status"]).startswith("PASS")]
    if failed:
        raise SystemExit(f"{len(failed)} benchmark cell(s) failed.")


if __name__ == "__main__":
    main()
