#!/usr/bin/env python3
"""
Unified Dual Benchmark Runner for SlideLab, TRIDENT, MAMMOTH, and TITAN.

Orchestrates Nextflow runs across extractor modes (slidelab, trident) and
MIL/slide-encoder modes (abmil, mammoth, titan), collecting wall-clock time,
feature dimensions, and training metrics into CSV + Markdown summary tables.
"""

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import time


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
    work_root: str,
    python_bin: str,
    device: str,
) -> dict:
    cell_name = f"{extractor}__{segmenter}__{encoder}__{mil_mode}"
    cell_work = os.path.join(work_root, cell_name)
    os.makedirs(cell_work, exist_ok=True)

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
        "--trident_segmenter",
        segmenter,
        "--trident_encoder",
        encoder,
        "--mil_mode",
        mil_mode,
        "--python_bin",
        python_bin,
        "--device",
        device,
    ]
    start = time.time()
    proc = subprocess.run(cmd, cwd=project_dir, capture_output=True, text=True, check=False)
    wall_s = round(time.time() - start, 2)

    # Locate latest training_metrics.json inside cell_work if emitted
    train_metrics = {}
    metric_files = glob.glob(os.path.join(cell_work, "*", "*", "output", "training_metrics.json"))
    if metric_files:
        latest = max(metric_files, key=os.path.getmtime)
        try:
            with open(latest, "r", encoding="utf-8") as mf:
                train_metrics = json.load(mf)
        except Exception:
            pass

    return {
        "cell": cell_name,
        "extractor": extractor,
        "segmenter": segmenter if extractor == "trident" else "otsu_he_macenko",
        "encoder": encoder,
        "mil_mode": mil_mode,
        "status": "PASS" if proc.returncode == 0 else f"FAIL({proc.returncode})",
        "wall_seconds": wall_s,
        "samples": train_metrics.get("samples", "-"),
        "roc_auc": train_metrics.get("roc_auc", "-"),
        "f1_score": train_metrics.get("f1_score", "-"),
        "pac_certainty": train_metrics.get("pac_certainty", "-"),
        "embedding_dim": train_metrics.get("embedding_dim", "-"),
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
        "status",
        "wall_seconds",
        "samples",
        "roc_auc",
        "f1_score",
        "pac_certainty",
        "embedding_dim",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("# SlideLab / TRIDENT / MAMMOTH / TITAN Benchmark Summary\n\n")
        mf.write("| Extractor | Segmenter | Encoder | MIL Mode | Status | Wall (s) | Samples | ROC AUC | F1 | PAC | Emb Dim |\n")
        mf.write("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            mf.write(
                f"| {r['extractor']} | {r['segmenter']} | {r['encoder']} | {r['mil_mode']} | "
                f"{r['status']} | {r['wall_seconds']} | {r['samples']} | {r['roc_auc']} | "
                f"{r['f1_score']} | {r['pac_certainty']} | {r['embedding_dim']} |\n"
            )
    return csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="ColabBio Dual Benchmark Runner")
    parser.add_argument("--project-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    parser.add_argument("--nextflow-bin", default=shutil.which("nextflow") or "/home/jmolmo/bin/nextflow")
    parser.add_argument("--profile", default="standalone")
    parser.add_argument("--cohort-csv", default="conf/test_cohort.csv")
    parser.add_argument("--vfs-mount", default="/data/vfs")
    parser.add_argument("--output-dir", default="/tmp/cb_dual_benchmark")
    parser.add_argument("--work-root", default="/tmp/cb_dual_benchmark_work")
    parser.add_argument("--python-bin", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args()

    matrix = [
        ("slidelab", "otsu", "resnet50", "abmil"),
        ("slidelab", "otsu", "resnet50", "mammoth"),
        ("trident", "hest", "uni_v1", "abmil"),
        ("trident", "hest", "uni_v1", "mammoth"),
        ("trident", "hest", "conch_v1_5", "titan"),
    ]

    python_bin = resolve_python_bin(args.project_dir, args.python_bin)
    rows = []
    for extractor, segmenter, encoder, mil_mode in matrix:
        print(f"==> Running benchmark cell: extractor={extractor}, segmenter={segmenter}, encoder={encoder}, mil_mode={mil_mode}")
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
            work_root=args.work_root,
            python_bin=python_bin,
            device=args.device,
        )
        rows.append(row)
        print(f"    -> {row['status']} in {row['wall_seconds']}s")

    csv_path, md_path = write_reports(rows, args.output_dir)
    if not args.keep_work and os.path.exists(args.work_root):
        shutil.rmtree(args.work_root, ignore_errors=True)

    print(f"\nBenchmark reports written:\n  CSV: {csv_path}\n  MD:  {md_path}")


if __name__ == "__main__":
    main()
