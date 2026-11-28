#!/usr/bin/env bash
# 5-Minute Standalone Open-Science Quickstart: MedVFS + SlideLab + ABMIL
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VFS_MOUNT="${VFS_MOUNT:-/tmp/medvfs-quickstart}"
WORK_DIR="${WORK_DIR:-/tmp/cb-slidelab-abmil-work}"

echo "==> [ColabBio Quickstart] Running standalone SlideLab + ABMIL pipeline..."
echo "    Repository: ${REPO_DIR}"
echo "    VFS Mount:  ${VFS_MOUNT}"

mkdir -p "${VFS_MOUNT}"
cd "${REPO_DIR}"

nextflow run main.nf \
  -profile standalone \
  -work-dir "${WORK_DIR}" \
  --vfs_mount "${VFS_MOUNT}" \
  --cohort_csv "${REPO_DIR}/conf/test_cohort.csv" \
  --enable_platform_mlops false \
  --enable_omero_sync false

echo "==> [ColabBio Quickstart] Standalone pipeline completed successfully!"
