#!/usr/bin/env bash
# ============================================================
# Container entrypoint: checks the mounted dataset and starts the training.
# The dataset is NOT built here; it must be mounted at ${DATA_DIR} (see
# docker-compose.yml, DATASET_DIR). Extra arguments are passed on to
# train.py, e.g.:  docker compose run --rm train --epochs 50
# NPROC > 1 starts the training with torchrun, one process per GPU.
# ============================================================
set -euo pipefail
cd /app

DATA_DIR="${DATA_DIR:-/data}"
CONFIG="${CONFIG:-examples/quick_start/train.toml}"
# Overrides [training].device of the TOML: "auto" = cuda if visible, else cpu.
DEVICE="${DEVICE:-auto}"
# Training processes (data parallel, docs/guides/training.md#several-gpus).
NPROC="${NPROC:-1}"
if ! [[ "${NPROC}" =~ ^[0-9]+$ ]] || [ "${NPROC}" -lt 1 ]; then
  echo "[entrypoint] ERROR: NPROC must be a whole number >= 1, got '${NPROC}'."
  exit 1
fi

echo "[entrypoint] torch/GPU check:"
NPROC="${NPROC}" DEVICE="${DEVICE}" python3 - <<'PY'
import os

import torch

print(f"  torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    gpus = torch.cuda.device_count()
    for i in range(gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} "
              f"({torch.cuda.get_device_properties(i).total_memory/1024**3:.1f} GB)")
    nproc = int(os.environ["NPROC"])
    if nproc > gpus and os.environ["DEVICE"] != "cpu":
        print(f"  ERROR: NPROC={nproc}, but {gpus} GPU(s) visible: one process per GPU.")
        raise SystemExit(1)
else:
    print("  WARNING: no GPU visible — container started without GPU access (--gpus all)?")
PY

missing=0
for f in dataset.db metadata.json normalizer.json; do
  if [ ! -f "${DATA_DIR}/${f}" ]; then
    echo "[entrypoint] ERROR: ${DATA_DIR}/${f} is missing."
    missing=1
  fi
done
if [ "${missing}" -ne 0 ]; then
  echo "[entrypoint] No valid dataset mounted at ${DATA_DIR}."
  echo "             Set the host folder via DATASET_DIR, e.g.:"
  echo "               DATASET_DIR=/path/to/dataset docker compose up"
  exit 1
fi
echo "[entrypoint] Using the dataset at ${DATA_DIR}"

args=(train/train.py --config "${CONFIG}" --data-dir "${DATA_DIR}" --device "${DEVICE}" "$@")
if [ "${NPROC}" -gt 1 ]; then
  launcher=(torchrun --standalone --nproc_per_node="${NPROC}")
else
  launcher=(python3)
fi
echo "[entrypoint] Starting training: ${launcher[*]} ${args[*]}"
exec "${launcher[@]}" "${args[@]}"
