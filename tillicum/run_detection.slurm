#!/bin/bash
# QuakeXNet continuous detection on one GPU node.
#
# NOT TESTED ON TILLICUM. Every line marked "VERIFY" is a placeholder written from generic Slurm usage, not from the
# Tillicum documentation; check it before the first submission (account/partition/QOS names, GPU request syntax,
# how conda or modules are loaded). The python commands themselves were tested on a UW GPU server and on CPU.
#
# Submit from the repo root:   sbatch tillicum/run_detection.slurm
#SBATCH --job-name=quakexnet-detect
#SBATCH --account=CHANGE_ME          # VERIFY: your Tillicum account / allocation
#SBATCH --partition=CHANGE_ME        # VERIFY: GPU partition name
#SBATCH --gpus=1                     # VERIFY: GPU request syntax on Tillicum (--gpus vs --gres=gpu:1)
#SBATCH --cpus-per-task=8            # I/O threads read and clean waveforms while the GPU works
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm-%j.log

set -euo pipefail
# VERIFY: how conda is made available on Tillicum (module load ..., or a conda install in your home/project space)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate quakexnet

START=${START:-2020-07-28}
END=${END:-2020-07-31}
OUT=${OUT:-$PWD/outputs/detections}
WEIGHTS=${WEIGHTS:-}                 # empty = v3 (the catalog detector); models/quakexnet/base.pt.v13 needs VELOCITY=1

EXTRA=()
if [ -n "$WEIGHTS" ]; then EXTRA+=(--weights "$WEIGHTS"); fi
if [ "${VELOCITY:-0}" = "1" ]; then EXTRA+=(--velocity); fi

cd src
python -c "import torch; print('cuda available:', torch.cuda.is_available())"
python daily_detection_gpu.py --start "$START" --end "$END" --out "$OUT" \
    --station_file stations_rainier16.json --io_threads "${SLURM_CPUS_PER_TASK:-4}" "${EXTRA[@]}"
python associate_catalog.py --det "$OUT" --out "$OUT/catalog" --no_merge --workers "${SLURM_CPUS_PER_TASK:-4}"
