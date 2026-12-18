#!/bin/bash
#
# One clinical participant of compute_deviation_maps.py on a DIPC compute node (Atlas EDR / Hyperion).
# Normally submitted by submit_deviation_maps.sh; by hand:
#
#   sbatch --array=1-N run_deviation_maps.slurm <image.sif> <revision_dir> <config.json>
#
#   <image.sif>     Apptainer image with the Python environment in /opt/neurovenv
#   <revision_dir>  the revision/ folder of deviation_maps_a4learn (contains scripts/ and dipc/)
#   <config.json>   run configuration (e.g. dipc/atrophy_w196_bugfix.json)
#
# Paths may be given as the login node sees them (/scratch/...); node_path() picks the form this compute
# node sees (Atlas EDR compute nodes only see /dipc). Same rule as deviation_maps_noise_aware/slurm/dmna.sbatch.
#
#SBATCH --job-name=pi_z_rev1
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8G                    # one 4D fMRI in float32 ~0.5 GB + GM copy + reference stack ~0.1 GB
#SBATCH --time=02:00:00             # ~130 fMRI reads per task
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
module load Apptainer

node_path() {
    local p=$1
    if [ -e "$p" ]; then echo "$p"; return; fi
    case "$p" in
        /scratch/*) if [ -e "/dipc/${p#/scratch/}" ]; then echo "/dipc/${p#/scratch/}"; return; fi ;;
        /dipc/*) if [ -e "/scratch/${p#/dipc/}" ]; then echo "/scratch/${p#/dipc/}"; return; fi ;;
    esac
    echo "$p"
}

BIND_ROOTS=${BIND_ROOTS:-"/scratch/itellaetxe /dipc/itellaetxe /data/itellaetxe"}
BINDS=()
for d in $BIND_ROOTS; do
    if [ -d "$d" ]; then BINDS+=(-B "$d"); fi
done

IMAGE=$(node_path "${1:?image.sif}")
REV=$(node_path "${2:?revision_dir}")
CONFIG=$(node_path "${3:?config.json}")
TASK=${SLURM_ARRAY_TASK_ID:?submit as an array job (--array=1-N)}

export APPTAINERENV_OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export APPTAINERENV_OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export APPTAINERENV_MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "$(date) | $(uname -n) | task $TASK | config $CONFIG | binds: ${BINDS[*]}"
for f in "$IMAGE" "$REV/scripts/compute_deviation_maps.py" "$CONFIG"; do
    if [ ! -r "$f" ]; then echo "Not readable on this node ($(uname -n)): $f" >&2; exit 1; fi
done
apptainer exec --cleanenv "${BINDS[@]}" "$IMAGE" \
    bash -c 'source /opt/neurovenv/bin/activate && python "$0" --config "$1" "$2"' \
    "$REV/scripts/compute_deviation_maps.py" "$CONFIG" "$TASK"
echo "$(date) | done"
