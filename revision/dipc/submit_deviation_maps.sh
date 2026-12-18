#!/bin/bash
#
# Submit one deviation-map run on DIPC (run on the login node, from anywhere):
#
#   bash submit_deviation_maps.sh [config.json] [max_concurrent]
#
# Defaults: config = atrophy_w196_bugfix.json (next to this script), 50 tasks at a time.
# IMAGE (environment) overrides the Apptainer image. ARRAY (environment) overrides the task range,
# e.g. ARRAY=1 for a one-participant pilot before the full run.
# Safe to run again after failures: finished participants (summary.json present) are skipped.
set -euo pipefail

DIPC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REV=$(dirname "$DIPC_DIR")
CONFIG=$(readlink -f "${1:-$DIPC_DIR/atrophy_w196_bugfix.json}")
MAXC=${2:-50}
IMAGE=${IMAGE:-/scratch/itellaetxe/apptainer_images/neurovenv_img.sif}

[ -r "$IMAGE" ] || { echo "Image not found: $IMAGE (set IMAGE=...)" >&2; exit 1; }
[ -r "$CONFIG" ] || { echo "Config not found: $CONFIG" >&2; exit 1; }

# Read the lists and output folder from the config (relative paths = relative to the config)
read -r CLIN REF OUT < <(python3 - "$CONFIG" <<'PY'
import json, os, sys
c = json.load(open(sys.argv[1])); d = os.path.dirname(sys.argv[1])
r = lambda p: p if os.path.isabs(p) else os.path.normpath(os.path.join(d, p))
print(r(c["clinical_list"]), r(c["reference_list"]), r(c["out_dir"]))
PY
)
for f in "$CLIN" "$REF"; do
    [ -s "$f" ] || { echo "Participant list missing or empty: $f (run 00_build_participant_table.py and copy revision/ again)" >&2; exit 1; }
done
N=$(grep -c . "$CLIN")

mkdir -p "$OUT" "$OUT/logs"
cp "$CONFIG" "$CLIN" "$REF" "$OUT/logs/"        # record what was submitted next to the results
cd "$OUT"                                         # SLURM writes logs/ relative to here

echo "Config:    $CONFIG"
echo "Output:    $OUT"
echo "Tasks:     $N clinical participants, $(grep -c . "$REF") reference participants"
ARRAY=${ARRAY:-1-$N%$MAXC}
echo "Array:     $ARRAY"
JOB=$(sbatch --parsable --array="$ARRAY" "$DIPC_DIR/run_deviation_maps.slurm" "$IMAGE" "$REV" "$CONFIG")
echo "Submitted: job $JOB  (logs in $OUT/logs/)"
echo "Check:     python3 $DIPC_DIR/check_run.py $CONFIG"
