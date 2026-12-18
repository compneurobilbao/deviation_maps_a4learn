#!/usr/bin/env bash
# Phase 1 group analysis (gate G1, step 3): one-sample t-test of the π_Z maps of the
# participants that passed 10_phase1_qc.py, both directions, cluster-level FWE 0.05 at an a-priori
# CDT p < 0.001 (two-sided), CDT p < 0.01 saved as a sensitivity map, Yeo-7 overlap.
#
#   contrast_0 = +1 : π_Z > 0 (A+ more connected to their seed than the reference)
#   contrast_1 = -1 : π_Z < 0 (the preprint's direction; the preprint's contrast_0 was -1)
#
# fsl-cluster in cluster_correction_mc keeps Z > threshold only, so each direction gets its own
# corrected mask. Both use the same residuals, so the ACF / 3dClustSim table is computed once.
#
# Usage (local; needs FSLDIR, AFNI_IMAGE_PATH, apptainer, compneuro_tools in ~/venvs/neurovenv):
#   bash 11_phase1_group_ttest.sh <run_dir> <included_list> <gm_mask> <out_dir>
# Optional environment variables:
#   DESIGN=<file>   design matrix (N rows, same order as the list; FIRST column = intercept; other
#                   columns = covariates, see 13_group_designs.py). Contrasts are ±e1 (the intercept =
#                   mean π_Z where the covariates are 0). Default: intercept only.
#   MERGED=<4D>     reuse an existing 4D π_Z (must have been merged from the same list; checked by count)
#   TFCE=1          also run FSL randomise (sign-flipping, TFCE, N_PERM permutations, default 5000)
#   N_ITER          3dClustSim iterations (default 10000)
# e.g.
#   A=/run/media/teitxe/EOS_202503/A4study
#   bash 11_phase1_group_ttest.sh $A/revision_1/deviation_maps/atrophy_w196_bugfix \
#        $A/revision_1/g1_phase1/qc/phase1_included.txt $A/vbm/fMRI/GM_mask_2mm.nii.gz \
#        $A/revision_1/g1_phase1/ttest
set -euo pipefail

RUN_DIR=$(realpath "$1"); LIST=$(realpath "$2"); MASK=$(realpath "$3"); OUT=$4
VENV=${VENV:-$HOME/venvs/neurovenv}
N_ITER=${N_ITER:-10000}
N_PERM=${N_PERM:-5000}
export PATH="$VENV/bin:$FSLDIR/share/fsl/bin:$PATH"
: "${FSLDIR:?set FSLDIR}"; : "${AFNI_IMAGE_PATH:?set AFNI_IMAGE_PATH}"
mkdir -p "$OUT"; OUT=$(realpath "$OUT")
LOG="$OUT/run.log"; exec > >(tee -a "$LOG") 2>&1
echo "== $(date -Iseconds) 11_phase1_group_ttest.sh"
echo "run_dir=$RUN_DIR list=$LIST mask=$MASK n_iter=$N_ITER design=${DESIGN:-intercept} merged=${MERGED:-} tfce=${TFCE:-0}"

# 1. merge (order = the included list; kept next to the 4D file)
mapfile -t BIDS < <(grep -v '^\s*$' "$LIST")
N=${#BIDS[@]}
: > "$OUT/merge_list.txt"
for b in "${BIDS[@]}"; do
  f="$RUN_DIR/$b/${b}_pi_z.nii.gz"; [[ -f $f ]] || { echo "missing $f"; exit 1; }
  echo "$f" >> "$OUT/merge_list.txt"
done
if [[ -n ${MERGED:-} ]]; then
  # no symlinks (the data drive is exFAT): read the 4D where it is
  IN4D=$(realpath "$MERGED"); echo "[1] reusing $IN4D"
else
  IN4D="$OUT/all_pi_z.nii.gz"; echo "[1] merging $N π_Z maps"
  fslmerge -t "$IN4D" $(cat "$OUT/merge_list.txt")
fi
echo "$IN4D" > "$OUT/input_4d.txt"
[[ $(fslnvols "$IN4D") -eq $N ]] || { echo "4D has wrong number of volumes"; exit 1; }

# 2. design + contrasts
if [[ -n ${DESIGN:-} ]]; then
  grep -v '^\s*$' "$DESIGN" > "$OUT/design_matrix.txt"
else
  for ((i = 0; i < N; i++)); do echo 1; done > "$OUT/design_matrix.txt"
fi
[[ $(wc -l < "$OUT/design_matrix.txt") -eq $N ]] || { echo "design has wrong number of rows"; exit 1; }
NCOL=$(head -n 1 "$OUT/design_matrix.txt" | wc -w)
awk -v n="$NCOL" 'BEGIN{for (s = 1; s >= -1; s -= 2) {l = s; for (i = 2; i <= n; i++) l = l " 0"; print l}}' \
    > "$OUT/contrast_matrix.txt"
echo "[2] design: $N rows x $NCOL columns; contrasts:"; cat "$OUT/contrast_matrix.txt"

# 3. GLM
echo "[3] fit_glm"
fit_glm --input "$IN4D" --design "$OUT/design_matrix.txt" \
        --contrast "$OUT/contrast_matrix.txt" --mask "$MASK" --output "$OUT"

# 4. cluster correction, both directions (ACF table shared)
for c in 0 1; do
  echo "[4] cluster correction contrast_$c (CDT p<0.001 primary; all CDTs saved as exploratory)"
  if [[ $c -eq 1 && -f $OUT/contrast_0/cluster_correction/acf.NN2_2sided.1D ]]; then
    mkdir -p "$OUT/contrast_1/cluster_correction"
    cp "$OUT"/contrast_0/cluster_correction/acf.{txt,NN2_2sided.1D} "$OUT/contrast_1/cluster_correction/"
  fi
  cluster_correction_mc --residuals "$OUT/residuals.nii.gz" --zmap "$OUT/contrast_$c/Zstat_contrast.nii.gz" \
      --mask "$MASK" --output "$OUT/contrast_$c" --pthr 0.001 --save_all_pthr --n_iterations "$N_ITER"
done

# 5. Yeo-7 overlap of the corrected masks (primary 0.001 and sensitivity 0.01)
echo "[5] Yeo-7 overlap"
for c in 0 1; do
  CC="$OUT/contrast_$c/cluster_correction"
  for m in NN2_2sided_results_mask.nii.gz acf_NN2_2sided_pval_0.01.nii.gz; do
    tag=$([[ $m == NN2* ]] && echo cdt0.001 || echo cdt0.01)
    nvox=$(fslstats "$CC/$m" -V | awk '{print $1}')
    echo "contrast_$c $tag: $nvox voxels"
    [[ $nvox -gt 0 ]] || continue
    for ref in mask roi; do
      atlas_overlap --input_mask "$CC/$m" --atlas_name yeo7 --yeo_thickness thick --reference $ref \
                    --output_file "$OUT/contrast_$c/yeo7_thick_${tag}_ref-${ref}.tsv"
    done
  done
done
# 6. optional: TFCE with sign-flipping (FSL randomise; nuisance covariates via Freedman-Lane)
if [[ ${TFCE:-0} == 1 ]]; then
  echo "[6] randomise TFCE, $N_PERM sign-flips"
  mkdir -p "$OUT/tfce"
  Text2Vest "$OUT/design_matrix.txt" "$OUT/tfce/design.mat"
  Text2Vest "$OUT/contrast_matrix.txt" "$OUT/tfce/design.con"
  randomise -i "$IN4D" -o "$OUT/tfce/rand" -d "$OUT/tfce/design.mat" -t "$OUT/tfce/design.con" \
            -m "$MASK" -T -n "$N_PERM" --seed=20261217 | grep -v "^Starting permutation"
  for c in 1 2; do
    n05=$(fslstats "$OUT/tfce/rand_tfce_corrp_tstat$c" -k "$MASK" -l 0.95 -V | awk '{print $1}')
    echo "TFCE tstat$c (= contrast_$((c - 1))): $n05 voxels with FWE p < 0.05"
  done
fi
echo "== done $(date -Iseconds)"
