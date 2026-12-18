# Revision 1 (resubmission after review)

Code for the revised analyses. The preprint code in `src/` is kept untouched as the record of what
the preprint ran. Planning notes and decisions: `A4study/claude_planning/` on the data drive.
Local results root: `A4study/revision_1/`. DIPC results root:
`/scratch/itellaetxe/a4learn_deviation_maps/data/output_revision_1/`.

| File | What | Runs |
|---|---|---|
| `scripts/00_build_participant_table.py` | Master participant table (`A4study/revision_1/participants/`) + the DIPC input lists in `dipc/participants/` (git-ignored: A4 participant IDs) | local |
| `scripts/compute_deviation_maps.py` | Bug-fixed SBC + π_Z for one clinical participant; float16 reference SBC stack | DIPC (array task) |
| `dipc/atrophy_w196_bugfix.json` | Phase 1 config: preprint seeds (W ≤ −1.96), fixed SBC, corrupted fMRIs excluded | DIPC |
| `dipc/submit_deviation_maps.sh` | Submits a run (reads the config, makes the output + logs folders, sbatch) | DIPC login node |
| `dipc/run_deviation_maps.slurm` | Array job: Apptainer image `neurovenv_img.sif`, `/scratch`→`/dipc` path handling (as `dmna.sbatch`) | DIPC compute node |
| `dipc/check_run.py` | Finished / missing participants of a run | DIPC login node |
| `scripts/10_phase1_qc.py` | G1 sanity checks of a downloaded run → `phase1_qc.tsv`, `phase1_included.txt`, report (coherence bias, mean π_Z) | local |
| `scripts/11_phase1_group_ttest.sh` | One-sample t-test of π_Z (contrasts +1 / −1), cluster FWE at CDT p<0.001 (+ all CDTs saved), Yeo-7 overlap/enrichment | local (FSL, AFNI image) |
| `scripts/12_compare_with_preprint.py` | New vs preprint negative network: Z counts, spatial r, Dice, Yeo-7 % , figure | local |
| `scripts/13_group_designs.py` | Group design matrices with seed coherence (log ratio) + mean FD covariates (uncentred / centred) | local |
| `scripts/14_cogpc_spatial_correlation.py` | Spatial correlation of group Z maps with Neurosynth CogPC1/PC2 (parcel means, BrainSMASH nulls) | local |

## Phase 1 on DIPC (plug and play)
```bash
# local, from the repo root: (re)build the lists, then copy the whole revision/ folder (lists included)
python revision/scripts/00_build_participant_table.py
rsync -av --exclude __pycache__ revision/ <dipc-login>:/scratch/itellaetxe/a4learn_deviation_maps/scripts/revision_1/

# DIPC login node
cd /scratch/itellaetxe/a4learn_deviation_maps/scripts/revision_1
ARRAY=1 bash dipc/submit_deviation_maps.sh          # pilot: one participant; check its .out/.err and outputs
bash dipc/submit_deviation_maps.sh                  # all 502 (50 at a time); finished ones are skipped
python3 dipc/check_run.py dipc/atrophy_w196_bugfix.json
```
Outputs: `data/output_revision_1/atrophy_w196_bugfix/<BID>/` (+ `logs/` with the SLURM logs and a copy
of the config and lists that were submitted). Expected size ≈ 21.5 GB (reference stacks) + ≈ 2 GB.
The image is `/scratch/itellaetxe/apptainer_images/neurovenv_img.sif` (override with `IMAGE=...`).
Other runs (thresholds, control seeds) = a new JSON next to this one with another `out_dir`.

## Gate G1 (local, after downloading a run)
```bash
A=/run/media/teitxe/EOS_202503/A4study; R=$A/revision_1; G=$R/g1_phase1; PY=~/venvs/neurovenv/bin/python
rsync -av --info=progress2 <dipc-login>:/scratch/itellaetxe/a4learn_deviation_maps/data/output_revision_1/atrophy_w196_bugfix/ \
      $R/new_outputs/atrophy_w196_bugfix/
$PY revision/scripts/10_phase1_qc.py --run-dir $R/new_outputs/atrophy_w196_bugfix \
    --list $R/participants/clinical_seed_participants.txt --gm-mask $A/vbm/fMRI/GM_mask_2mm.nii.gz \
    --out $G/qc --check-stacks 25
bash revision/scripts/11_phase1_group_ttest.sh $R/new_outputs/atrophy_w196_bugfix $G/qc/phase1_included.txt \
    $A/vbm/fMRI/GM_mask_2mm.nii.gz $G/ttest
$PY revision/scripts/12_compare_with_preprint.py --new $G/ttest \
    --old $A/vbm/normative_fMRI_deviation_clinical_pop/one_sample_t_test \
    --gm-mask $A/vbm/fMRI/GM_mask_2mm.nii.gz --out $G/compare
```
Sign convention (preprint and revision): `contrast_0` = +1 (π_Z > 0), `contrast_1` = −1 (π_Z < 0, the
preprint's "negative network", Z > 0 there). fsl-cluster keeps Z > threshold only, so each direction's
corrected mask lives in its own `contrast_*/cluster_correction/`.

### Covariate models, TFCE, CogPC
```bash
$PY revision/scripts/13_group_designs.py --qc $G/qc/phase1_qc.tsv --list $G/qc/phase1_included.txt --out $G/designs_n462
# MERGED reuses the 4D file from the t-test (the exFAT data drive has no symlinks); TFCE=1 adds randomise -T
TFCE=1 MERGED=$G/ttest_n462/all_pi_z.nii.gz DESIGN=$G/designs_n462/design_coh_fd.txt \
  bash revision/scripts/11_phase1_group_ttest.sh $R/new_outputs/atrophy_w196_bugfix $G/qc/phase1_included.txt \
  $A/vbm/fMRI/GM_mask_2mm.nii.gz $G/models_n462/m1_coh_fd
$PY revision/scripts/14_cogpc_spatial_correlation.py --gm-mask $A/vbm/fMRI/GM_mask_2mm.nii.gz --out $G/cogpc_models \
  --map m0=$G/models_n462/m0_intercept/contrast_0/Zstat_contrast.nii.gz --n-null 5000
```
