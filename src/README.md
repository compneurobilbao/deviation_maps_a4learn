# Description of folders and scripts

## `pipeline_marimo_notebooks`
This is the collection of marimo notebooks we used for:
1. Computing the W-scores for atrophy estimation (`0_make_wmap_design_matrix.py`, `1_compute_w_score_maps.py`, and `2_rename_split_wmaps.py`).
2. Computing the deviation maps in the Atlas EDR cluster of the Donostia International Physics Center (DIPC) (`3_compute_deviation_maps_dipc.py`).
3. Running the voxelwise regression models (`4_stats_deviation_maps_regression.py`)
4. Computing the demographics and descriptors of our sample (`5_demographics_of_devmaps_sample.py`)

## `cognitive_pcs_and_population_deviation_map`
Scripts to compute the associations between the populational deviation Z statistic and the cognitive principal components or the cognitive concept maps derived from neurosynth.

Includes the correlation between the populational deviation Z statistic and the top 10 concepts with the biggest loadings per CogPC. Also, scripts for making subplots found in Figure 3 in the manuscript.