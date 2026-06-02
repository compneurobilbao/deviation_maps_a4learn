# %%
import os
import sys

import nibabel as nib
import numpy as np

from glob import glob
from nilearn import image, maskers

# %%
def sbc(fmri_im, seed_masker, gm_masker, frame_displacement=None, fd_thr=0.3):
    if frame_displacement is not None:
        good_frames = np.where(frame_displacement <= fd_thr, True, False)
    else:
        good_frames = np.where(frame_displacement is not None, True, False)

    ts_atrophy = seed_masker.fit_transform(fmri_im)[good_frames, :].mean(axis=1).reshape(-1, 1)
    ts_gm = gm_masker.fit_transform(fmri_im)[good_frames, :]
    seed_to_voxel_correlations = np.dot(ts_gm.T, ts_atrophy) / ts_atrophy.shape[0]
    seed_to_voxel_correlations_fisher_z = np.arctanh(seed_to_voxel_correlations)
    return seed_to_voxel_correlations_fisher_z.T

# %%
base_path = "/dipc/itellaetxe/a4learn_deviation_maps/data"
if not os.path.exists(base_path):
    exit("Data path not found! Connect the external drive.")

FD = 0.3
SEED_NUMBER = int(sys.argv[1])
print(f"### Seed number: {SEED_NUMBER}")

# %% Set paths
atrophy_seeds_path = os.path.join(base_path, "atrophy_seeds")
assert os.path.exists(atrophy_seeds_path)
atrophy_seeds_paths = glob(os.path.join(atrophy_seeds_path, "*seed*.nii.gz"))
assert all([os.path.exists(p) for p in atrophy_seeds_paths])

gm_mask_path = os.path.join(base_path, "fMRI/GM_mask_2mm.nii.gz")
assert os.path.exists(gm_mask_path)
gm_mask = nib.load(gm_mask_path)
gm_mask_vol = gm_mask.get_fdata()
gm_masker = maskers.NiftiMasker(mask_img=gm_mask, standardize="zscore_sample")

with open(os.path.join(base_path, "vbm_normative_model_merge_list.txt"), "r") as f:
    normative_subjects = [li.replace(".nii.gz", "") for li in f.read().splitlines()]

fmri_path = os.path.join(base_path, "fMRI/data2mm_w0")
fmri_paths_normative = [os.path.join(fmri_path, f"{subj}.nii.gz") for subj in normative_subjects]
fmri_paths_normative_exist = [p for p in fmri_paths_normative if os.path.exists(p)]

n_norm_participants = len(fmri_paths_normative_exist)
print(f"We have fMRI data of {n_norm_participants} normative (A-T-) participants.")

output_path = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")

if not os.path.exists(output_path):
    os.makedirs(output_path, exist_ok=True)

# %% Check if the paths exist

# Take a seed (there are 1000 of them). Compute the SBC of all NORMATIVE subjects
print(f"We have {len(atrophy_seeds_paths)} atrophy seeds")

atrophy_seed_path = atrophy_seeds_paths[SEED_NUMBER - 1] # Because SLURM_TASK_ARRAY_ID starts at 1
if os.path.exists(atrophy_seed_path):
    print(f"    Atrophy seed found in {atrophy_seed_path}")
else:
    sys.exit(f"    Atrophy seed not found in {atrophy_seed_path}. Exiting...")

# Check if the fMRI exists, otherwise, continue to next clinical participant
clinical_fmri_name = os.path.basename(atrophy_seed_path).split("_")[-1]
clinical_fmri_path = os.path.join(fmri_path, clinical_fmri_name)
clinical_fmri_name_displacement = clinical_fmri_path.replace("nii.gz", "1D")

if os.path.exists(clinical_fmri_path) and os.path.exists(clinical_fmri_name_displacement):
    fmri_clinical = nib.load(clinical_fmri_path)
    with open(clinical_fmri_name_displacement, "r") as file_displacement:
        frame_displacement = np.array(file_displacement.read().splitlines()).astype(float)
else:
    print(f"    Clinical fMRI path does not exist! --> {clinical_fmri_path}")
    exit()

# Load the atrophy seed
atrophy_seed = image.load_img(atrophy_seed_path)
atrophy_seed_vol = atrophy_seed.get_fdata()
print(f"	Loaded #{SEED_NUMBER} atrophy seed")

# Cut it with the GM mask, we don't want voxels outside of it.
atrophy_seed_cut = nib.Nifti1Image(atrophy_seed_vol * gm_mask_vol, atrophy_seed.affine)
atrophy_seed_masker = maskers.NiftiMasker(mask_img=atrophy_seed_cut,
                                        standardize="zscore_sample")

# Compute the SBC of the clinical participant respect to its atrophy seed
sbc_clinical = sbc(fmri_clinical, atrophy_seed_masker,
                    gm_masker, frame_displacement, FD)

# Load all normative population fMRIs (load it once!)
fmri_normative = []
i = 1
for fmri_path in fmri_paths_normative_exist:
    fmri_normative.append(image.load_img(fmri_path))
    print(f"Loaded {i}/{len(fmri_paths_normative_exist)} normative fMRI images.")
    i += 1

# Compute the SBC of all normative population participants respect to the patient atrophy seed
sbc_norm_imgs = []
for c, fmri_path in enumerate(fmri_paths_normative_exist):
    fmri_im = fmri_normative[c]
    with open(fmri_path.replace(".nii.gz", ".1D"), "r") as file_displacement:
        frame_displacement = np.array(file_displacement.read().splitlines()).astype(float)
    seed_to_voxel_correlations_fisher_z = sbc(fmri_im, atrophy_seed_masker,
                                              gm_masker, frame_displacement, FD)
    sbc_norm_imgs.append(seed_to_voxel_correlations_fisher_z)

# Compute the normative SBC metrics
sbc_norm_array = np.vstack(sbc_norm_imgs)
mean_z_score = np.mean(sbc_norm_array, axis=0)[np.newaxis, ...]
std_z_score = np.std(sbc_norm_array, axis=0)[np.newaxis, ...]

deviation_array = (sbc_clinical - mean_z_score) / std_z_score
deviation_array = np.where(deviation_array == np.nan, 0, deviation_array)
print(f"Computed deviation array for seed {SEED_NUMBER}")

# Make output directory for seed
bid = clinical_fmri_name.replace(".nii.gz", "")
output_seed_dir = os.path.join(output_path, f"{bid}_atrophy_seed_deviation_map")
os.makedirs(output_seed_dir, exist_ok=True)

# Save the mean_z_score and std_z_score images
mean_z_score_img = gm_masker.inverse_transform(mean_z_score)
std_z_score_img = gm_masker.inverse_transform(std_z_score)
z_img = gm_masker.inverse_transform(deviation_array)

mean_z_score_img.to_filename(os.path.join(output_seed_dir, f"{bid}_mean_z_score_SBC.nii.gz"))
std_z_score_img.to_filename(os.path.join(output_seed_dir, f"{bid}_std_z_score_SBC.nii.gz"))
z_img.to_filename(os.path.join(output_seed_dir, f"{bid}_deviation_map_SBC.nii.gz"))
print(f"### Processed {bid} ({SEED_NUMBER}/{len(atrophy_seeds_paths)})")

