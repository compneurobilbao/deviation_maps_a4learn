"""Spatial correlation of group π_Z Z-maps with the Neurosynth cognitive PCs (CogPC1, CogPC2),
with BrainSMASH variogram-matched ("sampled") spatial nulls — the preprint's analysis
(vbm/normative_fMRI_deviation_clinical_pop/one_sample_t_test/associations_with_cogpc_and_concepts.py),
made explicit and reproducible.

Differences from the preprint notebook (deliberate):
  * CogPC maps are stored x-flipped (affine +2 mm in x, origin −90) relative to our grid (−2 mm, +90);
    they are resampled explicitly to the GM-mask grid (same MNI space, exact flip).
  * Parcel values = mean over the parcel's voxels INSIDE the GM mask (π_Z is 0 outside GM, so a
    plain parcel mean would mix in zeros). Parcels with < --min-vox GM voxels are dropped.
  * Parcel centroids in mm (BrainSMASH distances); same Sampled settings (ns 250, knn 200, pv 70, nh 50).
  * The same nulls of the Z map are used for CogPC1 and CogPC2. Two-sided p = (#|r_null| ≥ |r| + 1)/(n + 1).

Sign: give the contrast_0 Z map (contrast +1: Z > 0 = π_Z > 0), as the preprint did.

Usage:
  python 14_cogpc_spatial_correlation.py --out <dir> --gm-mask <GM_mask_2mm> \
      --map preprint=<…/one_sample_t_test/contrast_0/Zstat_contrast.nii.gz> \
      --map n462=<…/models_n462/m0_intercept/contrast_0/Zstat_contrast.nii.gz> [--map …] \
      [--n-null 5000] [--parcellation …] [--cogpc1 …] [--cogpc2 …]
"""
import argparse
import os

import nibabel as nib
import numpy as np
from nilearn import image
from scipy import stats

LN = "/home/teitxe/random/learn_neuromaps"
SAMPLED = dict(ns=250, knn=200, pv=70, nh=50)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", action="append", required=True, help="label=path to a Z map (contrast +1)")
    p.add_argument("--gm-mask", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--parcellation", default=f"{LN}/parcellation_2507.nii.gz")
    p.add_argument("--cogpc1", default=f"{LN}/data/derivatives/neurosynth/cogpc1.nii.gz")
    p.add_argument("--cogpc2", default=f"{LN}/data/derivatives/neurosynth/cogpc2.nii.gz")
    p.add_argument("--n-null", type=int, default=5000)
    p.add_argument("--min-vox", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--n-jobs", type=int, default=8)
    return p.parse_args()


def on_grid(path, ref, interp="continuous"):
    img = nib.load(path)
    if img.shape[:3] == ref.shape[:3] and np.allclose(img.affine, ref.affine):
        return np.asarray(img.dataobj, dtype=np.float64)
    r = image.resample_to_img(img, ref, interpolation=interp, force_resample=True, copy_header=True)
    return np.asarray(r.dataobj, dtype=np.float64)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    gm_img = nib.load(a.gm_mask)
    gm = gm_img.get_fdata() > 0
    parc = np.rint(on_grid(a.parcellation, gm_img, "nearest")).astype(int)
    labels = [lab for lab in np.unique(parc[gm]) if lab > 0]
    vox = {lab: (parc == lab) & gm for lab in labels}
    labels = [lab for lab in labels if vox[lab].sum() >= a.min_vox]
    cent = np.array([nib.affines.apply_affine(gm_img.affine, np.argwhere(vox[lab]).mean(0)) for lab in labels])

    def parcel_means(x):
        return np.array([x[vox[lab]].mean() for lab in labels])

    cog = {k: parcel_means(on_grid(p, gm_img)) for k, p in (("CogPC1", a.cogpc1), ("CogPC2", a.cogpc2))}
    # sanity: the flip must be exact (no interpolation smearing): compare with a pure array flip
    raw = nib.load(a.cogpc1)
    if np.allclose(raw.affine[0, 0], -gm_img.affine[0, 0]):
        flip = np.asarray(raw.dataobj)[::-1]
        res = on_grid(a.cogpc1, gm_img)
        assert np.allclose(flip[gm], res[gm], atol=1e-4), "CogPC resampling is not an exact x-flip"

    if not hasattr(np, "row_stack"):  # brainsmash 0.11 uses np.row_stack, removed in numpy 2
        np.row_stack = np.vstack
    from brainsmash.mapgen.sampled import Sampled
    from brainsmash.workbench.geo import volume
    geo_dir = os.path.join(a.out, "brainsmash_geometry")
    os.makedirs(geo_dir, exist_ok=True)
    coord = os.path.join(geo_dir, "parcel_centroids_mm.txt")
    np.savetxt(coord, cent, fmt="%.3f")
    geom = volume(coord, geo_dir)

    rows = []
    lines = ["# Spatial correlation with Neurosynth CogPC1/CogPC2 (BrainSMASH sampled nulls)", "",
             f"- parcellation: `{a.parcellation}` → {len(labels)} parcels with ≥ {a.min_vox} GM voxels",
             f"- nulls: {a.n_null} per map, Sampled {SAMPLED}, seed {a.seed}; two-sided p",
             "- sign: Z of contrast +1 (Z > 0 = π_Z > 0)", "",
             "| map | CogPC | Pearson r | p_spin(sampled) | Spearman ρ | null r 2.5–97.5 % |", "|---|---|---|---|---|---|"]
    for spec in a.map:
        label, path = spec.split("=", 1)
        z = parcel_means(on_grid(path, gm_img))
        np.random.seed(a.seed)
        nulls = Sampled(x=z, D=geom["D"], index=geom["index"], n_jobs=a.n_jobs, seed=a.seed, **SAMPLED)(a.n_null)
        np.save(os.path.join(a.out, f"nulls_{label}.npy"), nulls.astype(np.float32))
        for k, c in cog.items():
            r = stats.pearsonr(z, c).statistic
            rho = stats.spearmanr(z, c).statistic
            nr = np.array([np.corrcoef(n, c)[0, 1] for n in nulls])
            pv = (np.sum(np.abs(nr) >= abs(r)) + 1) / (len(nr) + 1)
            lo, hi = np.percentile(nr, [2.5, 97.5])
            rows.append((label, k, r, pv, rho, lo, hi))
            lines.append(f"| {label} | {k} | {r:.3f} | {pv:.4f} | {rho:.3f} | {lo:.3f} – {hi:.3f} |")
            print(lines[-1], flush=True)
    with open(os.path.join(a.out, "cogpc_correlations.tsv"), "w") as f:
        f.write("map\tcogpc\tpearson_r\tp_sampled_null\tspearman_rho\tnull_lo\tnull_hi\n")
        for r in rows:
            f.write("\t".join([r[0], r[1]] + [f"{v:.6g}" for v in r[2:]]) + "\n")
    with open(os.path.join(a.out, "cogpc_correlations.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
