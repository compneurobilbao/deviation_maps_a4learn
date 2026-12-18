"""Gate G1, step 3b: compare the Phase 1 group map (fixed SBC, clean sample) with the preprint map.

Direction: both runs used contrasts [+1, -1]; contrast_1 (-1) holds the negative-π_Z network as
Z > 0 (fsl-cluster keeps Z > threshold only, so contrast_0's masks are the positive direction).
Both Z maps below therefore have the same sign convention (Z > 0 = π_Z < 0).

Reports (markdown + TSV):
  * GM voxel counts at Z > 1.96 / 2.576 / 3.29 (uncorrected) for both maps;
  * spatial Pearson / Spearman correlation of the two Z maps in GM;
  * corrected masks: preprint union-of-11-CDTs, preprint CDT 0.001, preprint CDT 0.01,
    new CDT 0.001 (primary), new CDT 0.01: sizes, Dice / overlap between them;
  * Yeo-7 (thick) % of each mask per network, and the new positive-π_Z (contrast_0) masks;
  * a PNG with the two Z maps side by side.

Usage:
  python 12_compare_with_preprint.py \
      --new  /run/media/teitxe/EOS_202503/A4study/revision_1/g1_phase1/ttest \
      --old  /run/media/teitxe/EOS_202503/A4study/vbm/normative_fMRI_deviation_clinical_pop/one_sample_t_test \
      --gm-mask /run/media/teitxe/EOS_202503/A4study/vbm/fMRI/GM_mask_2mm.nii.gz \
      --out  /run/media/teitxe/EOS_202503/A4study/revision_1/g1_phase1/compare
"""
import argparse
import os

import nibabel as nib
import numpy as np
from nilearn import datasets, image
from scipy import stats

YEO7 = ["Visual", "Somatomotor", "DorsalAttn", "VentralAttn", "Limbic", "Frontoparietal", "Default"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", required=True)
    p.add_argument("--old", required=True)
    p.add_argument("--gm-mask", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def load(path, gm):
    img = nib.load(path)
    x = np.asarray(img.dataobj, dtype=np.float32)
    if x.shape != gm.shape:
        raise ValueError(f"{path}: shape {x.shape} != mask {gm.shape}")
    return x


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * np.logical_and(a, b).sum() / s if s else np.nan


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    gm_img = nib.load(a.gm_mask)
    gm = gm_img.get_fdata() > 0

    z_new = load(os.path.join(a.new, "contrast_1", "Zstat_contrast.nii.gz"), gm)
    z_old = load(os.path.join(a.old, "contrast_1", "Zstat_contrast.nii.gz"), gm)
    cc_old = os.path.join(a.old, "contrast_1", "cluster_correction")
    masks = {
        "preprint_union11": os.path.join(cc_old, "NN2_2sided_results_mask.nii.gz"),
        "preprint_cdt0.001": os.path.join(cc_old, "acf_NN2_2sided_pval_0.001.nii.gz"),
        "preprint_cdt0.01": os.path.join(cc_old, "acf_NN2_2sided_pval_0.01.nii.gz"),
    }
    for c, lab in ((1, "neg"), (0, "pos")):
        cc = os.path.join(a.new, f"contrast_{c}", "cluster_correction")
        masks[f"new_{lab}_cdt0.001"] = os.path.join(cc, "NN2_2sided_results_mask.nii.gz")
        masks[f"new_{lab}_cdt0.01"] = os.path.join(cc, "acf_NN2_2sided_pval_0.01.nii.gz")
    M = {k: (load(v, gm) > 0) & gm for k, v in masks.items() if os.path.isfile(v)}
    missing = [k for k in masks if k not in M]

    # Yeo-7 thick, resampled to the 2 mm grid
    yeo = datasets.fetch_atlas_yeo_2011(n_networks=7, thickness="thick", verbose=0)
    yeo_img = image.resample_to_img(yeo["maps"], gm_img, interpolation="nearest",
                                    force_resample=True, copy_header=True)
    yv = np.asarray(yeo_img.dataobj).astype(int)
    yv = yv.reshape(gm.shape) if yv.size == gm.size else yv[..., 0]

    L = ["# G1: Phase 1 (fixed SBC, clean sample) vs preprint — negative π_Z network", "",
         f"- new: `{a.new}`", f"- preprint: `{a.old}`",
         "- sign: Z > 0 = π_Z < 0 in both maps (contrast_1 = −1 in both runs)", ""]
    if missing:
        L += [f"- missing masks: {', '.join(missing)}", ""]

    zn, zo = z_new[gm], z_old[gm]
    L += ["## Uncorrected Z (GM)", "", "| threshold | preprint Z>t | new Z>t | new Z<−t (π_Z>0) |", "|---|---|---|---|"]
    for t in (1.96, 2.576, 3.29):
        L.append(f"| {t} | {int((zo > t).sum())} | {int((zn > t).sum())} | {int((zn < -t).sum())} |")
    r = stats.pearsonr(zn, zo)
    rs = stats.spearmanr(zn, zo)
    L += ["", f"Spatial correlation of the Z maps (GM, {gm.sum()} voxels): Pearson r = {r.statistic:.3f}, "
          f"Spearman ρ = {rs.statistic:.3f} (voxels are not independent: no p-value).",
          f"Peak Z: preprint {zo.max():.2f}, new {zn.max():.2f} (π_Z<0) / {(-zn).max():.2f} (π_Z>0).", ""]

    L += ["## Corrected masks", "", "| mask | voxels |", "|---|---|"]
    L += [f"| {k} | {int(v.sum())} |" for k, v in M.items()]
    pairs = [("preprint_union11", "new_neg_cdt0.001"), ("preprint_cdt0.001", "new_neg_cdt0.001"),
             ("preprint_cdt0.01", "new_neg_cdt0.01"), ("preprint_union11", "new_neg_cdt0.01")]
    L += ["", "| A | B | Dice | % of A in B | % of B in A |", "|---|---|---|---|---|"]
    for p, q in pairs:
        if p in M and q in M:
            inter = np.logical_and(M[p], M[q]).sum()
            L.append(f"| {p} | {q} | {dice(M[p], M[q]):.3f} | "
                     f"{100 * inter / max(M[p].sum(), 1):.1f} | {100 * inter / max(M[q].sum(), 1):.1f} |")

    rows = []
    L += ["", "## Yeo-7 (thick): % of each mask's voxels per network (rest = outside Yeo cortex)", "",
          "| mask | n | " + " | ".join(YEO7) + " |", "|---|---|" + "---|" * 7]
    gm_lab = yv[gm]
    base = [100 * np.mean(gm_lab == i + 1) for i in range(7)]
    L.append(f"| GM (baseline) | {gm.sum()} | " + " | ".join(f"{b:.1f}" for b in base) + " |")
    for k, v in M.items():
        n = int(v.sum())
        pct = [100 * np.mean(yv[v] == i + 1) if n else np.nan for i in range(7)]
        rows.append((k, n, pct))
        L.append(f"| {k} | {n} | " + " | ".join(f"{x:.1f}" for x in pct) + " |")
    L += ["", "Enrichment p-values: see `yeo7_thick_*_ref-*.tsv` from `11_phase1_group_ttest.sh` (atlas_overlap).", ""]

    with open(os.path.join(a.out, "yeo7_mask_percentages.tsv"), "w") as f:
        f.write("mask\tn_voxels\t" + "\t".join(YEO7) + "\n")
        for k, n, pct in rows:
            f.write(f"{k}\t{n}\t" + "\t".join(f"{x:.3f}" for x in pct) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from nilearn import plotting
        fig, ax = plt.subplots(2, 1, figsize=(12, 6))
        vmax = float(np.percentile(np.abs(np.r_[zn, zo]), 99.9))
        for axi, (z, title) in zip(ax, ((z_old, "preprint (buggy SBC, 544)"), (z_new, "Phase 1 (fixed SBC, clean)"))):
            plotting.plot_stat_map(nib.Nifti1Image(z, gm_img.affine), display_mode="z",
                                   cut_coords=(-20, -8, 4, 16, 28, 40, 52), threshold=3.29, vmax=vmax,
                                   axes=axi, title=f"{title}: Z (>0 = π_Z<0), |Z|>3.29", colorbar=True)
        png = os.path.join(a.out, "zmaps_preprint_vs_phase1.png")
        fig.savefig(png, dpi=150, bbox_inches="tight")
        L += [f"Figure: `{png}`", ""]
    except Exception as e:  # plotting is a convenience, the numbers above are the result
        L += [f"(figure failed: {e})", ""]

    rep = os.path.join(a.out, "g1_comparison.md")
    with open(rep, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
