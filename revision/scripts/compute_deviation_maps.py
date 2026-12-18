#!/usr/bin/env python3
"""
compute_deviation_maps.py  (revision-1)
=======================================

Functional deviation maps (pi_z) for ONE clinical participant (one SLURM array task):

    1. SBC of the clinical participant to their own seed (seed cut by the GM mask)
    2. SBC of every reference participant to the same seed
    3. pi_z = (SBC_clinical - mean_ref) / sd_ref, voxelwise
    4. (optional) save the reference SBC stack so later analyses (covariate-adjusted reference,
       ComBat, bootstrap of the reference, leave-one-out controls) need no new fMRI pass

SBC = Fisher z of the Pearson r between the mean seed time series and every GM voxel, on frames
with FD <= fd_threshold. Censor first, average the raw seed voxels, z-score on the kept frames
(ddof=1), r = x.y/(n-1). This fixes the bug of the preprint scripts (z-scoring before censoring and
averaging z-scored voxels, which scaled r by a participant- and seed-specific factor).

Participants are taken from explicit lists (made by 00_build_participant_table.py), never from a
glob, so the array index -> participant mapping is fixed. fMRIs with a <BID>.nii.gz.bad marker or
with non-finite values in the seed/GM voxels are never used: a reference participant is skipped
and listed, and a clinical participant makes the task fail (non-zero exit).

Outputs in <out-dir>/<BID>/:
    <BID>_sbc_clinical.nii.gz        Fisher z SBC of the clinical participant
    <BID>_ref_mean.nii.gz            mean reference SBC
    <BID>_ref_sd.nii.gz              SD (ddof=1) of the reference SBC
    <BID>_pi_z.nii.gz                deviation map (0 where it is undefined)
    <BID>_n_ref_valid.nii.gz         number of reference participants per voxel
    <BID>_ref_sbc_stack.npy          (n_ref_used, n_gm_vox) float16, rows in summary["reference_used"]
                                     order, columns = GM-mask voxels in C order (with --save-reference-stack)
    <BID>_summary.json               inputs, counts, kept frames, seed coherence, skipped participants
A task whose summary.json already exists is skipped unless --overwrite is given (safe resubmits).

Usage:
    python compute_deviation_maps.py --config ../dipc/atrophy_w196_bugfix.json --count
    python compute_deviation_maps.py --config ../dipc/atrophy_w196_bugfix.json $SLURM_ARRAY_TASK_ID
All options can be given on the command line instead of (or overriding) the JSON config.
Relative paths inside the JSON are resolved against the JSON file's folder; keys starting with "_" are comments.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import sys

import nibabel as nib
import numpy as np

R_CLIP = 0.999999
MIN_KEPT_FRAMES = 10
OPTIONS = {  # name: (default, help)
    "clinical_list": (None, "text file, one clinical BID per line (array index refers to it, 1-based)"),
    "reference_list": (None, "text file, one reference BID per line"),
    "seed_dir": (None, "directory with the seeds"),
    "seed_template": ("atrophy_seed_{bid}.nii.gz", "seed file name; {bid} is replaced"),
    "fmri_dir": (None, "directory with <BID>.nii.gz (4D) and <BID>.1D (FD, one value per frame)"),
    "gm_mask": (None, "GM mask on the fMRI grid (target voxels; seeds are cut by it)"),
    "out_dir": (None, "output root; one sub-folder per clinical participant"),
    "fd_threshold": (0.3, "frames with FD > this (mm) are dropped"),
    "min_seed_voxels": (1, "seeds with fewer voxels inside the GM mask make the task fail"),
    "save_reference_stack": (False, "save the reference SBC stack as float16 .npy"),
}
PATH_KEYS = ("clinical_list", "reference_list", "seed_dir", "fmri_dir", "gm_mask", "out_dir")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index", nargs="?", type=int, help="1-based index into --clinical-list (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--config", help="JSON file with any of the options below")
    ap.add_argument("--count", action="store_true", help="print the number of clinical participants and exit")
    ap.add_argument("--overwrite", action="store_true")
    for name, (default, hlp) in OPTIONS.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            ap.add_argument(flag, action="store_true", default=None, help=hlp)
        else:
            ap.add_argument(flag, type=type(default) if default is not None else str, default=None, help=hlp)
    args = ap.parse_args()
    cfg = {k: v[0] for k, v in OPTIONS.items()}
    if args.config:
        with open(args.config) as f:
            user = json.load(f)
        user = {k: v for k, v in user.items() if not k.startswith("_")}   # "_comment" keys allowed
        unknown = set(user) - set(OPTIONS)
        if unknown:
            sys.exit(f"Unknown keys in {args.config}: {sorted(unknown)}")
        # Relative paths in the config are relative to the config file's folder
        cfg_dir = os.path.dirname(os.path.abspath(args.config))
        for k in PATH_KEYS:
            if isinstance(user.get(k), str) and not os.path.isabs(user[k]):
                user[k] = os.path.normpath(os.path.join(cfg_dir, user[k]))
        cfg.update(user)
    for k in OPTIONS:
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    missing = [k for k in ("clinical_list", "reference_list", "seed_dir", "fmri_dir", "gm_mask", "out_dir")
               if not cfg[k]]
    if missing:
        sys.exit(f"Missing options: {missing}")
    for k in PATH_KEYS:
        cfg[k] = node_path(cfg[k])
    return args, cfg


def _deepest_existing(p):
    """Depth of the deepest existing ancestor of p (p itself included)."""
    p = os.path.abspath(p)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            return 0
        p = parent
    return len(p.rstrip("/").split("/"))


def node_path(p):
    """DIPC: the login node sees /scratch/<user>, Atlas EDR compute nodes only /dipc/<user> (the same
    storage). Use p as given if it exists; otherwise use its /scratch <-> /dipc twin if that one
    exists, or (for outputs not created yet) whichever form has the deeper existing parent folder."""
    if os.path.exists(p):
        return p
    for a, b in (("/scratch/", "/dipc/"), ("/dipc/", "/scratch/")):
        if p.startswith(a):
            twin = b + p[len(a):]
            if os.path.exists(twin) or _deepest_existing(twin) > _deepest_existing(p):
                return twin
    return p


def read_list(path):
    with open(path) as f:
        bids = [li.strip() for li in f if li.strip()]
    if len(bids) != len(set(bids)):
        sys.exit(f"Duplicated BIDs in {path}")
    return bids


def read_fd(path):
    with open(path) as f:
        return np.array([float(v) for v in f.read().split()])


def zscore_cols(x):
    """z-score each column (ddof=1). Zero-variance columns become NaN."""
    x = x - x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x / np.where(sd > 0, sd, np.nan)


def fmri_paths(fmri_dir, bid):
    p = os.path.join(fmri_dir, f"{bid}.nii.gz")
    return p, p[:-len(".nii.gz")] + ".1D"


def usable(fmri_dir, bid):
    p, fd = fmri_paths(fmri_dir, bid)
    if os.path.exists(p + ".bad"):
        return False, "flagged .bad (corrupted fMRI)"
    if not (os.path.exists(p) and os.path.exists(fd)):
        return False, "missing fMRI or FD file"
    return True, ""


def sbc(fmri_path, fd_path, seed_bool, gm_bool, gm_affine, fd_thr):
    """Returns (z (n_gm,) float32 or None, info dict). None + info['error'] if unusable."""
    img = nib.load(fmri_path)
    if img.shape[:3] != gm_bool.shape or not np.allclose(img.affine, gm_affine, atol=1e-3):
        return None, {"error": "fMRI grid differs from the GM mask"}
    data = img.get_fdata(dtype=np.float32)
    seed_vox = data[seed_bool].T                          # (T, n_seed), raw
    gm_vox = data[gm_bool].T                              # (T, n_gm), raw; same order as NiftiMasker
    del data
    fd = read_fd(fd_path)
    if len(fd) != gm_vox.shape[0]:
        return None, {"error": f"FD has {len(fd)} values, fMRI has {gm_vox.shape[0]} frames"}
    if not (np.isfinite(seed_vox).all() and np.isfinite(gm_vox).all()):
        return None, {"error": "non-finite values in the seed or GM voxels"}
    good = fd <= fd_thr
    n_kept = int(good.sum())
    if n_kept < MIN_KEPT_FRAMES:
        return None, {"error": f"only {n_kept} frames with FD <= {fd_thr}"}
    seed_kept = seed_vox[good]
    seed_ts = zscore_cols(seed_kept.mean(axis=1, keepdims=True))
    gm_ts = zscore_cols(gm_vox[good])
    r = (gm_ts.T @ seed_ts)[:, 0] / (n_kept - 1)
    z = np.arctanh(np.clip(r, -R_CLIP, R_CLIP)).astype(np.float32)   # NaN stays NaN (zero-variance voxel)
    # Seed coherence: SD of the mean of z-scored seed voxels (= sqrt of the mean inter-voxel
    # correlation). Low values = noisy/partial-volume seed (DeepReview concern); kept for controls.
    zs = zscore_cols(seed_kept)
    zs = zs[:, np.isfinite(zs).all(axis=0)]
    coherence = float(zs.mean(axis=1).std(ddof=1)) if zs.shape[1] else float("nan")
    return z, {"n_frames": int(len(fd)), "n_kept": n_kept, "mean_fd": float(fd.mean()),
               "seed_coherence": coherence, "n_nan_gm_voxels": int(np.isnan(z).sum())}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    args, cfg = parse_args()
    clinical = read_list(cfg["clinical_list"])
    if args.count:
        print(len(clinical))
        return
    if args.index is None or not 1 <= args.index <= len(clinical):
        sys.exit(f"Give an index in 1..{len(clinical)} (or --count)")
    bid = clinical[args.index - 1]
    out_dir = os.path.join(cfg["out_dir"], bid)
    summary_path = os.path.join(out_dir, f"{bid}_summary.json")
    if os.path.exists(summary_path) and not args.overwrite:
        print(f"{summary_path} exists; nothing to do (use --overwrite to recompute)")
        return
    print(f"### Task {args.index}/{len(clinical)}: {bid}")

    gm_img = nib.load(cfg["gm_mask"])
    gm_bool = gm_img.get_fdata() > 0
    seed_path = os.path.join(cfg["seed_dir"], cfg["seed_template"].format(bid=bid))
    if not os.path.exists(seed_path):
        sys.exit(f"Seed not found: {seed_path}")
    seed_img = nib.load(seed_path)
    if seed_img.shape[:3] != gm_bool.shape or not np.allclose(seed_img.affine, gm_img.affine, atol=1e-3):
        sys.exit("The seed is not on the grid of the GM mask")
    seed_bool = (seed_img.get_fdata() > 0) & gm_bool
    n_seed = int(seed_bool.sum())
    print(f"    seed voxels inside GM: {n_seed}")
    if n_seed < max(1, cfg["min_seed_voxels"]):
        sys.exit(f"Seed has {n_seed} voxels inside the GM mask (< {max(1, cfg['min_seed_voxels'])})")

    ok, why = usable(cfg["fmri_dir"], bid)
    if not ok:
        sys.exit(f"Clinical participant {bid} not usable: {why}")
    z_clin, info_clin = sbc(*fmri_paths(cfg["fmri_dir"], bid), seed_bool, gm_bool, gm_img.affine,
                            cfg["fd_threshold"])
    if z_clin is None:
        sys.exit(f"Clinical participant {bid}: {info_clin['error']}")

    reference = read_list(cfg["reference_list"])
    if bid in reference:
        sys.exit(f"{bid} is in both the clinical and the reference list")
    stack, used, info_ref, skipped = [], [], {}, []
    for i, rb in enumerate(reference, 1):
        ok, why = usable(cfg["fmri_dir"], rb)
        if not ok:
            skipped.append({"bid": rb, "reason": why})
            continue
        z, info = sbc(*fmri_paths(cfg["fmri_dir"], rb), seed_bool, gm_bool, gm_img.affine, cfg["fd_threshold"])
        if z is None:
            skipped.append({"bid": rb, "reason": info["error"]})
            continue
        stack.append(z)
        used.append(rb)
        info_ref[rb] = info
        if i % 25 == 0 or i == len(reference):
            print(f"    reference SBC {i}/{len(reference)}")
    if len(stack) < 2:
        sys.exit("Fewer than 2 usable reference participants")
    stack = np.vstack(stack)

    n_valid = np.isfinite(stack).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(stack, axis=0)
            sd = np.nanstd(stack, axis=0, ddof=1)
            pi_z = (z_clin - mean) / sd
    valid = np.isfinite(pi_z) & (n_valid >= 2) & (sd > 0)
    pi_z = np.where(valid, pi_z, 0.0)

    os.makedirs(out_dir, exist_ok=True)
    gm_idx = np.flatnonzero(gm_bool.ravel())  # C order, same as data[gm_bool]

    def save(arr, name):
        vol = np.zeros(gm_bool.size, np.float32)
        vol[gm_idx] = np.nan_to_num(arr.astype(np.float32), nan=0.0)
        img = nib.Nifti1Image(vol.reshape(gm_bool.shape), gm_img.affine)
        img.header.set_data_dtype(np.float32)
        img.to_filename(os.path.join(out_dir, f"{bid}_{name}.nii.gz"))

    save(z_clin, "sbc_clinical")
    save(mean, "ref_mean")
    save(sd, "ref_sd")
    save(pi_z, "pi_z")
    save(n_valid.astype(np.float32), "n_ref_valid")
    if cfg["save_reference_stack"]:
        np.save(os.path.join(out_dir, f"{bid}_ref_sbc_stack.npy"), stack.astype(np.float16))

    summary = {
        "bid": bid, "task_index": args.index, "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(), "script_sha256": sha256(os.path.abspath(__file__)),
        "numpy": np.__version__, "nibabel": nib.__version__, "config": cfg,
        "seed_file": seed_path, "n_seed_voxels_in_gm": n_seed, "n_gm_voxels": int(gm_bool.sum()),
        "clinical": info_clin, "n_reference_listed": len(reference), "n_reference_used": len(used),
        "reference_used": used, "reference_info": info_ref, "reference_skipped": skipped,
        "n_gm_voxels_pi_z_undefined": int((~valid).sum()),
        "reference_stack_saved": bool(cfg["save_reference_stack"]),
        "reference_stack_dtype": "float16", "reference_stack_columns": "GM-mask voxels, C order",
    }
    with open(summary_path, "w") as f:   # written last: its presence marks a complete task
        json.dump(summary, f, indent=1)
    print(f"### Done {bid}: {len(used)} reference used, {len(skipped)} skipped -> {out_dir}")


if __name__ == "__main__":
    main()
