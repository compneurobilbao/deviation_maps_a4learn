"""Design matrices for the covariate-adjusted one-sample models of π_Z (Phase 1 / gate G1 follow-up).

Rows follow the included list (= the 4D merge order of 11_phase1_group_ttest.sh). Column 1 is the
intercept, which 11_… tests with contrasts ±1.

  coh_fd : [1, log(coh_clin / median coh_ref), mean_FD − mean(mean_FD)]
           The coherence term is NOT centred: the intercept is the mean π_Z for a participant whose seed
           is as coherent in their own scan as in the median reference (log ratio = 0), i.e. the
           deviation that is not explained by lower seed coherence. Mean FD is centred.
  coh_c  : [1, log ratio − mean, mean_FD − mean] (centred: intercept = group mean π_Z; the coherence
           term then only removes variance). Reported for comparison.

Coherence = SD of the mean of the z-scored seed voxels (sqrt of the mean inter-voxel correlation);
coh_ref = the same seed in each of the 129 reference scans (summary.json → reference_info).

Usage:
  python 13_group_designs.py --qc  <qc>/phase1_qc.tsv --list <qc>/phase1_included.txt --out <dir>
Writes design_<name>.txt (no header) + design_<name>_columns.txt + design_summary.txt.
"""
import argparse
import csv
import os

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qc", required=True)
    p.add_argument("--list", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    qc = {r["BID"]: r for r in csv.DictReader(open(a.qc), delimiter="\t")}
    bids = [ln.strip() for ln in open(a.list) if ln.strip()]
    lr = np.array([float(qc[b]["coh_log_ratio"]) for b in bids])
    fd = np.array([float(qc[b]["mean_fd"]) for b in bids])
    if not (np.isfinite(lr).all() and np.isfinite(fd).all()):
        raise SystemExit("non-finite covariate values")
    one = np.ones_like(lr)
    designs = {
        "coh_fd": (np.c_[one, lr, fd - fd.mean()], ["intercept", "log_coh_ratio (uncentred)", "mean_fd (centred)"]),
        "coh_c": (np.c_[one, lr - lr.mean(), fd - fd.mean()], ["intercept", "log_coh_ratio (centred)", "mean_fd (centred)"]),
    }
    lines = [f"n = {len(bids)}",
             f"log coherence ratio: mean {lr.mean():.4f}, SD {lr.std(ddof=1):.4f}, median {np.median(lr):.4f}",
             f"mean FD: mean {fd.mean():.4f}, SD {fd.std(ddof=1):.4f}",
             f"r(log ratio, FD) = {np.corrcoef(lr, fd)[0, 1]:.3f}"]
    for name, (X, cols) in designs.items():
        np.savetxt(os.path.join(a.out, f"design_{name}.txt"), X, fmt="%.8f")
        with open(os.path.join(a.out, f"design_{name}_columns.txt"), "w") as f:
            f.write("\n".join(cols) + "\n")
        lines.append(f"design_{name}: {X.shape}, cond = {np.linalg.cond(X):.1f}")
    with open(os.path.join(a.out, "design_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
