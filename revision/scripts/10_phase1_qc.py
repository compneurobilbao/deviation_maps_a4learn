"""Phase 1 sanity checks (gate G1, step 2) on the downloaded DIPC outputs.

For every expected clinical participant (clinical_seed_participants.txt):
  * all output files present; summary.json says 129 references used, none skipped,
    no NaN in the clinical fMRI, no undefined π_Z voxels;
  * maps: float32, finite, zero outside the GM mask, not all-zero (the preprint's
    corrupted-fMRI failure mode), n_ref_valid >= 2 everywhere in GM;
  * π_Z summary (mean / SD / % beyond ±1.96 in GM), clinical vs reference seed coherence.
Optional (--check-stacks N): for N random participants, reload the float16 reference stack and
check that its mean / SD reproduce ref_mean / ref_sd and π_Z.

Group diagnostics (written to the report):
  * clinical seed coherence vs the median reference coherence on the SAME seed (the k bias of
    the preprint SBC; with the fixed SBC, π_Z should no longer scale with it);
  * Spearman correlation between that coherence ratio and the participant's mean π_Z;
  * distribution of per-participant mean π_Z (one-sample test against 0).

Outputs (in --out, on the data drive; they contain participant IDs, never commit them):
  phase1_qc.tsv            one row per participant
  phase1_included.txt      BIDs that pass every check (input to 11_phase1_group_ttest.sh)
  phase1_qc_report.md      counts, failures, group diagnostics

Usage (local, ~/venvs/neurovenv):
  python 10_phase1_qc.py \
      --run-dir  /run/media/teitxe/EOS_202503/A4study/revision_1/deviation_maps/atrophy_w196_bugfix \
      --list     /run/media/teitxe/EOS_202503/A4study/revision_1/participants/clinical_seed_participants.txt \
      --gm-mask  /run/media/teitxe/EOS_202503/A4study/vbm/fMRI/GM_mask_2mm.nii.gz \
      --out      /run/media/teitxe/EOS_202503/A4study/revision_1/g1_phase1/qc \
      [--check-stacks 20] [--n-jobs 4]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import stats

N_REF_EXPECTED = 129
MAPS = ["pi_z", "sbc_clinical", "ref_mean", "ref_sd", "n_ref_valid"]
STACK_TOL = 0.02   # float16 stack: mean/SD reproduced to ~1e-3; π_Z to ~1e-2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="Folder with one <BID>/ subfolder per participant")
    p.add_argument("--list", required=True, help="Expected clinical BIDs (one per line)")
    p.add_argument("--gm-mask", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-ref", type=int, default=N_REF_EXPECTED)
    p.add_argument("--check-stacks", type=int, default=0, metavar="N",
                   help="Re-derive ref_mean/ref_sd/π_Z from the float16 stack for N random participants")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def read_list(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def check_one(bid, run_dir, gm_path, n_ref, check_stack):
    gm = nib.load(gm_path).get_fdata() > 0
    d = os.path.join(run_dir, bid)
    row = {"BID": bid, "fail": []}
    fail = row["fail"]
    paths = {m: os.path.join(d, f"{bid}_{m}.nii.gz") for m in MAPS}
    paths["summary"] = os.path.join(d, f"{bid}_summary.json")
    paths["stack"] = os.path.join(d, f"{bid}_ref_sbc_stack.npy")
    missing = [k for k, v in paths.items() if not os.path.isfile(v)]
    if missing:
        fail.append("missing:" + ",".join(missing))
        if "summary" in missing or "pi_z" in missing:
            return row

    s = json.load(open(paths["summary"]))
    clin = s.get("clinical", {})
    row.update({
        "n_seed_vox": s.get("n_seed_voxels_in_gm"),
        "n_ref_used": s.get("n_reference_used"),
        "n_ref_skipped": len(s.get("reference_skipped", [])),
        "n_pi_z_undefined": s.get("n_gm_voxels_pi_z_undefined"),
        "n_kept": clin.get("n_kept"),
        "mean_fd": clin.get("mean_fd"),
        "clin_nan_vox": clin.get("n_nan_gm_voxels"),
        "coh_clin": clin.get("seed_coherence"),
        "script_sha256": s.get("script_sha256", "")[:12],
    })
    ref_coh = [v.get("seed_coherence") for v in s.get("reference_info", {}).values()
               if v.get("seed_coherence") is not None]
    ref_coh = np.asarray(ref_coh, float)
    row["coh_ref_median"] = float(np.nanmedian(ref_coh)) if ref_coh.size else np.nan
    row["coh_clin_pct_in_ref"] = (float(np.mean(ref_coh < row["coh_clin"]) * 100)
                                  if ref_coh.size and row["coh_clin"] is not None else np.nan)
    row["coh_log_ratio"] = (float(np.log(row["coh_clin"] / row["coh_ref_median"]))
                            if row["coh_clin"] and row["coh_ref_median"] > 0 else np.nan)
    if row["n_ref_used"] != n_ref:
        fail.append(f"n_ref_used={row['n_ref_used']}")
    if row["n_ref_skipped"]:
        fail.append(f"ref_skipped={row['n_ref_skipped']}")
    if row["clin_nan_vox"]:
        fail.append(f"clin_nan_vox={row['clin_nan_vox']}")
    if not row["n_seed_vox"]:
        fail.append("empty_seed")

    vols = {}
    for m in MAPS:
        if m in missing:
            continue
        img = nib.load(paths[m])
        x = np.asarray(img.dataobj, dtype=np.float32)
        if img.get_data_dtype() != np.float32:
            fail.append(f"{m}:dtype={img.get_data_dtype()}")
        if x.shape != gm.shape:
            fail.append(f"{m}:shape")
            continue
        if not np.isfinite(x).all():
            fail.append(f"{m}:nonfinite")
        if np.any(np.nan_to_num(x[~gm]) != 0):
            fail.append(f"{m}:nonzero_outside_gm")
        vols[m] = x[gm]
    if "sbc_clinical" in vols and np.count_nonzero(vols["sbc_clinical"]) < 0.99 * gm.sum():
        fail.append("sbc_clinical:zeros")
    if "n_ref_valid" in vols and vols["n_ref_valid"].min() < 2:
        fail.append("n_ref_valid<2")
    if "pi_z" in vols:
        z = vols["pi_z"]
        if np.count_nonzero(z) == 0:
            fail.append("pi_z:all_zero")
        row.update({
            "pi_z_mean": float(z.mean()), "pi_z_sd": float(z.std()),
            "pi_z_median": float(np.median(z)),
            "pct_lt_m196": float(np.mean(z < -1.96) * 100), "pct_gt_196": float(np.mean(z > 1.96) * 100),
            "pi_z_absmax": float(np.abs(z).max()),
        })
    if "ref_sd" in vols:
        row["ref_sd_median"] = float(np.median(vols["ref_sd"]))

    if check_stack and "stack" not in missing and all(m in vols for m in ("sbc_clinical", "ref_mean", "ref_sd", "pi_z")):
        st = np.load(paths["stack"]).astype(np.float32)
        if st.shape != (row["n_ref_used"], int(gm.sum())):
            fail.append(f"stack:shape={st.shape}")
        else:
            mu = np.nanmean(st, axis=0)
            sd = np.nanstd(st, axis=0, ddof=1)
            pz = (vols["sbc_clinical"] - mu) / sd
            row["stack_dmean_max"] = float(np.nanmax(np.abs(mu - vols["ref_mean"])))
            row["stack_dsd_max"] = float(np.nanmax(np.abs(sd - vols["ref_sd"])))
            row["stack_dpiz_p99"] = float(np.nanpercentile(np.abs(pz - vols["pi_z"]), 99))
            if row["stack_dmean_max"] > STACK_TOL or row["stack_dsd_max"] > STACK_TOL:
                fail.append("stack:mismatch")
    return row


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    expected = read_list(a.list)
    present = sorted(x for x in os.listdir(a.run_dir) if os.path.isdir(os.path.join(a.run_dir, x)) and x.startswith("B"))
    extra = sorted(set(present) - set(expected))
    rng = np.random.default_rng(a.seed)
    stack_bids = set(rng.choice(expected, size=min(a.check_stacks, len(expected)), replace=False)) if a.check_stacks else set()

    gm_n = int((nib.load(a.gm_mask).get_fdata() > 0).sum())
    print(f"[INFO] {len(expected)} expected, {len(present)} folders, GM mask {gm_n} voxels; stack checks: {len(stack_bids)}")
    with ProcessPoolExecutor(a.n_jobs) as ex:
        futs = [ex.submit(check_one, b, a.run_dir, a.gm_mask, a.n_ref, b in stack_bids) for b in expected]
        rows = []
        for i, f in enumerate(futs, 1):
            rows.append(f.result())
            if i % 50 == 0:
                print(f"    {i}/{len(expected)}")

    cols = ["BID", "ok", "fail", "n_seed_vox", "n_ref_used", "n_ref_skipped", "n_pi_z_undefined", "n_kept",
            "mean_fd", "clin_nan_vox", "coh_clin", "coh_ref_median", "coh_clin_pct_in_ref", "coh_log_ratio",
            "pi_z_mean", "pi_z_sd", "pi_z_median", "pct_lt_m196", "pct_gt_196", "pi_z_absmax", "ref_sd_median",
            "stack_dmean_max", "stack_dsd_max", "stack_dpiz_p99", "script_sha256"]
    for r in rows:
        r["ok"] = int(not r["fail"])
        r["fail"] = ";".join(r["fail"])
    with open(os.path.join(a.out, "phase1_qc.tsv"), "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join("" if r.get(c) is None else (f"{r[c]:.6g}" if isinstance(r.get(c), float) else str(r[c]))
                              for c in cols) + "\n")
    ok = [r for r in rows if r["ok"]]
    with open(os.path.join(a.out, "phase1_included.txt"), "w") as f:
        f.write("\n".join(r["BID"] for r in ok) + "\n")

    # ---- group diagnostics on the participants that pass ----
    def arr(k):
        return np.array([r.get(k, np.nan) for r in ok], float)
    lr, mz, fd = arr("coh_log_ratio"), arr("pi_z_mean"), arr("mean_fd")
    shas = sorted({r.get("script_sha256") for r in rows if r.get("script_sha256")})
    L = ["# Phase 1 QC report (atrophy_w196_bugfix)", "",
         f"- run dir: `{a.run_dir}`",
         f"- expected {len(expected)} · folders {len(present)} · extra folders {len(extra)} · **pass {len(ok)}** · fail {len(rows) - len(ok)}",
         f"- GM mask voxels: {gm_n} · script sha256 prefixes: {', '.join(shas)}",
         f"- stack re-derivation checked on {len(stack_bids)} participants", ""]
    bad = [r for r in rows if not r["ok"]]
    if bad:
        L += ["## Failures", "", "| BID | reasons |", "|---|---|"] + [f"| {r['BID']} | {r['fail']} |" for r in bad] + [""]
        L += ["(BIDs above are A4 IDs: keep this report on the data drive.)", ""]
    if stack_bids:
        sr = [r for r in rows if r["BID"] in stack_bids and "stack_dmean_max" in r]
        if sr:
            L += [f"Stack check: max |Δmean| {max(r['stack_dmean_max'] for r in sr):.2e}, "
                  f"max |ΔSD| {max(r['stack_dsd_max'] for r in sr):.2e}, "
                  f"max p99 |Δπ_Z| {max(r['stack_dpiz_p99'] for r in sr):.2e}", ""]

    def q(x):
        x = x[np.isfinite(x)]
        return f"median {np.median(x):.3f} [IQR {np.percentile(x, 25):.3f}, {np.percentile(x, 75):.3f}], range {x.min():.3f}–{x.max():.3f}"
    L += ["## Distributions (passing participants)", "",
          f"- seed voxels in GM: {q(arr('n_seed_vox'))}",
          f"- kept frames: {q(arr('n_kept'))}; mean FD: {q(fd)}",
          f"- per-participant mean π_Z in GM: {q(mz)}",
          f"- per-participant SD π_Z in GM: {q(arr('pi_z_sd'))}",
          f"- % GM voxels π_Z < −1.96: {q(arr('pct_lt_m196'))} (2.5 expected under the null)",
          f"- % GM voxels π_Z > +1.96: {q(arr('pct_gt_196'))}", ""]
    t = stats.ttest_1samp(mz[np.isfinite(mz)], 0)
    w = stats.wilcoxon(lr[np.isfinite(lr)])
    m = np.isfinite(lr) & np.isfinite(mz)
    rho = stats.spearmanr(lr[m], mz[m])
    rho_fd = stats.spearmanr(fd[np.isfinite(fd) & np.isfinite(mz)], mz[np.isfinite(fd) & np.isfinite(mz)])
    ratio = np.exp(np.nanmedian(lr))
    L += ["## Bias diagnostics", "",
          f"- mean π_Z vs 0: mean {np.nanmean(mz):.4f}, t({t.df}) = {t.statistic:.2f}, p = {t.pvalue:.3g}",
          f"- clinical / reference seed coherence (same seed): median ratio {ratio:.3f}, Wilcoxon on log ratio p = {w.pvalue:.3g}; "
          f"clinical coherence percentile within its reference: {q(arr('coh_clin_pct_in_ref'))}",
          f"- Spearman(log coherence ratio, mean π_Z) = {rho.statistic:.3f}, p = {rho.pvalue:.3g}  "
          "(preprint SBC: π_Z scaled with coherence; the fixed SBC should weaken this)",
          f"- Spearman(mean FD, mean π_Z) = {rho_fd.statistic:.3f}, p = {rho_fd.pvalue:.3g}", ""]
    rep = os.path.join(a.out, "phase1_qc_report.md")
    with open(rep, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[DONE] {rep}")
    return 0 if len(ok) == len(expected) else 1


if __name__ == "__main__":
    sys.exit(main())
