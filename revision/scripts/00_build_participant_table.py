#!/usr/bin/env python3
"""
00_build_participant_table.py
=============================

Master participant table for the revision: one row per A4/LEARN participant in the A-T-CU reference
or the A+CU clinical group, with every variable and data-availability flag the later analyses need.

Group rules (same as the preprint, 0_make_wmap_design_matrix.py):
    pTau217  = first non-missing measurement with VISCODE <= 66 (STAT == "")
    reference (A-T-) = SUVRCER < 1.10 and pTau217 < 0.2 U/ml
    clinical  (A+)   = SUVRCER >= 1.15 (any pTau217); T+ if pTau217 >= 0.2
    Only participants with TIV and a pTau217 value (inner joins), as in the preprint.

Outputs (in <results_root>/participants/):
    participants.tsv                 the table
    reference_participants.txt       A- with VBM in the normative model AND usable fMRI (DIPC input)
    clinical_seed_participants.txt   A+ with VBM, usable fMRI and a non-empty W<=-1.96 seed (DIPC input)
    (the two lists are also written to revision/dipc/participants/, which is git-ignored)
    participants_summary.txt         counts, for the planning notes

"Usable fMRI" = <BID>.nii.gz and <BID>.1D exist and there is no <BID>.nii.gz.bad marker.

Usage:
    python 00_build_participant_table.py [--a4-root /run/media/teitxe/EOS_202503/A4study]
"""
import argparse
import os

import nibabel as nib
import numpy as np
import polars as pl

PTAU_CUTOFF = 0.2
SUVR_NEG, SUVR_POS = 1.10, 1.15
FD_THRESHOLD = 0.3


def read_list(path):
    with open(path) as f:
        return [li.strip().replace(".nii.gz", "") for li in f if li.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a4-root", default="/run/media/teitxe/EOS_202503/A4study")
    ap.add_argument("--results-root", default=None, help="default: <a4-root>/revision_1")
    ap.add_argument("--dipc-lists-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                             "..", "dipc", "participants"),
                    help="also write the two DIPC input lists here (git-ignored; copied to DIPC with revision/)")
    args = ap.parse_args()
    root = args.a4_root
    vbm = os.path.join(root, "vbm")
    out_dir = os.path.join(args.results_root or os.path.join(root, "revision_1"), "participants")
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- clinical / demographic data ----------------
    subj = pl.read_csv(os.path.join(root, "document", "SUBJINFO.csv"), infer_schema=False).filter(
        pl.col("SUBSTUDY").is_in(["A4", "LEARN"]))
    assert subj["BID"].is_unique().all()
    tiv = pl.read_csv(os.path.join(root, "document", "TIV.tsv"), separator="\t", infer_schema=False)
    ptau = (pl.read_csv(os.path.join(vbm, "fMRI", "biomarker_pTau217.csv"), infer_schema=False)
            .filter((pl.col("STAT") == "") | pl.col("STAT").is_null())
            .filter(pl.col("SUBSTUDY").is_in(["A4", "LEARN"]))
            .with_columns(pl.col("ORRES").replace(["<LLOQ", ">ULOQ"], [None, None]).cast(pl.Float64).alias("pTau217"),
                          pl.col("VISCODE").cast(pl.Int64))
            .filter(pl.col("VISCODE") <= 66)
            .sort(["BID", "VISCODE"]).unique(subset="BID", keep="first", maintain_order=True)
            .select(["BID", "pTau217", pl.col("ORRES").alias("pTau217_RAW"), pl.col("VISCODE").alias("pTau217_VISCODE")]))

    num = lambda c: pl.when(pl.col(c).is_in(["NA", ""])).then(None).otherwise(pl.col(c)).cast(pl.Float64)
    df = (subj.join(tiv, on="BID", how="inner").join(ptau, on="BID", how="inner")
          .with_columns(num("SUVRCER").alias("SUVRCER"), num("AMYLCENT").alias("CENTILOID"),
                        num("AGEYR").alias("AGE"), num("EDCCNTU").alias("EDUCATION"),
                        num("MMSETSV1").alias("MMSE"), num("eTIV").alias("eTIV"),
                        pl.col("SEX").cast(pl.Int64).alias("SEX"),
                        pl.when(pl.col("APOEGN").is_in(["NA", ""])).then(None)
                        .otherwise(pl.col("APOEGN").str.count_matches("E4")).alias("APOE_E4_COUNT"),
                        pl.when(pl.col("TX") == "NA").then(None).otherwise(pl.col("TX")).alias("TX"))
          .with_columns(
              pl.when(pl.col("SUVRCER") < SUVR_NEG).then(pl.lit("A-"))
              .when(pl.col("SUVRCER") >= SUVR_POS).then(pl.lit("A+")).otherwise(None).alias("AMYLOID"),
              # <LLOQ (below quantification) is T-, >ULOQ is T+. The preprint left them as null,
              # which excluded <LLOQ A- from the reference and counted <LLOQ A+ as T+.
              pl.when(pl.col("pTau217_RAW") == "<LLOQ").then(pl.lit("T-"))
              .when(pl.col("pTau217_RAW") == ">ULOQ").then(pl.lit("T+"))
              .when(pl.col("pTau217").is_null()).then(None)
              .when(pl.col("pTau217") >= PTAU_CUTOFF).then(pl.lit("T+")).otherwise(pl.lit("T-")).alias("TAU"),
              # Preprint reference rule: numeric pTau217 < 0.2 (so <LLOQ participants were excluded)
              ((pl.col("pTau217") < PTAU_CUTOFF).fill_null(False)).alias("_PREPRINT_TNEG"))
          .with_columns(
              # Reference kept identical to the preprint (normative VBM model of 245) for now; see D9.
              pl.when((pl.col("AMYLOID") == "A-") & pl.col("_PREPRINT_TNEG")).then(pl.lit("reference"))
              .when(pl.col("AMYLOID") == "A+").then(pl.lit("clinical")).otherwise(None).alias("GROUP"))
          .filter(pl.col("GROUP").is_not_null())
          .select(["BID", "SUBSTUDY", "GROUP", "AMYLOID", "TAU", "SUVRCER", "CENTILOID", "pTau217",
                   "pTau217_RAW", "pTau217_VISCODE", "AGE", "SEX", "EDUCATION", "APOEGN", "APOE_E4_COUNT", "TX", "eTIV", "MMSE"])
          .sort("BID"))

    # ---------------- imaging availability ----------------
    nm = os.path.join(vbm, "normative_model_w_scores")
    in_norm = set(read_list(os.path.join(nm, "vbm_normative_model_merge_list.txt")))
    in_clin = set(read_list(os.path.join(nm, "vbm_clinical_merge_list.txt")))
    has_vbm = {f.replace(".nii.gz", "") for f in os.listdir(os.path.join(vbm, "all_s3")) if f.endswith(".nii.gz")}
    fdir = os.path.join(vbm, "fMRI", "data2mm_w0")
    seed_dir = os.path.join(nm, "w_scores", "atrophy_seeds")
    devmap_dir = os.path.join(vbm, "normative_fMRI_deviation_clinical_pop")
    gm_fmri = nib.load(os.path.join(vbm, "fMRI", "GM_mask_2mm.nii.gz")).get_fdata() > 0

    rows = []
    for bid in df["BID"]:
        r = {"BID": bid, "HAS_VBM": bid in has_vbm, "IN_NORMATIVE_VBM_MODEL": bid in in_norm,
             "IN_CLINICAL_VBM_LIST": bid in in_clin}
        p = os.path.join(fdir, f"{bid}.nii.gz")
        r["HAS_FMRI"] = os.path.exists(p)
        r["HAS_FD"] = os.path.exists(p.replace(".nii.gz", ".1D"))
        r["FMRI_BAD"] = os.path.exists(p + ".bad")
        r["FMRI_USABLE"] = r["HAS_FMRI"] and r["HAS_FD"] and not r["FMRI_BAD"]
        if r["HAS_FD"]:
            fd = np.loadtxt(p.replace(".nii.gz", ".1D"))
            r.update(N_FRAMES=len(fd), MEAN_FD=float(fd.mean()), MAX_FD=float(fd.max()),
                     N_KEPT_FD03=int((fd <= FD_THRESHOLD).sum()))
        sp = os.path.join(seed_dir, f"atrophy_seed_{bid}.nii.gz")
        if os.path.exists(sp):
            s = nib.load(sp).get_fdata() > 0
            r["SEED196_VOX_VBMGM"] = int(s.sum())
            r["SEED196_VOX_FMRIGM"] = int((s & gm_fmri).sum())
        r["HAS_PREPRINT_DEVMAP"] = os.path.isdir(os.path.join(devmap_dir, f"{bid}_atrophy_seed_deviation_map"))
        rows.append(r)
    img = pl.DataFrame(rows, infer_schema_length=None)
    df = df.join(img, on="BID", how="left")

    # DIPC input lists
    ref = df.filter((pl.col("GROUP") == "reference") & pl.col("IN_NORMATIVE_VBM_MODEL") & pl.col("FMRI_USABLE"))
    clin = df.filter((pl.col("GROUP") == "clinical") & pl.col("IN_CLINICAL_VBM_LIST") & pl.col("FMRI_USABLE")
                     & (pl.col("SEED196_VOX_FMRIGM") > 0))
    df = df.with_columns(pl.col("BID").is_in(ref["BID"].implode()).alias("IN_REVISION_REFERENCE"),
                         pl.col("BID").is_in(clin["BID"].implode()).alias("IN_REVISION_CLINICAL_196"))
    df.write_csv(os.path.join(out_dir, "participants.tsv"), separator="\t", null_value="NA")
    os.makedirs(args.dipc_lists_dir, exist_ok=True)
    for name, d in [("reference_participants.txt", ref), ("clinical_seed_participants.txt", clin)]:
        for folder in (out_dir, args.dipc_lists_dir):
            with open(os.path.join(folder, name), "w") as f:
                f.write("\n".join(d["BID"].to_list()) + "\n")

    # Summary
    g = lambda grp: df.filter(pl.col("GROUP") == grp)
    lines = []
    for grp, vbm_col in [("reference", "IN_NORMATIVE_VBM_MODEL"), ("clinical", "IN_CLINICAL_VBM_LIST")]:
        d = g(grp)
        dv = d.filter(pl.col(vbm_col))
        lines += [f"[{grp}] all with TIV+pTau217: {len(d)}",
                  f"[{grp}] in preprint VBM list ({vbm_col}): {len(dv)}",
                  f"[{grp}]   + fMRI and FD present: {dv.filter(pl.col('HAS_FMRI') & pl.col('HAS_FD')).height}",
                  f"[{grp}]   + flagged .bad (NaN fMRI): {dv.filter(pl.col('FMRI_BAD')).height}",
                  f"[{grp}]   + usable fMRI: {dv.filter(pl.col('FMRI_USABLE')).height}"]
    c = g("clinical").filter(pl.col("IN_CLINICAL_VBM_LIST"))
    lines += [f"[clinical] usable fMRI but empty W<=-1.96 seed: "
              f"{c.filter(pl.col('FMRI_USABLE') & (pl.col('SEED196_VOX_FMRIGM') == 0)).height}",
              f"[clinical] preprint deviation maps: {c.filter(pl.col('HAS_PREPRINT_DEVMAP')).height}",
              f"REVISION reference (DIPC): {ref.height}", f"REVISION clinical at W<=-1.96 (DIPC): {clin.height}",
              f"REVISION clinical T+ / T-: {clin.filter(pl.col('TAU') == 'T+').height} / "
              f"{clin.filter(pl.col('TAU') == 'T-').height}"]
    txt = "\n".join(lines)
    with open(os.path.join(out_dir, "participants_summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
