import marimo

__generated_with = "0.19.7"
app = marimo.App()


@app.cell
def _():
    import os

    import marimo as mo
    import numpy as np
    import polars as pl
    import statsmodels.formula.api as smf
    import plotnine as p9

    from scipy.stats import norm, beta
    from sklearn.neighbors import KernelDensity
    from scipy.optimize import fsolve
    return KernelDensity, fsolve, mo, np, os, p9, pl


@app.cell
def _(os):
    wd = "/media/teitxe/EOS_202503/A4study/vbm/"
    if not os.path.exists(wd):
        wd = wd.replace("/media", "/run/media")
    return (wd,)


@app.cell
def _(os):
    data_dir = os.path.abspath("../data/document")
    return (data_dir,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Load subject info (all, no matter if amyloid positive or negative)
    """)
    return


@app.cell
def _(data_dir, os, pl):
    df_subjinfo = pl.read_csv(os.path.join(data_dir, "SUBJINFO.csv"),
                             has_header=True, infer_schema=False,
                             separator=","
                             ).filter((pl.col("SUBSTUDY") == "A4") | (pl.col("SUBSTUDY") == "LEARN")
                             ).with_columns(
                                pl.when(pl.col("SUBSTUDY") == "A4")
                                .then(pl.lit("elevated_amyloid"))
                                .otherwise(pl.lit("normal_amyloid")).alias("AMYLOID_STATUS")
                             )
    df_subjinfo.head(3)

    # Ensure there are no BID duplicates
    assert(len(df_subjinfo) == len(df_subjinfo["BID"].unique()))
    return (df_subjinfo,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Load TIV and join with subjinfo dataframe
    """)
    return


@app.cell
def _(data_dir, os, pl):
    df_tiv = pl.read_csv(os.path.join(os.path.dirname(data_dir), "TIV.tsv"),
                          has_header=True, infer_schema=False,
                          separator="\t")
    df_tiv
    return (df_tiv,)


@app.cell
def _(df_subjinfo, df_tiv):
    df_subjinfo_with_tiv = df_subjinfo.join(df_tiv, on="BID", how="inner")
    # Ensure there are no BID duplicates after the join
    assert len(df_subjinfo_with_tiv["BID"].unique()) == len(df_subjinfo_with_tiv)
    return (df_subjinfo_with_tiv,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Load subject pTau217 info

    We take only the first visit in which pTau217 was measured.
    """)
    return


@app.cell
def _(data_dir, os, pl):
    df_tau = pl.read_csv(os.path.join(data_dir, "biomarker_pTau217.csv"),
                          has_header=True, infer_schema=False,
                          separator=",").filter((pl.col("STAT") == "")
                          ).select(["SUBSTUDY", "BID", "VISCODE", "ORRES"]
                          ).filter((pl.col("SUBSTUDY") == "A4") | (pl.col("SUBSTUDY") == "LEARN")
                          ).with_columns(pl.col("ORRES").replace(["<LLOQ",">ULOQ"], [None, None])
                          ).with_columns(pl.col("VISCODE").cast(pl.Int64)
                          ).filter(pl.col("VISCODE") <= 66
                          ).rename({"ORRES": "pTau217"})

    # Take the first visit of each BID. Do it in polars
    df_tau_first = df_tau.sort(["BID", "VISCODE"]).unique(subset="BID", keep="first"
                               ).drop("SUBSTUDY")
    df_tau_first
    return (df_tau_first,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Join the tau info with the df_subjinfo
    """)
    return


@app.cell
def _(df_subjinfo_with_tiv, df_tau_first):
    df_subjinfo_tiv_tau = df_subjinfo_with_tiv.join(df_tau_first, on="BID", how="inner")
    df_subjinfo_tiv_tau.head(3)
    return (df_subjinfo_tiv_tau,)


@app.cell
def _(df_subjinfo_tiv_tau, pl):
    bids_amyloid_negative = df_subjinfo_tiv_tau.with_columns(
        pl.col("SUVRCER").cast(pl.Float64)
    ).filter(
        pl.col("SUVRCER") < 1.10
    ).select(pl.col("BID")).to_series().to_list()

    bids_amyloid_positive = df_subjinfo_tiv_tau.with_columns(
        pl.col("SUVRCER").cast(pl.Float64)
    ).filter(
        pl.col("SUVRCER") >= 1.15
    ).select(pl.col("BID")).to_series().to_list()
    return bids_amyloid_negative, bids_amyloid_positive


@app.cell
def _(bids_amyloid_negative, bids_amyloid_positive):
    print(f"Number of amyloid negative subjects: {len(bids_amyloid_negative)}")
    print(f"Number of amyloid positive subjects: {len(bids_amyloid_positive)}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### In theory A4 participants are all A+, but let's check below:
    """)
    return


@app.cell
def _(df_subjinfo_tiv_tau):
    df_subjinfo_tiv_tau["SUBSTUDY"].value_counts()
    return


@app.cell
def _(mo):
    mo.md(r"""
    It doesn't overlap perfectly, so we follow our criterion of SUVR filtering instead.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Join the pTau217 data with the rest of the clinical data
    Check the differences of pTau217 in the A+ and the A- groups
    """)
    return


@app.cell
def _(bids_amyloid_negative, bids_amyloid_positive, df_subjinfo_tiv_tau, pl):
    df_subjinfo_tiv_tau_status = df_subjinfo_tiv_tau.filter(
            pl.col("BID").is_in(bids_amyloid_negative + bids_amyloid_positive)
        ).with_columns(
            pl.lit("negative").alias("amyloid_status_suvr")
        ).with_columns(
            pl.when(pl.col("BID").is_in(bids_amyloid_positive))
            .then(pl.lit("positive"))
            .otherwise(pl.lit("negative"))
            .alias("amyloid_status_suvr")
        )
    df_subjinfo_tiv_tau_status.head(3)
    return (df_subjinfo_tiv_tau_status,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Find the pTau cutoff
    Kernel Density Estimation
    """)
    return


@app.cell
def _(KernelDensity, df_subjinfo_tiv_tau_status, fsolve, np):
    ptau_array = df_subjinfo_tiv_tau_status["pTau217"].to_numpy().astype(np.float64)
    amyloid_array = df_subjinfo_tiv_tau_status["amyloid_status_suvr"].to_numpy()

    ptau_array_ = ptau_array[~np.isnan(ptau_array)]
    amyloid_array_ = amyloid_array[~np.isnan(ptau_array)]

    ptau_neg = ptau_array_[amyloid_array_ == "negative"]
    ptau_pos = ptau_array_[amyloid_array_ == "positive"]

    kde_neg = KernelDensity(kernel='gaussian', bandwidth="scott").fit(ptau_neg.reshape(-1, 1))
    kde_pos = KernelDensity(kernel='gaussian', bandwidth="scott").fit(ptau_pos.reshape(-1, 1))

    def f_neg(x):
        return np.exp(kde_neg.score_samples(np.array([x])))

    def f_pos(x):
        return np.exp(kde_pos.score_samples(np.array([x])))

    def diff(x):
        return f_pos(x) - f_neg(x)

    x_0 = 0.2
    cutoff = fsolve(diff, x_0)[0]
    print(f"Cutoff pTau217 value (KDE method): {cutoff:.4f} U/mL")

    # Can we find an optimal pTau217 threshold that best separates the two amyloid groups?
    # Way easier than using KDE intersection, and also supervised.
    best_cutoff = 0
    best_accuracy = 0
    for thresh in np.linspace(0, 2, 10000):
        preds = np.where(ptau_array_ >= thresh, "positive", "negative")
        accuracy = np.mean(preds == amyloid_array_)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_cutoff = thresh
    print(f"Best cutoff: {best_cutoff:.4f} with accuracy: {best_accuracy:.4f}")
    return (best_cutoff,)


@app.cell
def _(mo):
    mo.md(r"""
    We're going to set the pTau217 threshold to 0.2 U/ml because in [this paper from Reisa Sperling](https://doi.org/10.14283/jpad.2024.122) we can see that the PACC stayed stable for over 5 years, which is a trait we want in our normative population.
    """)
    return


@app.cell
def _(df_subjinfo_tiv_tau_status):
    df_subjinfo_tiv_tau_status["pTau217"].describe()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### pTau217 cutoff (classification optimized)
    """)
    return


@app.cell
def _(best_cutoff, df_subjinfo_tiv_tau_status, p9, pl):
    df_to_plot = df_subjinfo_tiv_tau_status.with_columns(
        pl.col("pTau217").cast(pl.Float64).alias("pTau217")
    )
    (
        p9.ggplot(df_to_plot.to_pandas(), p9.aes(x="pTau217", fill="amyloid_status_suvr"))
        + p9.geom_histogram(binwidth=0.01, position="identity", alpha=0.5)
        + p9.theme(figure_size=(4, 3))
        # Make vertical line at cutoff
        + p9.geom_vline(xintercept=best_cutoff, linetype="dashed", color="red")
        + p9.labs(title="pTau217 cutoff optimizing for amyloid positivity")
    )
    return (df_to_plot,)


@app.cell
def _(mo):
    mo.md(r"""
    ### pTau217 cutoff (from Reisa's paper)
    """)
    return


@app.cell
def _(df_to_plot, p9):
    (
        p9.ggplot(df_to_plot.to_pandas(), p9.aes(x="pTau217", fill="amyloid_status_suvr"))
        + p9.geom_histogram(binwidth=0.01, position="identity", alpha=0.5)
        + p9.theme(figure_size=(4, 3))
        # Make vertical line at cutoff
        + p9.geom_vline(xintercept=0.2, linetype="dashed", color="red")
        + p9.labs(title="pTau217 cutoff based on Reisa's paper")
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check which BIDs have vbm s3 data and make the merge list
    """)
    return


@app.cell
def _(Unknown, os):
    # Read the all_s3_baseline_list.txt. These are the BIDs which have vbm s3 data
    with open(os.path.abspath('../data/all_s3_baseline_list.txt'), 'r') as _f:
        vbm_s3_data_list = _f.read().splitlines()
    vbm_s3_data_list: list[Unknown | str] = [p.replace('./', '').replace('.nii.gz', '') for p in vbm_s3_data_list]
    return (vbm_s3_data_list,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Get the BIDs of the Amyloid Negative + Tau Negative participants
    """)
    return


@app.cell
def _(df_subjinfo_tiv_tau_status, pl):
    # For the normative model, we need the bids_amyloid_and_tau_negative list
    reisas_cutoff = 0.2
    bids_amyloid_and_tau_negative = df_subjinfo_tiv_tau_status.filter(
        (pl.col("pTau217").cast(pl.Float64) < reisas_cutoff) &
        (pl.col("amyloid_status_suvr") == "negative")
    )["BID"]
    print("Number of amyloid and pTau217 negative subjects (normative pop.):", len(bids_amyloid_and_tau_negative))

    bids_amyloid_positive_and_whatever_tau = df_subjinfo_tiv_tau_status.filter(
        pl.col("amyloid_status_suvr") == "positive"
    )["BID"]
    print("Number of amyloid positive subjects (clinical pop., irrespective of tau status):", len(bids_amyloid_positive_and_whatever_tau))

    bids_amyloid_negative_and_tau_positive = df_subjinfo_tiv_tau_status.filter(
        (pl.col("pTau217").cast(pl.Float64) >= reisas_cutoff) &
        (pl.col("amyloid_status_suvr") == "negative")
    )["BID"]
    print("Number of amyloid negative but pTau217 positive subjects:", len(bids_amyloid_negative_and_tau_positive))
    return (
        bids_amyloid_and_tau_negative,
        bids_amyloid_positive_and_whatever_tau,
    )


@app.cell
def _(
    bids_amyloid_and_tau_negative,
    bids_amyloid_positive_and_whatever_tau,
    df_subjinfo_tiv_tau_status,
    os,
    pl,
    vbm_s3_data_list,
):
    # ======== NORMATIVE MODEL FOR AMYLOID and pTau217 NEGATIVE ==========
    # Now check which of these have data in the bids_amyloid_and_tau_negative list
    bids_normative_with_data_and_vbm = [el for el in vbm_s3_data_list if el in bids_amyloid_and_tau_negative]
    df_subjinfo_s3_normative = df_subjinfo_tiv_tau_status.filter(
        pl.col('BID').is_in(bids_normative_with_data_and_vbm)
    )

    # The merge list is "bids_normative_with_data_and_vbm" because these have also the VBM s3 data
    # we need to use for estimating the normative model
    assert len(df_subjinfo_s3_normative) == len(bids_normative_with_data_and_vbm)

    # Check that there are no duplicates in the BIDs
    assert len(df_subjinfo_s3_normative) == len(set(df_subjinfo_s3_normative['BID'].to_list()))
    merge_list = [el + '.nii.gz' for el in df_subjinfo_s3_normative['BID'].to_list()]

    if os.path.exists('/media/teitxe/EOS_202503'):
        # Now make the merge list
        os.makedirs('/media/teitxe/EOS_202503/A4study/vbm/normative_model_w_scores', exist_ok=True)
        save_file = '/media/teitxe/EOS_202503/A4study/vbm/normative_model_w_scores/vbm_normative_model_merge_list.txt'
        with open(save_file, 'w') as f:
        # Save it
            for el in merge_list:
                f.write(f'{el}\n')

    # Make the design matrix
    design_matrix = df_subjinfo_s3_normative.select(["AGEYR", "SEX", "eTIV"]).with_columns([
        pl.lit(1).alias("Intercept"),
        (pl.col("AGEYR").cast(pl.Float32)**2).alias("AGEYR_sq")
    ]).select(["Intercept", "AGEYR", "AGEYR_sq", "SEX", "eTIV"])
    print(f"Number of subjects for normative model (amyloid and pTau217 negative with VBM s3 data): {len(design_matrix)}")

    # Save it
    design_matrix.write_csv(os.path.join(os.path.dirname(save_file),
                                         "vbm_normative_model_design_matrix.txt"),
                            include_header=False, separator=" ")


    # ======== DESIGN MATRIX FOR THE CLINICAL POPULATION ==========
    # The rest: amyloid positive irrespective of tau status
    bids_clinical_with_data_and_vbm = [el for el in vbm_s3_data_list if el in bids_amyloid_positive_and_whatever_tau]
    assert len(bids_clinical_with_data_and_vbm) + len(bids_normative_with_data_and_vbm) == 1245

    df_subjinfo_s3_clinical = df_subjinfo_tiv_tau_status.filter(pl.col('BID').is_in(bids_clinical_with_data_and_vbm))

    design_matrix_clinical = df_subjinfo_s3_clinical.select(["AGEYR", "SEX", "eTIV"]).with_columns([
        pl.lit(1).alias("Intercept"),
        (pl.col("AGEYR").cast(pl.Float32)**2).alias("AGEYR_sq")
    ]).select(["Intercept", "AGEYR", "AGEYR_sq", "SEX", "eTIV"])
    print(f"Number of subjects for clinical model (amyloid positive or pTau217 positive with VBM s3 data): {len(design_matrix_clinical)}")

    merge_list_clinical = [el + '.nii.gz' for el in df_subjinfo_s3_clinical['BID'].to_list()]
    if os.path.exists('/media/teitxe/EOS_202503'):
        # Now make the merge list
        os.makedirs('/media/teitxe/EOS_202503/A4study/vbm/normative_model_w_scores', exist_ok=True)
        save_file = '/media/teitxe/EOS_202503/A4study/vbm/normative_model_w_scores/vbm_clinical_merge_list.txt'
        with open(save_file, 'w') as f:
        # Save it
            for el in merge_list_clinical:
                f.write(f'{el}\n')

    # Save it
    design_matrix_clinical.write_csv(os.path.join(os.path.dirname(save_file),
                                                  "vbm_clinical_model_design_matrix.txt"),
                                     include_header=False, separator=" ")
    return (save_file,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Make the contrast matrix for the GLM
    """)
    return


@app.cell
def _(os, save_file):
    contrast = ["0 1 0 0 0", "0 -1 0 0 0"]
    contrast_file = os.path.join(os.path.dirname(save_file),
                                 "vbm_normative_model_contrast.txt")
    with open(contrast_file, 'w') as file:
        for con in contrast:
            file.write(f"{con}\n")
    return


@app.cell
def _(mo):
    mo.md(r"""
    # Make the design matrix for the W240 subjects
    """)
    return


@app.cell
def _(os):
    # Read the all_s3_w240_list.txt. These are the BIDs which have vbm s3 data
    with open(os.path.abspath('../data/all_s3_w240_list.txt'), 'r') as _f:
        vbm_w240_s3_data_list = _f.read().splitlines()
    vbm_w240_s3_data_list: list = [p.replace('./', '').replace('.nii.gz', '') for p in vbm_w240_s3_data_list]
    return (vbm_w240_s3_data_list,)


@app.cell
def _(
    bids_amyloid_positive_and_whatever_tau,
    df_subjinfo_tiv_tau_status,
    os,
    pl,
    vbm_w240_s3_data_list,
    wd,
):
    # ======== DESIGN MATRIX FOR THE CLINICAL POPULATION ==========
    # The rest: amyloid positive irrespective of tau status
    bids_clinical_with_data_and_vbm_w240 = [el for el in vbm_w240_s3_data_list if el in bids_amyloid_positive_and_whatever_tau]

    df_subjinfo_s3_w240_clinical = df_subjinfo_tiv_tau_status.filter(pl.col('BID').is_in(bids_clinical_with_data_and_vbm_w240))

    design_matrix_clinical_w240 = df_subjinfo_s3_w240_clinical.select(["AGEYR", "SEX", "eTIV"]).with_columns([
        pl.lit(1).alias("Intercept"),
        (pl.col("AGEYR").cast(pl.Float32)**2).alias("AGEYR_sq")
    ]).select(["Intercept", "AGEYR", "AGEYR_sq", "SEX", "eTIV"])
    print(f"Number of subjects for clinical model (amyloid positive or pTau217 positive with VBM s3 data): {len(design_matrix_clinical_w240)}")

    merge_list_clinical_w240 = [el + '.nii.gz' for el in df_subjinfo_s3_w240_clinical['BID'].to_list()]
    if os.path.exists(wd):
        # Now make the merge list
        os.makedirs(os.path.join(wd, 'normative_model_w_scores'), exist_ok=True)
        save_file_w240 = os.path.join(wd, 'normative_model_w_scores/vbm_w240_clinical_merge_list.txt')
        with open(save_file_w240, 'w') as f_w240:
        # Save it
            for el_240 in merge_list_clinical_w240:
                f_w240.write(f'{el_240}\n')

    # Save it
    design_matrix_clinical_w240.write_csv(os.path.join(os.path.dirname(save_file_w240),
                                                  "vbm_w240_clinical_model_design_matrix.txt"),
                                     include_header=False, separator=" ")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
