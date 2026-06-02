import marimo

__generated_with = "0.23.1"
app = marimo.App()


@app.cell
def _():
    import os

    import polars as pl
    import numpy as np

    import scipy.stats as stats

    return np, os, pl, stats


@app.cell
def _(np, os, pl):
    bids_a_positive = [f.split("_")[0] for f in os.listdir("/run/media/teitxe/EOS_202503/A4study/vbm/normative_fMRI_deviation_clinical_pop/") if f.startswith("B")]

    a_neg_bids_list = np.loadtxt("/run/media/teitxe/EOS_202503/A4study/vbm/normative_model_w_scores/vbm_normative_model_merge_list.txt",dtype=str)
    bids_a_negative = [b.split(".")[0] for b in a_neg_bids_list]

    df_subjinfo = pl.read_csv("../data/document/SUBJINFO.csv", has_header=True, separator=",", infer_schema=False).filter(
        pl.col("BID").is_in(bids_a_positive + bids_a_negative)
    )
    assert len(df_subjinfo) == len(bids_a_positive) + len(bids_a_negative)
    return bids_a_negative, bids_a_positive, df_subjinfo


@app.cell
def _(bids_a_negative, bids_a_positive, df_subjinfo, pl):
    df_subjinfo_a_neg = df_subjinfo.filter(pl.col("BID").is_in(bids_a_negative))
    df_subjinfo_a_pos = df_subjinfo.filter(pl.col("BID").is_in(bids_a_positive))
    return df_subjinfo_a_neg, df_subjinfo_a_pos


@app.cell
def _(bids_a_negative, bids_a_positive, pl):
    # READ PACC INFO
    df_pacc = pl.read_csv("../data/document/PACC.csv", has_header=True, separator=",", infer_schema=False)
    df_pacc_a_neg = df_pacc.filter(pl.col("BID").is_in(bids_a_negative)).filter(pl.col("PACC.raw") != "NA")
    df_pacc_a_pos = df_pacc.filter(pl.col("BID").is_in(bids_a_positive)).filter(pl.col("PACC.raw") != "NA")
    return df_pacc_a_neg, df_pacc_a_pos


@app.cell
def _(np, pl):
    # Build contingency tables with aligned category columns across groups.
    def aligned_contingency_table(df_group_1: pl.DataFrame, df_group_2: pl.DataFrame, column: str):
        group_1 = df_group_1[column].drop_nulls().cast(pl.Utf8).to_numpy()
        group_2 = df_group_2[column].drop_nulls().cast(pl.Utf8).to_numpy()

        categories = sorted(set(group_1.tolist()) | set(group_2.tolist()))
        table = np.array(
            [
                [int((group_1 == category).sum()) for category in categories],
                [int((group_2 == category).sum()) for category in categories],
            ],
            dtype=int,
        )
        return table, categories


    def association_effect_size(chi2_statistic: float, table: np.ndarray):
        n = table.sum()
        rows, cols = table.shape

        if n == 0 or rows < 2 or cols < 2:
            return "undefined", np.nan

        if rows == 2 and cols == 2:
            return "Phi", np.sqrt(chi2_statistic / n)

        denom = n * min(rows - 1, cols - 1)
        return "Cramer's V", np.sqrt(chi2_statistic / denom)

    return aligned_contingency_table, association_effect_size


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Age
    """)
    return


@app.cell
def _(df_subjinfo_a_neg, df_subjinfo_a_pos, pl, stats):
    print(df_subjinfo_a_neg["AGEYR"].cast(pl.Float64).describe())
    print(df_subjinfo_a_pos["AGEYR"].cast(pl.Float64).describe())
    print(stats.mannwhitneyu(df_subjinfo_a_neg["AGEYR"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["AGEYR"].cast(pl.Float64).to_numpy()))
    # Effect size:
    u_statistic, _ = stats.mannwhitneyu(df_subjinfo_a_neg["AGEYR"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["AGEYR"].cast(pl.Float64).to_numpy())
    n1 = len(df_subjinfo_a_neg)
    n2 = len(df_subjinfo_a_pos)
    effect_size = 1 - ((2 * u_statistic) / (n1 * n2))
    print(f"Effect size 1 - ((2 * U) / (n1 * n2)): {effect_size}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### SEX
    """)
    return


@app.cell
def _(
    aligned_contingency_table,
    association_effect_size,
    df_subjinfo_a_neg,
    df_subjinfo_a_pos,
    stats,
):
    print(df_subjinfo_a_neg["SEX"].value_counts())
    print(df_subjinfo_a_pos["SEX"].value_counts())

    contingency_table_sex, sex_categories = aligned_contingency_table(
        df_subjinfo_a_neg, df_subjinfo_a_pos, "SEX"
     )
    print(f"SEX categories (columns): {sex_categories}")
    print(f"SEX contingency table (rows: A-, A+):\n{contingency_table_sex}")

    chi2_statistic_sex, p_value_sex, dof_sex, expected_sex = stats.chi2_contingency(
        contingency_table_sex, correction=False
     )
    print((chi2_statistic_sex, p_value_sex, dof_sex, expected_sex))

    effect_name_sex, effect_size_sex = association_effect_size(
        chi2_statistic_sex, contingency_table_sex
     )
    print(f"{effect_name_sex} effect size for SEX: {effect_size_sex}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### EDUCATION
    """)
    return


@app.cell
def _(df_subjinfo_a_neg, df_subjinfo_a_pos, pl, stats):
    print(df_subjinfo_a_neg["EDCCNTU"].cast(pl.Float64).describe())
    print(df_subjinfo_a_pos["EDCCNTU"].cast(pl.Float64).describe())
    print(stats.mannwhitneyu(df_subjinfo_a_neg["EDCCNTU"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["EDCCNTU"].cast(pl.Float64).to_numpy()))

    # Effect size:
    u_statistic_ed, _ = stats.mannwhitneyu(df_subjinfo_a_neg["EDCCNTU"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["EDCCNTU"].cast(pl.Float64).to_numpy())
    n1_ed = len(df_subjinfo_a_neg)
    n2_ed = len(df_subjinfo_a_pos)
    effect_size_ed = 1 - ((2 * u_statistic_ed) / (n1_ed * n2_ed))
    print(f"Effect size 1 - ((2 * U) / (n1_ed * n2_ed)): {effect_size_ed}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### APOE
    """)
    return


@app.cell
def _(
    aligned_contingency_table,
    association_effect_size,
    df_subjinfo_a_neg,
    df_subjinfo_a_pos,
    stats,
):
    print(df_subjinfo_a_neg["APOEGNPRSNFLG"].value_counts())
    print(df_subjinfo_a_pos["APOEGNPRSNFLG"].value_counts())

    contingency_table_apoe, apoe_categories = aligned_contingency_table(
        df_subjinfo_a_neg, df_subjinfo_a_pos, "APOEGNPRSNFLG"
     )
    print(f"APOE categories (columns): {apoe_categories}")
    print(f"APOE contingency table (rows: A-, A+):\n{contingency_table_apoe}")

    chi2_statistic_apoe, p_value_apoe, dof_apoe, expected_apoe = stats.chi2_contingency(
        contingency_table_apoe, correction=False
     )
    print((chi2_statistic_apoe, p_value_apoe, dof_apoe, expected_apoe))

    effect_name_apoe, effect_size_apoe = association_effect_size(
        chi2_statistic_apoe, contingency_table_apoe
     )
    print(f"{effect_name_apoe} effect size for APOE: {effect_size_apoe}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### MMSE
    """)
    return


@app.cell
def _(df_subjinfo_a_neg, df_subjinfo_a_pos, pl, stats):
    print(df_subjinfo_a_neg["MMSETSV1"].cast(pl.Float64).describe())
    print(df_subjinfo_a_pos["MMSETSV1"].cast(pl.Float64).describe())
    print(stats.mannwhitneyu(df_subjinfo_a_neg["MMSETSV1"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["MMSETSV1"].cast(pl.Float64).to_numpy()))
    # Effect size:
    u_statistic_mmse, _ = stats.mannwhitneyu(df_subjinfo_a_neg["MMSETSV1"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["MMSETSV1"].cast(pl.Float64).to_numpy())
    n1_mmse = len(df_subjinfo_a_neg)
    n2_mmse = len(df_subjinfo_a_pos)
    effect_size_mmse = 1 - ((2 * u_statistic_mmse) / (n1_mmse * n2_mmse))
    print(f"Effect size 1 - ((2 * U) / (n1_mmse * n2_mmse)): {effect_size_mmse}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### LMDR
    """)
    return


@app.cell
def _(df_subjinfo_a_neg, df_subjinfo_a_pos, pl, stats):
    print(df_subjinfo_a_neg["COGLMDRTSV1"].cast(pl.Float64).describe())
    print(df_subjinfo_a_pos["COGLMDRTSV1"].cast(pl.Float64).describe())
    print(stats.mannwhitneyu(df_subjinfo_a_neg["COGLMDRTSV1"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["COGLMDRTSV1"].cast(pl.Float64).to_numpy()))
    # Effect size:
    u_statistic_lmdr, _ = stats.mannwhitneyu(df_subjinfo_a_neg["COGLMDRTSV1"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["COGLMDRTSV1"].cast(pl.Float64).to_numpy())
    n1_lmdr = len(df_subjinfo_a_neg)
    n2_lmdr = len(df_subjinfo_a_pos)
    effect_size_lmdr = 1 - ((2 * u_statistic_lmdr) / (n1_lmdr * n2_lmdr))
    print(f"Effect size 1 - ((2 * U) / (n1_lmdr * n2_lmdr)): {effect_size_lmdr}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### DSST
    """)
    return


@app.cell
def _(df_subjinfo_a_neg, df_subjinfo_a_pos, pl, stats):
    print(df_subjinfo_a_neg["COGDSSTTSV1"].cast(pl.Float64).describe())
    print(df_subjinfo_a_pos["COGDSSTTSV1"].cast(pl.Float64).describe())
    print(stats.mannwhitneyu(df_subjinfo_a_neg["COGDSSTTSV1"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["COGDSSTTSV1"].cast(pl.Float64).to_numpy()))
    # Effect size:
    u_statistic_dsst, _ = stats.mannwhitneyu(df_subjinfo_a_neg["COGDSSTTSV1"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["COGDSSTTSV1"].cast(pl.Float64).to_numpy())
    n1_dsst = len(df_subjinfo_a_neg)
    n2_dsst = len(df_subjinfo_a_pos)
    effect_size_dsst = 1 - ((2 * u_statistic_dsst) / (n1_dsst * n2_dsst))
    print(f"Effect size 1 - ((2 * U) / (n1_dsst * n2_dsst)): {effect_size_dsst}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Total Recall
    """)
    return


@app.cell
def _(df_subjinfo_a_neg, df_subjinfo_a_pos, pl, stats):
    print(df_subjinfo_a_neg["COGTOTRECSV1"].cast(pl.Float64).describe())
    print(df_subjinfo_a_pos["COGTOTRECSV1"].cast(pl.Float64).describe())
    print(stats.mannwhitneyu(df_subjinfo_a_neg["COGTOTRECSV1"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["COGTOTRECSV1"].cast(pl.Float64).to_numpy()))
    # Effect size:
    u_statistic_recall, _ = stats.mannwhitneyu(df_subjinfo_a_neg["COGTOTRECSV1"].cast(pl.Float64).to_numpy(), df_subjinfo_a_pos["COGTOTRECSV1"].cast(pl.Float64).to_numpy())
    n1_recall = len(df_subjinfo_a_neg)
    n2_recall = len(df_subjinfo_a_pos)
    effect_size_recall = 1 - ((2 * u_statistic_recall) / (n1_recall * n2_recall))
    print(f"Effect size 1 - ((2 * U) / (n1_recall * n2_recall)): {effect_size_recall}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### PACC
    """)
    return


@app.cell
def _(df_pacc_a_neg, df_pacc_a_pos, pl, stats):
    pacc_a_neg_vis_init = df_pacc_a_neg.filter(pl.col("VISCODE") == "006")
    pacc_a_pos_vis_init = df_pacc_a_pos.filter(pl.col("VISCODE") == "006")

    print(pacc_a_neg_vis_init["PACC.raw"].cast(pl.Float64).describe())
    print(pacc_a_pos_vis_init["PACC.raw"].cast(pl.Float64).describe())
    print(stats.mannwhitneyu(pacc_a_neg_vis_init["PACC.raw"].cast(pl.Float64).to_numpy(), pacc_a_pos_vis_init["PACC.raw"].cast(pl.Float64).to_numpy()))
    # Effect size:
    u_statistic_pacc, _ = stats.mannwhitneyu(pacc_a_neg_vis_init["PACC.raw"].cast(pl.Float64).to_numpy(), pacc_a_pos_vis_init["PACC.raw"].cast(pl.Float64).to_numpy())
    n1_pacc = len(pacc_a_neg_vis_init)
    n2_pacc = len(pacc_a_pos_vis_init)
    effect_size_pacc = 1 - ((2 * u_statistic_pacc) / (n1_pacc * n2_pacc))
    print(f"Effect size 1 - ((2 * U) / (n1_pacc * n2_pacc)): {effect_size_pacc}")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
