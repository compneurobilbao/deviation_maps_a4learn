import marimo

__generated_with = "0.20.4"
app = marimo.App()


@app.cell
def _():
    import os
    import subprocess as sp

    import polars as pl
    import numpy as np
    import statsmodels.formula.api as smf

    from glob import glob
    from nilearn import image, maskers

    return glob, os, pl, smf, sp


@app.cell
def _(glob, os):
    base_path = "/media/teitxe/EOS_202503/A4study/vbm"
    if not os.path.exists(base_path):
        base_path = base_path.replace("/media", "/run/media")
        if not os.path.exists(base_path):
            exit("Data path not found! Connect the external drive.")


    # Images
    deviation_maps_dir = os.path.join(base_path,
                                      "normative_fMRI_deviation_clinical_pop")

    gm_mask_path = os.path.join(base_path, "fMRI/GM_mask_2mm.nii.gz")

    deviation_maps_paths = glob(os.path.join(deviation_maps_dir,
                                             "*/*deviation_map*.nii.gz"))
    bids_with_deviation_maps = [os.path.basename(p).split("_")[0] for p in deviation_maps_paths]

    # PACC
    pacc_path = os.path.join(os.path.dirname(base_path), "document/PACC.csv")

    # Subjinfo
    subjinfo_path = os.path.join(os.path.dirname(base_path), "document/SUBJINFO.csv")

    # pTau217
    ptau_path = os.path.join(os.path.dirname(base_path), "document/biomarker_pTau217.csv")
    if not os.path.exists(ptau_path):
        ptau_path = os.path.join(os.path.dirname(base_path), "vbm/fMRI/biomarker_pTau217.csv")
    return (
        base_path,
        bids_with_deviation_maps,
        gm_mask_path,
        pacc_path,
        ptau_path,
        subjinfo_path,
    )


@app.cell
def _(pacc_path, pl):
    df_pacc = pl.read_csv(pacc_path,
                          has_header=True,
                          infer_schema=False,
                          separator=","
                          ).select(
                            ["SUBSTUDY", "BID", "VISCODE", "PACC.raw",
                             "FCTOTAL96", "LDELTOTAL", "DIGITTOTAL", "MMSCORE"]
                          ).filter(
                            (pl.col("SUBSTUDY") == "A4") | (pl.col("SUBSTUDY") == "LEARN")
                          ).with_columns([
                            pl.col("PACC.raw").replace("NA", None),
                            pl.col("FCTOTAL96").replace("NA", None),
                            pl.col("LDELTOTAL").replace("NA", None),
                            pl.col("DIGITTOTAL").replace("NA", None),
                            pl.col("MMSCORE").replace("NA", None)
                          ]).with_columns([
                            pl.col("PACC.raw").cast(pl.Float32).alias("PACC_raw"),
                            pl.col("FCTOTAL96").cast(pl.Float32).alias("FCTOTAL96"),
                            pl.col("LDELTOTAL").cast(pl.Float32).alias("LDELTOTAL"),
                            pl.col("DIGITTOTAL").cast(pl.Float32).alias("DIGITTOTAL"),
                            pl.col("MMSCORE").cast(pl.Float32).alias("MMSCORE")
                          ]).with_columns([
                            pl.col("VISCODE").cast(pl.Int16)
                          ]).filter(
                            (pl.col("VISCODE") > 1) & (pl.col("VISCODE") <= 66)
                          )

    df_pacc.head(3)
    return (df_pacc,)


@app.cell
def _(pl, subjinfo_path):
    df_subjinfo = pl.read_csv(subjinfo_path,
                              has_header=True,
                              infer_schema=False,
                              separator=","
                              ).select(
                                ["SUBSTUDY", "BID", "AGEYR", "EDCCNTU", "SEX", "TX", "APOEGN", "AMYLCENT"]
                              ).filter(
                                (pl.col("SUBSTUDY") == "A4") | (pl.col("SUBSTUDY") == "LEARN")
                              ).drop(
                                "SUBSTUDY"
                              ).with_columns([
                                pl.col("AGEYR").cast(pl.Float32),
                                pl.col("EDCCNTU").cast(pl.Int16),
                                pl.col("SEX").cast(pl.Int8)
                              ]).with_columns(
                                pl.col("SEX").sub(1).alias("SEX")
                              ).with_columns(
                                pl.when((pl.col("TX") == "Placebo") | (pl.col("TX") == "NA")).then(0).otherwise(1).alias("TX")
                              ).with_columns(
                                # Map the APOEGN to number of E4 alleles
                                pl.when(pl.col("APOEGN") == "E3/E3").then(0).
                                when(pl.col("APOEGN") == "E3/E4").then(1).
                                when(pl.col("APOEGN") == "E4/E4").then(2).
                                when(pl.col("APOEGN") == "E2/E4").then(1).
                                otherwise(0).alias("APOE_E4_COUNT")
                              ).with_columns(
                                pl.col("AMYLCENT").cast(pl.Float32).alias("AMYLCENT")
                              )

    df_subjinfo.head(3)
    return (df_subjinfo,)


@app.cell
def _(pl, ptau_path):
    df_ptau = pl.read_csv(ptau_path,
                          has_header=True,
                          infer_schema=False).filter(
                            pl.col("ORRES") != ""
                          ).with_columns(
                            pl.when(
                                pl.col("ORRES") == "<LLOQ"
                            ).then(pl.lit("0.131"))
                            .otherwise(pl.col("ORRES")).alias("ORRES")
                          ).with_columns(
                            pl.when(
                                pl.col("ORRES") == ">ULOQ"
                            ).then(pl.lit("1.43"))
                            .otherwise(pl.col("ORRES")).alias("ORRES")
                          ).with_columns(
                            pl.col("ORRES").cast(pl.Float32).alias("ORRES")
                          )
    df_ptau
    return (df_ptau,)


@app.cell
def _(df_pacc, df_subjinfo):
    df_pacc_yrs = df_pacc.join(df_subjinfo, on="BID", how="inner")

    df_pacc_yrs.head(3)
    return (df_pacc_yrs,)


@app.cell
def _(df_ptau, df_subjinfo, pl):
    df_ptau_yrs = df_ptau.join(df_subjinfo, on="BID", how="inner").with_columns(
        pl.col("VISCODE").cast(pl.Int16)
        ).filter(
            (pl.col("VISCODE") > 1) & (pl.col("VISCODE") <= 66) & (pl.col("VISCODE") != 24)
        )

    df_ptau_yrs.head(3)
    return (df_ptau_yrs,)


@app.cell
def _(mo):
    mo.md(r"""
    ### For PACC
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Make design matrix
    """)
    return


@app.cell
def _(df_pacc_yrs):
    visitcodes = df_pacc_yrs["VISCODE"].unique().to_list()

    visit_to_weeks = {6:0, 9:12, 12:24, 15:36, 18:48, 21:60, 24:72, 27:84,
                      30:96, 33:108, 36:120, 39:132, 42:144, 45:156, 48:168,
                      51:180, 54:192, 57:204, 60:216, 63:228, 66:240}
    return visit_to_weeks, visitcodes


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_pacc_yrs,
    os,
    pl,
    smf,
    visit_to_weeks,
    visitcodes,
):
    design_matrices = []

    for VISIT_NUMBER in visitcodes:
        print(f"Processing VISCODE: {VISIT_NUMBER}")

        df_design_matrix = df_pacc_yrs.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("PACC_raw").is_not_null()
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER
            ).select(
            ["Intercept", "BID", "PACC_raw", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the PACC.
        # In case of non-significance (p>0.05), drop the covariate
        glm = smf.glm("PACC_raw ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT + AMYLCENT",
                      data=df_design_matrix.to_pandas()).fit()
        for var in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm.pvalues[var] > (0.05 / 6):
                # Drop the variable from the design matrix
                df_design_matrix = df_design_matrix.drop(var)
                print(f"Dropped covar {var} from VISCODE {VISIT_NUMBER}")

        print(df_design_matrix.drop("BID").head(3))
        print(df_design_matrix.shape)
        design_matrices.append(df_design_matrix)

        # Correct the age, add the weeks since baseline to the age column
        df_design_matrix = df_design_matrix.with_columns(
            (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER] / 52.143)).alias("AGEYR")
        )

        design_mat_save_path = os.path.join(base_path,
                                            "pacc_deviation_study/pacc_to_deviation_maps",
                                            f"viscode_{VISIT_NUMBER}/design_mat_viscode_{VISIT_NUMBER}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path), exist_ok=True)

        # Design matrix
        df_design_matrix.drop("BID").write_csv(design_mat_save_path, separator=" ", include_header=False)

    #     # Merge list
    #     # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix["BID"].to_list()]
    #     tmp = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
    #     merge_list = [os.path.join(tmp, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix["BID"].to_list()]
    #     with open(os.path.join(os.path.dirname(design_mat_save_path), f"merge_list_viscode_{VISIT_NUMBER}.txt"), "w") as ml:
    #         for p in merge_list:
    #             ml.write(f"{p}\n")

        contrast = ["0 1", "0 -1"]
        if df_design_matrix.shape[1] > 2:
            for _ in range(df_design_matrix.shape[1] - 3):
                contrast = [c + " 0" for c in contrast]
            print(contrast)
        with open(os.path.join(os.path.dirname(design_mat_save_path), f"contrast_viscode_{VISIT_NUMBER}.txt"), "w") as c_pacc:
            for con in contrast:
                c_pacc.write(f"{con}\n")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Now run the merges and the fit_glm calls
    """)
    return


@app.cell
def _():
    # # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # # Now run the merges and the fit_glm calls
    # for visit_number_glm in visitcodes[:1]:
    #     visit_save_path = os.path.join(base_path,
    #                                 "pacc_deviation_study/pacc_to_deviation_maps",
    #                                 f"viscode_{visit_number_glm}")
    #     merge_path = os.path.join(visit_save_path,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm}.nii.gz")
    #     merge_list_path = os.path.join(visit_save_path,
    #                                 f"merge_list_viscode_{visit_number_glm}.txt")
    #     design_mat_path = os.path.join(visit_save_path,
    #                                     f"design_mat_viscode_{visit_number_glm}.txt")
    #     contrast_mat_path = os.path.join(visit_save_path,
    #                                     f"contrast_viscode_{visit_number_glm}.txt")


    #     merge_cmd = (
    #         f"fslmerge -t {merge_path} $(cat {merge_list_path})"
    #     )
    #     sp.run(merge_cmd, shell=True)

    #     fit_glm_cmd = (
    #         f"{act_venv} && "
    #         f"fit_glm --input {merge_path} --design {design_mat_path} "
    #         f"--contrast {contrast_mat_path} --mask {gm_mask_path} "
    #         f"--output {visit_save_path}/glm"
    #     )
    #     sp.run(fit_glm_cmd, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Now for pTau-217
    """)
    return


@app.cell
def _(df_ptau_yrs):
    visit_codes_ptau = df_ptau_yrs["VISCODE"].unique().to_list()
    return (visit_codes_ptau,)


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_ptau_yrs,
    os,
    pl,
    smf,
    visit_codes_ptau,
    visit_to_weeks,
):
    for VISIT_NUMBER_TAU in visit_codes_ptau:
        print(f"Processing VISCODE: {VISIT_NUMBER_TAU}")

        df_design_matrix_ptau = df_ptau_yrs.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("ORRES").is_not_null()
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_TAU
            ).select(
            ["Intercept", "BID", "ORRES", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the PACC.
        # In case of non-significance (p>0.05), drop the covariate
        glm_tau = smf.glm("ORRES ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT + AMYLCENT",
                    data=df_design_matrix_ptau.to_pandas()).fit()
        for var_tau in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_tau.pvalues[var_tau] > (0.05 / 6):
                # Drop the variable from the design matrix
                df_design_matrix_ptau = df_design_matrix_ptau.drop(var_tau)
                print(f"Dropped covar {var_tau} from VISCODE {VISIT_NUMBER_TAU}")

        print(df_design_matrix_ptau.drop("BID").head(3))
        print(df_design_matrix_ptau.shape)

        # Correct the age, add the weeks since baseline to the age column
        if "AGEYR" in df_design_matrix_ptau.columns:
            df_design_matrix_ptau = df_design_matrix_ptau.with_columns(
                (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER_TAU] / 52.143)).alias("AGEYR")
            )

        design_mat_save_path_ptau = os.path.join(base_path,
                                            "tau_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_TAU}/design_mat_viscode_{VISIT_NUMBER_TAU}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_ptau), exist_ok=True)

        # Design matrix
        df_design_matrix_ptau.drop("BID").write_csv(design_mat_save_path_ptau, separator=" ", include_header=False)

    #     # Merge list
    #     # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_ptau["BID"].to_list()]
    #     tmp_ptau = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
    #     merge_list_ptau = [os.path.join(tmp_ptau, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_ptau["BID"].to_list()]
    #     with open(os.path.join(os.path.dirname(design_mat_save_path_ptau), f"merge_list_viscode_{VISIT_NUMBER_TAU}.txt"), "w") as ml:
    #         for p in merge_list_ptau:
    #             ml.write(f"{p}\n")

        contrast_tau = ["0 1", "0 -1"]
        if df_design_matrix_ptau.shape[1] > 2:
            for _ in range(df_design_matrix_ptau.shape[1] - 3):
                contrast_tau = [c + " 0" for c in contrast_tau]
            print(contrast_tau)
        with open(os.path.join(os.path.dirname(design_mat_save_path_ptau), f"contrast_viscode_{VISIT_NUMBER_TAU}.txt"), "w") as ct:
            for cont in contrast_tau:
                ct.write(f"{cont}\n")
    return


@app.cell
def _():
    # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv_ptau = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # Now run the merges and the fit_glm calls
    # for visit_number_glm_tau in visit_codes_ptau:
    #     visit_save_path_tau = os.path.join(base_path,
    #                                 "tau_deviation_study",
    #                                 f"viscode_{visit_number_glm_tau}")
    #     merge_path_ptau = os.path.join(visit_save_path_tau,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm_tau}.nii.gz")
    #     merge_list_path_ptau = os.path.join(visit_save_path_tau,
    #                                 f"merge_list_viscode_{visit_number_glm_tau}.txt")
    #     design_mat_path_ptau = os.path.join(visit_save_path_tau,
    #                                     f"design_mat_viscode_{visit_number_glm_tau}.txt")
    #     contrast_mat_path_ptau = os.path.join(visit_save_path_tau,
    #                                     f"contrast_viscode_{visit_number_glm_tau}.txt")


    #     merge_cmd_ptau = (
    #         f"fslmerge -t {merge_path_ptau} $(cat {merge_list_path_ptau})"
    #     )
    #     sp.run(merge_cmd_ptau, shell=True)

    #     fit_glm_cmd_ptau = (
    #         f"{act_venv_ptau} && "
    #         f"fit_glm --input {merge_path_ptau} --design {design_mat_path_ptau} "
    #         f"--contrast {contrast_mat_path_ptau} --mask {gm_mask_path} "
    #         f"--output {visit_save_path_tau}/glm"
    #     )
    #     sp.run(fit_glm_cmd_ptau, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### For Centiloids
    """)
    return


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_pacc_yrs,
    os,
    pl,
    smf,
    visitcodes,
):
    for VISIT_NUMBER_CENT in visitcodes[:1]:
        print(f"Processing VISCODE: {VISIT_NUMBER_CENT}")

        df_design_matrix_cent = df_pacc_yrs.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_CENT
            ).select(
            ["Intercept", "BID", "AMYLCENT", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the PACC.
        # In case of non-significance (p>0.05), drop the covariate
        glm_cent = smf.glm("AMYLCENT ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT",
                    data=df_design_matrix_cent.to_pandas()).fit()
        for var_cent in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_cent.pvalues[var_cent] > (0.05 / 5):
                # Drop the variable from the design matrix
                df_design_matrix_cent = df_design_matrix_cent.drop(var_cent)
                print(f"Dropped covar {var_cent} from VISCODE {VISIT_NUMBER_CENT}")

        print(df_design_matrix_cent.drop("BID").head(3))
        print(df_design_matrix_cent.shape)

        design_mat_save_path_cent = os.path.join(base_path,
                                            "cent_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_CENT}/design_mat_viscode_{VISIT_NUMBER_CENT}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_cent), exist_ok=True)

        # Design matrix
        df_design_matrix_cent.drop("BID").write_csv(design_mat_save_path_cent, separator=" ", include_header=False)

        # Merge list
        # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_cent["BID"].to_list()]
        tmp_cent = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
        merge_list_cent = [os.path.join(tmp_cent, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_cent["BID"].to_list()]
        with open(os.path.join(os.path.dirname(design_mat_save_path_cent), f"merge_list_viscode_{VISIT_NUMBER_CENT}.txt"), "w") as ml:
            for p in merge_list_cent:
                ml.write(f"{p}\n")

        contrast_cent = ["0 1", "0 -1"]
        if df_design_matrix_cent.shape[1] > 2:
            for _ in range(df_design_matrix_cent.shape[1] - 3):
                contrast_cent = [c + " 0" for c in contrast_cent]
            print(contrast_cent)
        with open(os.path.join(os.path.dirname(design_mat_save_path_cent), f"contrast_viscode_{VISIT_NUMBER_CENT}.txt"), "w") as c_cent:
            for con_cent in contrast_cent:
                c_cent.write(f"{con_cent}\n")
    return


@app.cell
def _():
    # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv_cent = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # Now run the merges and the fit_glm calls
    # for visit_number_glm_cent in visitcodes[:1]:
    #     visit_save_path_cent = os.path.join(base_path,
    #                                 "cent_deviation_study",
    #                                 f"viscode_{visit_number_glm_cent}")
    #     merge_path_cent = os.path.join(visit_save_path_cent,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm_cent}.nii.gz")
    #     merge_list_path_cent = os.path.join(visit_save_path_cent,
    #                                 f"merge_list_viscode_{visit_number_glm_cent}.txt")
    #     design_mat_path_cent = os.path.join(visit_save_path_cent,
    #                                     f"design_mat_viscode_{visit_number_glm_cent}.txt")
    #     contrast_mat_path_cent = os.path.join(visit_save_path_cent,
    #                                     f"contrast_viscode_{visit_number_glm_cent}.txt")


    #     merge_cmd_cent = (
    #         f"fslmerge -t {merge_path_cent} $(cat {merge_list_path_cent})"
    #     )
    #     sp.run(merge_cmd_cent, shell=True)

    #     fit_glm_cmd_cent = (
    #         f"{act_venv_cent} && "
    #         f"fit_glm --input {merge_path_cent} --design {design_mat_path_cent} "
    #         f"--contrast {contrast_mat_path_cent} --mask {gm_mask_path} "
    #         f"--output {visit_save_path_cent}/glm"
    #     )
    #     sp.run(fit_glm_cmd_cent, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### PACC subitems: FCTOTAL96, LDELTOTAL, DIGITTOTAL, MMSCORE
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### FCTOTAL96
    """)
    return


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_pacc_yrs,
    os,
    pl,
    smf,
    visit_to_weeks,
    visitcodes,
):
    for VISIT_NUMBER_FCTOTAL in visitcodes:
        print(f"Processing VISCODE: {VISIT_NUMBER_FCTOTAL}")

        df_design_matrix_fctotal = df_pacc_yrs.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("FCTOTAL96").is_not_null()
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_FCTOTAL
            ).select(
            ["Intercept", "BID", "FCTOTAL96", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the FCTOTAL96.
        # In case of non-significance (p>0.05), drop the covariate
        glm_fctotal = smf.glm("FCTOTAL96 ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT + AMYLCENT",
                      data=df_design_matrix_fctotal.to_pandas()).fit()
        for var_fctotal in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_fctotal.pvalues[var_fctotal] > (0.05 / 6):
                # Drop the variable from the design matrix
                df_design_matrix_fctotal = df_design_matrix_fctotal.drop(var_fctotal)
                print(f"Dropped covar {var_fctotal} from VISCODE {VISIT_NUMBER_FCTOTAL}")

        # Correct the age, add the weeks since baseline to the age column
        df_design_matrix_fctotal = df_design_matrix_fctotal.with_columns(
            (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER_FCTOTAL] / 52.143)).alias("AGEYR")
        )

        print(df_design_matrix_fctotal.drop("BID").head(3))
        print(df_design_matrix_fctotal.shape)

        design_mat_save_path_fctotal = os.path.join(base_path,
                                            "fctotal_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_FCTOTAL}/design_mat_viscode_{VISIT_NUMBER_FCTOTAL}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_fctotal), exist_ok=True)

        # Design matrix
        df_design_matrix_fctotal.drop("BID").write_csv(design_mat_save_path_fctotal, separator=" ", include_header=False)

        # Merge list
        # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_fctotal["BID"].to_list()]
        tmp_fctotal = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
        merge_list_fctotal = [os.path.join(tmp_fctotal, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_fctotal["BID"].to_list()]
        with open(os.path.join(os.path.dirname(design_mat_save_path_fctotal), f"merge_list_viscode_{VISIT_NUMBER_FCTOTAL}.txt"), "w") as ml_fctotal:
            for p_fctotal in merge_list_fctotal:
                ml_fctotal.write(f"{p_fctotal}\n")

        contrast_fctotal = ["0 1", "0 -1"]
        if df_design_matrix_fctotal.shape[1] > 2:
            for _ in range(df_design_matrix_fctotal.shape[1] - 3):
                contrast_fctotal = [c + " 0" for c in contrast_fctotal]
            print(contrast_fctotal)
        with open(os.path.join(os.path.dirname(design_mat_save_path_fctotal), f"contrast_viscode_{VISIT_NUMBER_FCTOTAL}.txt"), "w") as c_fctotal:
            for con_fctotal in contrast_fctotal:
                c_fctotal.write(f"{con_fctotal}\n")
    return


@app.cell
def _():
    # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv_fctotal = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # Now run the merges and the fit_glm calls
    # for visit_number_glm_fctotal in visitcodes:
    #     visit_save_path_fctotal = os.path.join(base_path,
    #                                 "fctotal_deviation_study",
    #                                 f"viscode_{visit_number_glm_fctotal}")
    #     merge_path_fctotal = os.path.join(visit_save_path_fctotal,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm_fctotal}.nii.gz")
    #     merge_list_path_fctotal = os.path.join(visit_save_path_fctotal,
    #                                 f"merge_list_viscode_{visit_number_glm_fctotal}.txt")
    #     design_mat_path_fctotal = os.path.join(visit_save_path_fctotal,
    #                                     f"design_mat_viscode_{visit_number_glm_fctotal}.txt")
    #     contrast_mat_path_fctotal = os.path.join(visit_save_path_fctotal,
    #                                     f"contrast_viscode_{visit_number_glm_fctotal}.txt")


    #     merge_cmd_fctotal = (
    #         f"fslmerge -t {merge_path_fctotal} $(cat {merge_list_path_fctotal})"
    #     )
    #     sp.run(merge_cmd_fctotal, shell=True)

    #     fit_glm_cmd_fctotal = (
    #         f"{act_venv_fctotal} && "
    #         f"fit_glm --input {merge_path_fctotal} --design {design_mat_path_fctotal} "
    #         f"--contrast {contrast_mat_path_fctotal} --mask {gm_mask_path} "
    #         f"--output {visit_save_path_fctotal}/glm"
    #     )
    #     sp.run(fit_glm_cmd_fctotal, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### LDELTOTAL
    """)
    return


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_pacc_yrs,
    os,
    pl,
    smf,
    visit_to_weeks,
    visitcodes,
):
    for VISIT_NUMBER_ldeltotal in visitcodes:
        print(f"Processing VISCODE: {VISIT_NUMBER_ldeltotal}")

        df_design_matrix_ldeltotal = df_pacc_yrs.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("LDELTOTAL").is_not_null()
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_ldeltotal
            ).select(
            ["Intercept", "BID", "LDELTOTAL", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the LDELTOTAL.
        # In case of non-significance (p>0.05), drop the covariate
        glm_ldeltotal = smf.glm("LDELTOTAL ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT + AMYLCENT",
                      data=df_design_matrix_ldeltotal.to_pandas()).fit()
        for var_ldeltotal in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_ldeltotal.pvalues[var_ldeltotal] > (0.05 / 6):
                # Drop the variable from the design matrix
                df_design_matrix_ldeltotal = df_design_matrix_ldeltotal.drop(var_ldeltotal)
                print(f"Dropped covar {var_ldeltotal} from VISCODE {VISIT_NUMBER_ldeltotal}")

        # Correct the age, add the weeks since baseline to the age column
        df_design_matrix_ldeltotal = df_design_matrix_ldeltotal.with_columns(
            (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER_ldeltotal] / 52.143)).alias("AGEYR")
        )

        print(df_design_matrix_ldeltotal.drop("BID").head(3))
        print(df_design_matrix_ldeltotal.shape)

        design_mat_save_path_ldeltotal = os.path.join(base_path,
                                            "ldeltotal_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_ldeltotal}/design_mat_viscode_{VISIT_NUMBER_ldeltotal}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_ldeltotal), exist_ok=True)

        # Design matrix
        df_design_matrix_ldeltotal.drop("BID").write_csv(design_mat_save_path_ldeltotal, separator=" ", include_header=False)

        # Merge list
        # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_ldeltotal["BID"].to_list()]
        tmp_ldeltotal = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
        merge_list_ldeltotal = [os.path.join(tmp_ldeltotal, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_ldeltotal["BID"].to_list()]
        with open(os.path.join(os.path.dirname(design_mat_save_path_ldeltotal), f"merge_list_viscode_{VISIT_NUMBER_ldeltotal}.txt"), "w") as ml_ldeltotal:
            for p_ldeltotal in merge_list_ldeltotal:
                ml_ldeltotal.write(f"{p_ldeltotal}\n")

        contrast_ldeltotal = ["0 1", "0 -1"]
        if df_design_matrix_ldeltotal.shape[1] > 2:
            for _ in range(df_design_matrix_ldeltotal.shape[1] - 3):
                contrast_ldeltotal = [c + " 0" for c in contrast_ldeltotal]
            print(contrast_ldeltotal)
        with open(os.path.join(os.path.dirname(design_mat_save_path_ldeltotal), f"contrast_viscode_{VISIT_NUMBER_ldeltotal}.txt"), "w") as c_ldel:
            for con_ldeltotal in contrast_ldeltotal:
                c_ldel.write(f"{con_ldeltotal}\n")
    return


@app.cell
def _():
    # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv_ldetotal = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # Now run the merges and the fit_glm calls
    # for visit_number_glm_ldetotal in visitcodes:
    #     visit_save_path_ldetotal = os.path.join(base_path,
    #                                 "ldeltotal_deviation_study",
    #                                 f"viscode_{visit_number_glm_ldetotal}")
    #     merge_path_ldetotal = os.path.join(visit_save_path_ldetotal,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm_ldetotal}.nii.gz")
    #     merge_list_path_ldetotal = os.path.join(visit_save_path_ldetotal,
    #                                 f"merge_list_viscode_{visit_number_glm_ldetotal}.txt")
    #     design_mat_path_ldetotal = os.path.join(visit_save_path_ldetotal,
    #                                     f"design_mat_viscode_{visit_number_glm_ldetotal}.txt")
    #     contrast_mat_path_ldetotal = os.path.join(visit_save_path_ldetotal,
    #                                     f"contrast_viscode_{visit_number_glm_ldetotal}.txt")


    #     merge_cmd_ldetotal = (
    #         f"fslmerge -t {merge_path_ldetotal} $(cat {merge_list_path_ldetotal})"
    #     )
    #     sp.run(merge_cmd_ldetotal, shell=True)

    #     fit_glm_cmd_ldetotal = (
    #         f"{act_venv_ldetotal} && "
    #         f"fit_glm --input {merge_path_ldetotal} --design {design_mat_path_ldetotal} "
    #         f"--contrast {contrast_mat_path_ldetotal} --mask {gm_mask_path} "
    #         f"--output {visit_save_path_ldetotal}/glm"
    #     )
    #     sp.run(fit_glm_cmd_ldetotal, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### DigitTotal
    """)
    return


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_pacc_yrs,
    os,
    pl,
    smf,
    visit_to_weeks,
    visitcodes,
):
    for VISIT_NUMBER_digittotal in visitcodes:
        print(f"Processing VISCODE: {VISIT_NUMBER_digittotal}")

        df_design_matrix_digittotal = df_pacc_yrs.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("DIGITTOTAL").is_not_null()
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_digittotal
            ).select(
            ["Intercept", "BID", "DIGITTOTAL", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the DIGITTOTAL.
        # In case of non-significance (p>0.05), drop the covariate
        glm_digittotal = smf.glm("DIGITTOTAL ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT + AMYLCENT",
                      data=df_design_matrix_digittotal.to_pandas()).fit()
        for var_digittotal in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_digittotal.pvalues[var_digittotal] > (0.05 / 6):
                # Drop the variable from the design matrix
                df_design_matrix_digittotal = df_design_matrix_digittotal.drop(var_digittotal)
                print(f"Dropped covar {var_digittotal} from VISCODE {VISIT_NUMBER_digittotal}")

        # Correct the age, add the weeks since baseline to the age column
        df_design_matrix_digittotal = df_design_matrix_digittotal.with_columns(
            (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER_digittotal] / 52.143)).alias("AGEYR")
        )

        print(df_design_matrix_digittotal.drop("BID").head(3))
        print(df_design_matrix_digittotal.shape)

        design_mat_save_path_digittotal = os.path.join(base_path,
                                            "digittotal_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_digittotal}/design_mat_viscode_{VISIT_NUMBER_digittotal}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_digittotal), exist_ok=True)

        # Design matrix
        df_design_matrix_digittotal.drop("BID").write_csv(design_mat_save_path_digittotal, separator=" ", include_header=False)

        # Merge list
        # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_digittotal["BID"].to_list()]
        tmp_digittotal = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
        merge_list_digittotal = [os.path.join(tmp_digittotal, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_digittotal["BID"].to_list()]
        with open(os.path.join(os.path.dirname(design_mat_save_path_digittotal), f"merge_list_viscode_{VISIT_NUMBER_digittotal}.txt"), "w") as ml_digittotal:
            for p_digittotal in merge_list_digittotal:
                ml_digittotal.write(f"{p_digittotal}\n")
        contrast_digittotal = ["0 1", "0 -1"]
        if df_design_matrix_digittotal.shape[1] > 2:
            for _ in range(df_design_matrix_digittotal.shape[1] - 3):
                contrast_digittotal = [c + " 0" for c in contrast_digittotal]
            print(contrast_digittotal)
        with open(os.path.join(os.path.dirname(design_mat_save_path_digittotal), f"contrast_viscode_{VISIT_NUMBER_digittotal}.txt"), "w") as c_digit:
            for con_digittotal in contrast_digittotal:
                c_digit.write(f"{con_digittotal}\n")
    return


@app.cell
def _():
    # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv_digittotal = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # Now run the merges and the fit_glm calls
    # for visit_number_glm_digittotal in visitcodes:
    #     visit_save_path_digittotal = os.path.join(base_path,
    #                                 "digittotal_deviation_study",
    #                                 f"viscode_{visit_number_glm_digittotal}")
    #     merge_path_digittotal = os.path.join(visit_save_path_digittotal,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm_digittotal}.nii.gz")
    #     merge_list_path_digittotal = os.path.join(visit_save_path_digittotal,
    #                                 f"merge_list_viscode_{visit_number_glm_digittotal}.txt")
    #     design_mat_path_digittotal = os.path.join(visit_save_path_digittotal,
    #                                     f"design_mat_viscode_{visit_number_glm_digittotal}.txt")
    #     contrast_mat_path_digittotal = os.path.join(visit_save_path_digittotal,
    #                                     f"contrast_viscode_{visit_number_glm_digittotal}.txt")


    #     merge_cmd_digittotal = (
    #         f"fslmerge -t {merge_path_digittotal} $(cat {merge_list_path_digittotal})"
    #     )
    #     sp.run(merge_cmd_digittotal, shell=True)

    #     fit_glm_cmd_digittotal = (
    #         f"{act_venv_digittotal} && "
    #         f"fit_glm --input {merge_path_digittotal} --design {design_mat_path_digittotal} "
    #         f"--contrast {contrast_mat_path_digittotal} --mask {gm_mask_path} "
    #         f"--output {visit_save_path_digittotal}/glm"
    #     )
    #     sp.run(fit_glm_cmd_digittotal, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### MMSCORE
    """)
    return


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_pacc_yrs,
    os,
    pl,
    smf,
    visit_to_weeks,
    visitcodes,
):
    for VISIT_NUMBER_mmscore in visitcodes:
        print(f"Processing VISCODE: {VISIT_NUMBER_mmscore}")

        df_design_matrix_mmscore = df_pacc_yrs.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("MMSCORE").is_not_null()
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_mmscore
            ).select(
            ["Intercept", "BID", "MMSCORE", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the MMSCORE.
        # In case of non-significance (p>0.05), drop the covariate
        glm_mmscore = smf.glm("MMSCORE ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT + AMYLCENT",
                      data=df_design_matrix_mmscore.to_pandas()).fit()
        for var_mmscore in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_mmscore.pvalues[var_mmscore] > (0.05 / 6):
                # Drop the variable from the design matrix
                df_design_matrix_mmscore = df_design_matrix_mmscore.drop(var_mmscore)
                print(f"Dropped covar {var_mmscore} from VISCODE {VISIT_NUMBER_mmscore}")

        # Correct the age, add the weeks since baseline to the age column
        df_design_matrix_mmscore = df_design_matrix_mmscore.with_columns(
            (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER_mmscore] / 52.143)).alias("AGEYR")
        )

        print(df_design_matrix_mmscore.drop("BID").head(3))
        print(df_design_matrix_mmscore.shape)

        design_mat_save_path_mmscore = os.path.join(base_path,
                                            "mmscore_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_mmscore}/design_mat_viscode_{VISIT_NUMBER_mmscore}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_mmscore), exist_ok=True)

        # Design matrix
        df_design_matrix_mmscore.drop("BID").write_csv(design_mat_save_path_mmscore, separator=" ", include_header=False)

        # Merge list
        # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_mmscore["BID"].to_list()]
        tmp_mmscore = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
        merge_list_mmscore = [os.path.join(tmp_mmscore, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_mmscore["BID"].to_list()]
        with open(os.path.join(os.path.dirname(design_mat_save_path_mmscore), f"merge_list_viscode_{VISIT_NUMBER_mmscore}.txt"), "w") as ml_mmscore:
            for p_mmscore in merge_list_mmscore:
                ml_mmscore.write(f"{p_mmscore}\n")

        contrast_mmscore = ["0 1", "0 -1"]
        if df_design_matrix_mmscore.shape[1] > 2:
            for _ in range(df_design_matrix_mmscore.shape[1] - 3):
                contrast_mmscore = [c + " 0" for c in contrast_mmscore]
            print(contrast_mmscore)
        with open(os.path.join(os.path.dirname(design_mat_save_path_mmscore), f"contrast_viscode_{VISIT_NUMBER_mmscore}.txt"), "w") as c_mmscore:
            for con_mmscore in contrast_mmscore:
                c_mmscore.write(f"{con_mmscore}\n")
    return


@app.cell
def _():
    # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv_mmscore = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # Now run the merges and the fit_glm calls
    # for visit_number_glm_mmscore in visitcodes:
    #     visit_save_path_mmscore = os.path.join(base_path,
    #                                 "mmscore_deviation_study",
    #                                 f"viscode_{visit_number_glm_mmscore}")
    #     merge_path_mmscore = os.path.join(visit_save_path_mmscore,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm_mmscore}.nii.gz")
    #     merge_list_path_mmscore = os.path.join(visit_save_path_mmscore,
    #                                 f"merge_list_viscode_{visit_number_glm_mmscore}.txt")
    #     design_mat_path_mmscore = os.path.join(visit_save_path_mmscore,
    #                                     f"design_mat_viscode_{visit_number_glm_mmscore}.txt")
    #     contrast_mat_path_mmscore = os.path.join(visit_save_path_mmscore,
    #                                     f"contrast_viscode_{visit_number_glm_mmscore}.txt")


    #     merge_cmd_mmscore = (
    #         f"fslmerge -t {merge_path_mmscore} $(cat {merge_list_path_mmscore})"
    #     )
    #     sp.run(merge_cmd_mmscore, shell=True)

    #     fit_glm_cmd_mmscore = (
    #         f"{act_venv_mmscore} && "
    #         f"fit_glm --input {merge_path_mmscore} --design {design_mat_path_mmscore} "
    #         f"--contrast {contrast_mat_path_mmscore} --mask {gm_mask_path} "
    #         f"--output {visit_save_path_mmscore}/glm"
    #     )
    #     sp.run(fit_glm_cmd_mmscore, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Association between PACC slope and deviation maps
    """)
    return


@app.cell
def _(df_pacc_yrs, pl, visit_to_weeks):
    df_pacc_yrs_weeks = df_pacc_yrs.with_columns(
        pl.col("VISCODE").replace(visit_to_weeks).alias("VISCODE_WEEKS")
    )

    # Compute the pacc slope
    pacc_slope = df_pacc_yrs_weeks.sort(
                "BID", "VISCODE_WEEKS"
            ).group_by("BID"
            ).agg(
                ((pl.col("PACC_raw").last() - pl.col("PACC_raw").first()) / (pl.col("VISCODE_WEEKS").last() - pl.col("VISCODE_WEEKS").first())).alias("PACC_slope"),
                ((pl.col("VISCODE_WEEKS").last() - pl.col("VISCODE_WEEKS").first())).alias("VISCODE_WEEKS_DIFF")
            )

    # Merge the slope back to the main dataframe
    df_pacc_yrs_slope = df_pacc_yrs_weeks.join(pacc_slope, on="BID", how="left")
    df_pacc_yrs_slope
    return (df_pacc_yrs_slope,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Design matrix
    """)
    return


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_pacc_yrs_slope,
    os,
    pl,
    smf,
    visitcodes,
):
    for VISIT_NUMBER_paccslope in visitcodes[:1]:
        print(f"Processing VISCODE: {VISIT_NUMBER_paccslope}")

        df_design_matrix_paccslope = df_pacc_yrs_slope.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                (pl.col("PACC_slope").is_not_null()) & (pl.col("VISCODE_WEEKS_DIFF") >= 52)
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_paccslope
            ).select(
            ["Intercept", "BID", "PACC_slope", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the paccslope.
        # In case of non-significance (p>0.05), drop the covariate
        glm_paccslope = smf.glm("PACC_slope ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT + AMYLCENT",
                      data=df_design_matrix_paccslope.to_pandas()).fit()
        for var_paccslope in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT", "AMYLCENT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_paccslope.pvalues[var_paccslope] > (0.05 / 6):
                # Drop the variable from the design matrix
                df_design_matrix_paccslope = df_design_matrix_paccslope.drop(var_paccslope)
                print(f"Dropped covar {var_paccslope} from VISCODE {VISIT_NUMBER_paccslope}")

        # # Correct the age, add the weeks since baseline to the age column
        # df_design_matrix_paccslope = df_design_matrix_paccslope.with_columns(
        #     (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER_paccslope] / 52.143)).alias("AGEYR")
        # )

        print(df_design_matrix_paccslope.drop("BID").head(3))
        print(df_design_matrix_paccslope.shape)

        design_mat_save_path_paccslope = os.path.join(base_path,
                                            "paccslope_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_paccslope}/design_mat_viscode_{VISIT_NUMBER_paccslope}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_paccslope), exist_ok=True)

        # Design matrix
        df_design_matrix_paccslope.drop("BID").write_csv(design_mat_save_path_paccslope, separator=" ", include_header=False)

        # Merge list
        # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_paccslope["BID"].to_list()]
        tmp_paccslope = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
        merge_list_paccslope = [os.path.join(tmp_paccslope, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_paccslope["BID"].to_list()]
        with open(os.path.join(os.path.dirname(design_mat_save_path_paccslope), f"merge_list_viscode_{VISIT_NUMBER_paccslope}.txt"), "w") as ml_paccslope:
            for p_paccslope in merge_list_paccslope:
                ml_paccslope.write(f"{p_paccslope}\n")

        contrast_paccslope = ["0 1", "0 -1"]
        if df_design_matrix_paccslope.shape[1] > 2:
            for _ in range(df_design_matrix_paccslope.shape[1] - 3):
                contrast_paccslope = [c + " 0" for c in contrast_paccslope]
            print(contrast_paccslope)
        with open(os.path.join(os.path.dirname(design_mat_save_path_paccslope), f"contrast_viscode_{VISIT_NUMBER_paccslope}.txt"), "w") as c_paccslope:
            for con_paccslope in contrast_paccslope:
                c_paccslope.write(f"{con_paccslope}\n")
    return


@app.cell
def _():
    # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv_paccslope = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # Now run the merges and the fit_glm calls
    # for visit_number_glm_paccslope in visitcodes[:1]:
    #     visit_save_path_paccslope = os.path.join(base_path,
    #                                 "paccslope_deviation_study",
    #                                 f"viscode_{visit_number_glm_paccslope}")
    #     merge_path_paccslope = os.path.join(visit_save_path_paccslope,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm_paccslope}.nii.gz")
    #     merge_list_path_paccslope = os.path.join(visit_save_path_paccslope,
    #                                 f"merge_list_viscode_{visit_number_glm_paccslope}.txt")
    #     design_mat_path_paccslope = os.path.join(visit_save_path_paccslope,
    #                                     f"design_mat_viscode_{visit_number_glm_paccslope}.txt")
    #     contrast_mat_path_paccslope = os.path.join(visit_save_path_paccslope,
    #                                     f"contrast_viscode_{visit_number_glm_paccslope}.txt")


    #     merge_cmd_paccslope = (
    #         f"fslmerge -t {merge_path_paccslope} $(cat {merge_list_path_paccslope})"
    #     )
    #     sp.run(merge_cmd_paccslope, shell=True)

    #     fit_glm_cmd_paccslope = (
    #         f"{act_venv_paccslope} && "
    #         f"fit_glm --input {merge_path_paccslope} --design {design_mat_path_paccslope} "
    #         f"--contrast {contrast_mat_path_paccslope} --mask {gm_mask_path} "
    #         f"--output {visit_save_path_paccslope}/glm"
    #     )
    #     sp.run(fit_glm_cmd_paccslope, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Interaction term between PACC and Centiloids
    """)
    return


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_pacc_yrs_slope,
    os,
    pl,
    smf,
    visit_to_weeks,
    visitcodes,
):
    for VISIT_NUMBER_pacc_cent in visitcodes:
        print(f"Processing VISCODE: {VISIT_NUMBER_pacc_cent}")

        df_design_matrix_pacc_cent = df_pacc_yrs_slope.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("PACC_raw").is_not_null()
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_pacc_cent
            # Demean the PACC_raw and the centilloids
            ).with_columns(
                (pl.col("PACC_raw") - pl.col("PACC_raw").mean()).alias("PACC_raw_demeaned"),
                (pl.col("AMYLCENT") - pl.col("AMYLCENT").mean()).alias("AMYLCENT_demeaned"),
            # Multiply PACC_raw_demeaned and AMYLCENT_demeaned to get the interaction term
            ).with_columns(
                (pl.col("PACC_raw_demeaned") * (pl.col("AMYLCENT_demeaned"))).alias("PACC_AMYLCENT_interaction")
            ).select(
            ["Intercept", "BID", "PACC_AMYLCENT_interaction", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the pacc_cent.
        # In case of non-significance (p>0.05), drop the covariate
        glm_pacc_cent = smf.glm("PACC_AMYLCENT_interaction ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT",
                      data=df_design_matrix_pacc_cent.to_pandas()).fit()
        for var_pacc_cent in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_pacc_cent.pvalues[var_pacc_cent] > (0.05 / 5):
                # Drop the variable from the design matrix
                df_design_matrix_pacc_cent = df_design_matrix_pacc_cent.drop(var_pacc_cent)
                print(f"Dropped covar {var_pacc_cent} from VISCODE {VISIT_NUMBER_pacc_cent}")

        # Correct the age, add the weeks since baseline to the age column
        df_design_matrix_pacc_cent = df_design_matrix_pacc_cent.with_columns(
            (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER_pacc_cent] / 52.143)).alias("AGEYR")
        )

        print(df_design_matrix_pacc_cent.drop("BID").head(3))
        print(df_design_matrix_pacc_cent.shape)

        design_mat_save_path_pacc_cent = os.path.join(base_path,
                                            "pacc_cent_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_pacc_cent}/design_mat_viscode_{VISIT_NUMBER_pacc_cent}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_pacc_cent), exist_ok=True)

        # Design matrix
        df_design_matrix_pacc_cent.drop("BID").write_csv(design_mat_save_path_pacc_cent, separator=" ", include_header=False)

        # Merge list
        # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_pacc_cent["BID"].to_list()]
        tmp_pacc_cent = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
        merge_list_pacc_cent = [os.path.join(tmp_pacc_cent, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_pacc_cent["BID"].to_list()]
        with open(os.path.join(os.path.dirname(design_mat_save_path_pacc_cent), f"merge_list_viscode_{VISIT_NUMBER_pacc_cent}.txt"), "w") as ml_pacc_cent:
            for p_pacc_cent in merge_list_pacc_cent:
                ml_pacc_cent.write(f"{p_pacc_cent}\n")

        contrast_pacc_cent = ["0 1", "0 -1"]
        if df_design_matrix_pacc_cent.shape[1] > 2:
            for _ in range(df_design_matrix_pacc_cent.shape[1] - 3):
                contrast_pacc_cent = [c + " 0" for c in contrast_pacc_cent]
            print(contrast_pacc_cent)
        with open(os.path.join(os.path.dirname(design_mat_save_path_pacc_cent), f"contrast_viscode_{VISIT_NUMBER_pacc_cent}.txt"), "w") as c_pacc_cent:
            for con_pacc_cent in contrast_pacc_cent:
                c_pacc_cent.write(f"{con_pacc_cent}\n")
    return


@app.cell
def _():
    # # To activate the neurovenv virtual environment, which has compneuro-tools installed
    # act_venv_pacc_cent = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # # Now run the merges and the fit_glm calls
    # for visit_number_glm_pacc_cent in visitcodes:
    #     visit_save_path_pacc_cent = os.path.join(base_path,
    #                                 "pacc_cent_deviation_study",
    #                                 f"viscode_{visit_number_glm_pacc_cent}")
    #     merge_path_pacc_cent = os.path.join(visit_save_path_pacc_cent,
    #                             f"deviation_maps_merged_viscode_{visit_number_glm_pacc_cent}.nii.gz")
    #     merge_list_path_pacc_cent = os.path.join(visit_save_path_pacc_cent,
    #                                 f"merge_list_viscode_{visit_number_glm_pacc_cent}.txt")
    #     design_mat_path_pacc_cent = os.path.join(visit_save_path_pacc_cent,
    #                                     f"design_mat_viscode_{visit_number_glm_pacc_cent}.txt")
    #     contrast_mat_path_pacc_cent = os.path.join(visit_save_path_pacc_cent,
    #                                     f"contrast_viscode_{visit_number_glm_pacc_cent}.txt")


    #     merge_cmd_pacc_cent = (
    #         f"fslmerge -t {merge_path_pacc_cent} $(cat {merge_list_path_pacc_cent})"
    #     )
    #     sp.run(merge_cmd_pacc_cent, shell=True)

    #     fit_glm_cmd_pacc_cent = (
    #         f"{act_venv_pacc_cent} && "
    #         f"fit_glm --input {merge_path_pacc_cent} --design {design_mat_path_pacc_cent} "
    #         f"--contrast {contrast_mat_path_pacc_cent} --mask {gm_mask_path} "
    #         f"--output {visit_save_path_pacc_cent}/glm"
    #     )
    #     sp.run(fit_glm_cmd_pacc_cent, shell=True)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Interaction term between tau217 and amyloid
    """)
    return


@app.cell
def _(
    base_path,
    bids_with_deviation_maps,
    df_ptau_yrs,
    os,
    pl,
    smf,
    visit_to_weeks,
    visitcodes,
):
    for VISIT_NUMBER_tau_cent in visitcodes:
        print(f"Processing VISCODE: {VISIT_NUMBER_tau_cent}")

        df_design_matrix_tau_cent = df_ptau_yrs.with_columns(
            pl.lit(1).alias("Intercept")
        ).filter(
                pl.col("ORRES").is_not_null()
            ).filter(
                pl.col("VISCODE") == VISIT_NUMBER_tau_cent
            # Demean the PACC_raw and the pTAU217
            ).with_columns(
                (pl.col("AMYLCENT") - pl.col("AMYLCENT").mean()).alias("AMYLCENT_demeaned"),
                (pl.col("ORRES") - pl.col("ORRES").mean()).alias("pTAU217_demeaned"),
            # Multiply PACC_raw_demeaned and pTAU217_demeaned to get the interaction term
            ).with_columns(
                (pl.col("AMYLCENT_demeaned") * (pl.col("pTAU217_demeaned"))).alias("AMYLCENT_pTAU217_interaction")
            ).select(
            ["Intercept", "BID", "AMYLCENT_pTAU217_interaction", "AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT"]
            ).filter(
                pl.col("BID").is_in(bids_with_deviation_maps)
            )
        # Check for the covariate associations with the tau_cent.
        # In case of non-significance (p>0.05), drop the covariate
        glm_tau_cent = smf.glm("AMYLCENT_pTAU217_interaction ~ SEX + AGEYR + EDCCNTU + TX + APOE_E4_COUNT",
                      data=df_design_matrix_tau_cent.to_pandas()).fit()
        for var_tau_cent in ["AGEYR", "EDCCNTU", "SEX", "TX", "APOE_E4_COUNT"]:
            # Divide by number of covariates to control for multiple comparisons
            if glm_tau_cent.pvalues[var_tau_cent] > (0.05 / 5):
                # Drop the variable from the design matrix
                df_design_matrix_tau_cent = df_design_matrix_tau_cent.drop(var_tau_cent)
                print(f"Dropped covar {var_tau_cent} from VISCODE {VISIT_NUMBER_tau_cent}")

        # Correct the age, add the weeks since baseline to the age column
        if "AGEYR" in df_design_matrix_tau_cent.columns:
            df_design_matrix_tau_cent = df_design_matrix_tau_cent.with_columns(
                (pl.col("AGEYR") + (visit_to_weeks[VISIT_NUMBER_tau_cent] / 52.143)).alias("AGEYR")
            )

        print(df_design_matrix_tau_cent.drop("BID").head(3))
        print(df_design_matrix_tau_cent.shape)

        design_mat_save_path_tau_cent = os.path.join(base_path,
                                            "tau_cent_deviation_study/",
                                            f"viscode_{VISIT_NUMBER_tau_cent}/design_mat_viscode_{VISIT_NUMBER_tau_cent}.txt")
        os.makedirs(os.path.dirname(design_mat_save_path_tau_cent), exist_ok=True)

        # Design matrix
        df_design_matrix_tau_cent.drop("BID").write_csv(design_mat_save_path_tau_cent, separator=" ", include_header=False)

        # Merge list
        # merge_list = [p for p in deviation_maps_paths if os.path.basename(p).split("_")[0] in df_design_matrix_tau_cent["BID"].to_list()]
        tmp_tau_cent = os.path.join(base_path, "normative_fMRI_deviation_clinical_pop")
        merge_list_tau_cent = [os.path.join(tmp_tau_cent, f"{p}_atrophy_seed_deviation_map/{p}_deviation_map_SBC.nii.gz") for p in df_design_matrix_tau_cent["BID"].to_list()]
        with open(os.path.join(os.path.dirname(design_mat_save_path_tau_cent), f"merge_list_viscode_{VISIT_NUMBER_tau_cent}.txt"), "w") as ml_tau_cent:
            for p_tau_cent in merge_list_tau_cent:
                ml_tau_cent.write(f"{p_tau_cent}\n")

        contrast_tau_cent = ["0 1", "0 -1"]
        if df_design_matrix_tau_cent.shape[1] > 2:
            for _ in range(df_design_matrix_tau_cent.shape[1] - 3):
                contrast_tau_cent = [c + " 0" for c in contrast_tau_cent]
            print(contrast_tau_cent)
        with open(os.path.join(os.path.dirname(design_mat_save_path_tau_cent), f"contrast_viscode_{VISIT_NUMBER_tau_cent}.txt"), "w") as c_tau_cent:
            for con_tau_cent in contrast_tau_cent:
                c_tau_cent.write(f"{con_tau_cent}\n")
    return


@app.cell
def _(base_path, gm_mask_path, os, sp, visitcodes):
    # To activate the neurovenv virtual environment, which has compneuro-tools installed
    act_venv_tau_cent = ". /home/teitxe/venvs/neurovenv/bin/activate"

    # Now run the merges and the fit_glm calls
    for visit_number_glm_tau_cent in visitcodes:
        visit_save_path_tau_cent = os.path.join(base_path,
                                    "tau_cent_deviation_study",
                                    f"viscode_{visit_number_glm_tau_cent}")
        merge_path_tau_cent = os.path.join(visit_save_path_tau_cent,
                                f"deviation_maps_merged_viscode_{visit_number_glm_tau_cent}.nii.gz")
        merge_list_path_tau_cent = os.path.join(visit_save_path_tau_cent,
                                    f"merge_list_viscode_{visit_number_glm_tau_cent}.txt")
        design_mat_path_tau_cent = os.path.join(visit_save_path_tau_cent,
                                        f"design_mat_viscode_{visit_number_glm_tau_cent}.txt")
        contrast_mat_path_tau_cent = os.path.join(visit_save_path_tau_cent,
                                        f"contrast_viscode_{visit_number_glm_tau_cent}.txt")


        merge_cmd_tau_cent = (
            f"fslmerge -t {merge_path_tau_cent} $(cat {merge_list_path_tau_cent})"
        )
        sp.run(merge_cmd_tau_cent, shell=True)

        fit_glm_cmd_tau_cent = (
            f"{act_venv_tau_cent} && "
            f"fit_glm --input {merge_path_tau_cent} --design {design_mat_path_tau_cent} "
            f"--contrast {contrast_mat_path_tau_cent} --mask {gm_mask_path} "
            f"--output {visit_save_path_tau_cent}/glm"
        )
        sp.run(fit_glm_cmd_tau_cent, shell=True)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
