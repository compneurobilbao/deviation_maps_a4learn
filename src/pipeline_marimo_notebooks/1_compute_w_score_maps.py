import marimo

__generated_with = "0.18.4"
app = marimo.App()


@app.cell
def _():
    import os
    from os.path import join as opj

    import subprocess as sp
    return opj, os, sp


@app.cell
def _(mo):
    mo.md(r"""
    ### Check that we have the path available
    """)
    return


@app.cell
def _(opj, os):
    wd = "/media/teitxe/EOS_202503/A4study/vbm/"
    normative_model_w_scores = os.path.join(wd, "normative_model_w_scores")

    if not os.path.exists(wd):
        os.makedirs(wd)

    if not os.path.exists(normative_model_w_scores):
        os.makedirs(normative_model_w_scores)

    FSLBIN = opj(os.environ.get("FSLDIR"), "bin")
    return FSLBIN, normative_model_w_scores, wd


@app.cell
def _(mo):
    mo.md(r"""
    ### 1 Fit the GLM to the normative population
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Merge the normative population into a single 4D volume
    """)
    return


@app.cell
def _(FSLBIN, normative_model_w_scores, opj, sp, wd):
    all_s3_dir = opj(wd, "all_s3")
    normative_pop_s3_path = opj(normative_model_w_scores, 'normative_pop_s3.nii.gz')
    normative_merge_list_path = opj(normative_model_w_scores,'vbm_normative_model_merge_list.txt')

    cmd_merge_norm_pop = (f"cd {all_s3_dir} && {opj(FSLBIN, 'fslmerge')} -t "
           f"{normative_pop_s3_path} "
           f"$(cat {normative_merge_list_path})")

    assert sp.run(cmd_merge_norm_pop, shell=True).returncode == 0
    print("Merged all s3 images into a 4D NIfTI file.")
    return all_s3_dir, normative_pop_s3_path


@app.cell
def _(mo):
    mo.md(r"""
    Check that the normative population has 245 volumes
    """)
    return


@app.cell
def _(FSLBIN, normative_model_w_scores, opj, sp):
    cmd_check_norm_vols = (f"{opj(FSLBIN,'fslnvols')} {opj(normative_model_w_scores, 'normative_pop_s3.nii.gz')}")
    output_vols_norm = sp.run(cmd_check_norm_vols, shell=True, capture_output=True).stdout.decode('utf-8')
    num_vols_norm = int(output_vols_norm.strip())
    assert num_vols_norm == 245
    return


@app.cell
def _(normative_model_w_scores, normative_pop_s3_path, opj, sp, wd):
    # Fit the GLM now
    normative_design_path = opj(normative_model_w_scores, "vbm_normative_model_design_matrix.txt")
    normative_contrast_path = opj(normative_model_w_scores, "vbm_normative_model_contrast.txt")
    gm_mask_path = opj(wd, "gm_mask_2mm.nii.gz")
    normative_fit_model_path = opj(normative_model_w_scores, "normative_model_fit")

    act_venv = ". /home/teitxe/venvs/neurovenv/bin/activate"
    cmd_fit_glm = act_venv + ( " && fit_glm --input "
        f"{normative_pop_s3_path} --design {normative_design_path} --contrast {normative_contrast_path} "
        f"--mask {gm_mask_path} --output {normative_fit_model_path}"
    )

    assert sp.run(cmd_fit_glm, shell=True).returncode == 0
    # print(cmd_fit_glm)
    return act_venv, gm_mask_path, normative_fit_model_path


@app.cell
def _(mo):
    mo.md(r"""
    ### 2 Compute W-scores
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    Make the clinical population merge
    """)
    return


@app.cell
def _(FSLBIN, all_s3_dir, normative_model_w_scores, opj, sp):
    clinical_pop_s3_path = opj(normative_model_w_scores, 'clinical_pop_s3.nii.gz')
    clinical_merge_list_path = opj(normative_model_w_scores,'vbm_clinical_merge_list.txt')

    cmd_merge_clinical_pop = (f"cd {all_s3_dir} && {opj(FSLBIN, 'fslmerge')} -t "
           f"{clinical_pop_s3_path} "
           f"$(cat {clinical_merge_list_path})")

    assert sp.run(cmd_merge_clinical_pop, shell=True).returncode == 0
    print("Merged all s3 images into a 4D NIfTI file.")
    return (clinical_pop_s3_path,)


@app.cell
def _(FSLBIN, normative_model_w_scores, opj, sp):
    cmd_check_clinical_vols = (f"{opj(FSLBIN,'fslnvols')} {opj(normative_model_w_scores, 'clinical_pop_s3.nii.gz')}")
    output_vols_clinical = sp.run(cmd_check_clinical_vols, shell=True, capture_output=True).stdout.decode('utf-8')
    num_vols_vols_clinical = int(output_vols_clinical.strip())
    assert num_vols_vols_clinical == 1000
    return


@app.cell
def _(mo):
    mo.md(r"""
    Compute the W-scores
    """)
    return


@app.cell
def _(
    act_venv,
    clinical_pop_s3_path,
    gm_mask_path,
    normative_fit_model_path,
    normative_model_w_scores,
    opj,
    sp,
):
    w_scores_path = opj(normative_model_w_scores, "w_scores")
    betas_path = opj(normative_fit_model_path, "betas.nii.gz")
    residuals_path = opj(normative_fit_model_path, "residuals.nii.gz")
    clinical_design_path = opj(normative_model_w_scores,'vbm_clinical_model_design_matrix.txt')

    cmd_compute_w_scores = (act_venv + " && compute_wmaps "
        f"-i {clinical_pop_s3_path} "
        f"-d {clinical_design_path} "
        f"-b {betas_path} -r {residuals_path} -m {gm_mask_path} "
        f"-o {w_scores_path}"
    )

    # if not os.path.exists(opj(w_scores_path, "w_scores.nii.gz")):
    assert sp.run(cmd_compute_w_scores, shell=True).returncode == 0
    #     print("Computed w-scores for clinical population.")
    # else:
    #     print("W-scores already computed; skipping this step.")
    return (w_scores_path,)


@app.cell
def _(mo):
    mo.md(r"""
    ### 3 correct W-scores
    """)
    return


@app.cell
def _(FSLBIN, gm_mask_path, opj, os, sp, w_scores_path, wd):
    # First we smooth the W-scores
    w_scores_im_path = opj(w_scores_path, 'w_scores.nii.gz')
    s3_w_scores_path = opj(w_scores_path, 'w_scores_s3.nii.gz')
    cmd_s3_w_scores = (
        f"{opj(FSLBIN, 'fslmaths')} {w_scores_im_path} "
        "-s 3 "
        f"{s3_w_scores_path}"
    )

    if not os.path.exists(s3_w_scores_path):
        assert sp.run(cmd_s3_w_scores, shell=True).returncode == 0
        print("Smoothed the w-score maps.")
    else:
        print("W-score maps already smoothed; skipping this step.")

    # After smoothing, we divide by the smoothed GM mask to account for edge effects
    # Then, we multiply by the original gm_mask to retain only GM voxels
    smoothed_gm_mask_path = opj(wd, 'gm_mask_2mm_s3.nii.gz')
    corrected_w_scores_path = opj(w_scores_path, 'w_scores_s3_corrected.nii.gz') 

    cmd_correct_smooth_wscores = (
        f"{opj(FSLBIN, 'fslmaths')} {s3_w_scores_path} "
        f"-div {smoothed_gm_mask_path} "
        f"-mul {gm_mask_path} "
        f"{corrected_w_scores_path}"
    )

    # if not os.path.exists(corrected_w_scores_path):
    output_correct_wscores = sp.run(cmd_correct_smooth_wscores, shell=True)
    assert output_correct_wscores.returncode == 0
    #     print("Corrected smoothed w-score maps by dividing by smoothed GM mask, and multiplying by original GM mask.")
    # else:
    #     print("Smoothed w-score maps already corrected; skipping this step.")
    return (corrected_w_scores_path,)


@app.cell
def _(mo):
    mo.md(r"""
    Now threshold the W-scores
    """)
    return


@app.cell
def _(
    act_venv,
    corrected_w_scores_path,
    gm_mask_path,
    opj,
    os,
    sp,
    w_scores_path,
):
    cmd_threshold_corrected_w_scores = (act_venv + " && binarize_wmaps "
        f"-w {corrected_w_scores_path} -t 1.96 -m {gm_mask_path} -o {w_scores_path}"
    )

    if not os.path.exists(opj(w_scores_path, "w_scores_positive.nii.gz")):
        assert sp.run(cmd_threshold_corrected_w_scores, shell=True).returncode == 0
        print("Thresholded corrected w-scores at |w| > 1.96.")
    else:
        print("Corrected w-scores already thresholded; skipping this step.")
    return


@app.cell
def _(mo):
    mo.md(r"""
    Now split the atrophy seeds
    """)
    return


@app.cell
def _(FSLBIN, opj, os, sp, w_scores_path):
    atrophy_seeds_dir = opj(w_scores_path, "atrophy_seeds")
    if not os.path.exists(atrophy_seeds_dir):
        os.makedirs(atrophy_seeds_dir)

    atrophy_seeds_4d_path = opj(w_scores_path, "w_scores_positive.nii.gz")

    cmd_split_atrophy_seeds = (
        f"{opj(FSLBIN, 'fslsplit')} {atrophy_seeds_4d_path} "
        f"{opj(atrophy_seeds_dir, 'atrophy_seed_')} -t"
    )

    if len(os.listdir(atrophy_seeds_dir)) != 1000:
        assert sp.run(cmd_split_atrophy_seeds, shell=True).returncode == 0
        print("Split corrected w-score maps into individual atrophy seed files.")
    else:
        print("Atrophy seed files already exist; skipping this step.")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
