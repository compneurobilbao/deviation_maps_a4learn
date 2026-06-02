import marimo

__generated_with = "0.18.4"
app = marimo.App()


@app.cell
def _():
    import os

    import polars as pl

    from nilearn import image

    from glob import glob
    return glob, os


@app.cell
def _(mo):
    mo.md(r"""
    ### Load the clinical population merge list
    """)
    return


@app.cell
def _(os):
    if os.path.exists("/media/teitxe/EOS_202503"):
        base_path = "/media/teitxe/EOS_202503/A4study/vbm/"
    else:
        exit("Base path not found")

    # Load the clinical data merge list
    with open(os.path.join(base_path, "normative_model_w_scores/vbm_clinical_merge_list.txt"), "r") as f:
        clinical_bids = [name.replace(".nii.gz", "") for name in f.read().splitlines()]
    return base_path, clinical_bids


@app.cell
def _(base_path, glob, os):
    out_path = os.path.join(base_path, "normative_model_w_scores/w_scores/atrophy_seeds")
    seed_paths = sorted(glob(os.path.join(out_path, "*.nii.gz")))
    return out_path, seed_paths


@app.cell
def _(clinical_bids, os, out_path, seed_paths):
    for old_path, bid in zip(seed_paths, clinical_bids):
        # if not os.path.exists(os.path.join(out_path, f"atrophy_seed_{bid}.nii.gz")):
        os.rename(old_path, os.path.join(out_path, f"atrophy_seed_{bid}.nii.gz"))
        # else:
        #     print(f"File atrophy_seed_{bid}.nii.gz already exists. Skipping rename.")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
