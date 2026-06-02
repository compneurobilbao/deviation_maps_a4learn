import marimo

__generated_with = "0.23.1"
app = marimo.App()


@app.cell
def _():
    import os

    import nibabel as nib
    import numpy as np
    import matplotlib.pyplot as plt
    import polars as pl

    from nilearn import image
    from nilearn import maskers

    from scipy.stats import pearsonr, spearmanr
    from neuromaps import nulls, transforms, datasets, images, resampling, stats, parcellate
    from netneurotools import datasets as nntdata
    from nilearn import plotting

    from spatial_nulls import build_volume_geometry_from_parcellation, generate_sampled_nulls

    return (
        build_volume_geometry_from_parcellation,
        generate_sampled_nulls,
        image,
        maskers,
        nib,
        np,
        os,
        parcellate,
        pearsonr,
        pl,
        plotting,
        plt,
        spearmanr,
        stats,
    )


@app.cell
def _(
    build_volume_geometry_from_parcellation,
    generate_sampled_nulls,
    nib,
    np,
    os,
    parcellate,
    pearsonr,
    spearmanr,
    stats,
):
    def corr(x, y, method):
        if method == "pearson":
            return pearsonr(x, y).statistic
        return spearmanr(x, y).statistic

    def compare_maps(neuromaps_map, stat_map, parcellation_path, n_null:int =5000, method:str="pearsonr"):
        if parcellation_path is None:
            raise ValueError("Parcellation path must be provided for spatially-constrained null model.")
        else:
            parcellation_2507 = nib.load(parcellation_path)
        parcellater = parcellate.Parcellater(parcellation_2507, "mni152")
        os.makedirs("./temp_dir", exist_ok=True)
        geom = build_volume_geometry_from_parcellation(parcellation_2507, "./temp_dir")

        neuromaps_parc = np.asarray(parcellater.fit_transform(neuromaps_map, space="MNI152")).squeeze()
        stat_parc = np.asarray(parcellater.fit_transform(stat_map, space="MNI152")).squeeze()
        valid = np.isfinite(neuromaps_parc) & np.isfinite(stat_parc)
        neuromaps_parc = neuromaps_parc[valid]
        stat_parc = stat_parc[valid]

        observed_r = stats.compare_images(neuromaps_parc, stat_parc, metric=method)

        sampled_kwargs = {
            "ns": 250,
            "knn": 200,
            "pv": 70,
            "nh": 50,
        }

        nulls = generate_sampled_nulls(
            x=stat_parc,
            geometry_files=geom,
            n_null=n_null,
            n_jobs=-1,
            **sampled_kwargs,
        )
        null_corrs = np.array([corr(null_map, neuromaps_parc, method) for null_map in nulls])
        p_two_sided = (np.sum(np.abs(null_corrs) >= np.abs(observed_r)) + 1) / (len(null_corrs) + 1)

        return observed_r, p_two_sided


    return (compare_maps,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Define our statistical map locations
    """)
    return


@app.cell
def _():
    zstat_path = "./contrast_0/Zstat_contrast.nii.gz"
    gm_mask_path = "../../fMRI/GM_mask_2mm.nii.gz"

    neurosynth_new_pc1 = "/home/teitxe/random/learn_neuromaps/data/derivatives/neurosynth/cogpc1.nii.gz"
    neurosynth_new_pc2 = "/home/teitxe/random/learn_neuromaps/data/derivatives/neurosynth/cogpc2.nii.gz"
    return gm_mask_path, neurosynth_new_pc1, neurosynth_new_pc2, zstat_path


@app.cell
def _(gm_mask_path, maskers, neurosynth_new_pc1, neurosynth_new_pc2):
    gm_masker = maskers.NiftiMasker(gm_mask_path)
    gm_masker.fit()

    neurosynth_new_pc1_masked = gm_masker.transform(neurosynth_new_pc1)
    neurosynth_new_pc1_masked_im = gm_masker.inverse_transform(neurosynth_new_pc1_masked)

    neurosynth_new_pc2_masked = gm_masker.transform(neurosynth_new_pc2)
    neurosynth_new_pc2_masked_im = gm_masker.inverse_transform(neurosynth_new_pc2_masked)
    return (
        gm_masker,
        neurosynth_new_pc1_masked_im,
        neurosynth_new_pc2_masked_im,
    )


@app.cell
def _(gm_masker, image, plotting, zstat_path):
    z_map = image.load_img(zstat_path)
    z_map_masked = gm_masker.transform(z_map)
    z_map_masked_im = gm_masker.inverse_transform(z_map_masked)
    plotting.plot_stat_map(z_map_masked_im)
    plotting.show()
    return z_map, z_map_masked_im


@app.cell
def _(neurosynth_new_pc1_masked_im, plt, z_map_masked_im):
    plt.scatter(neurosynth_new_pc1_masked_im.get_fdata().flatten(), z_map_masked_im.get_fdata().flatten(), alpha=0.5)
    plt.xlabel("Neurosynth PC1 Map (123 concepts)")
    plt.ylabel("Z-Statistic (Higher values are positive deviations)")
    plt.title("Comparison of Maps")
    plt.show()
    return


@app.cell
def _(neurosynth_new_pc2_masked_im, plt, z_map_masked_im):
    plt.scatter(neurosynth_new_pc2_masked_im.get_fdata().flatten(), z_map_masked_im.get_fdata().flatten(), alpha=0.5)
    plt.xlabel("Neurosynth PC2 Map (123 concepts)")
    plt.ylabel("Z-Statistic (Higher values are positive deviations)")
    plt.title("Comparison of Maps")
    plt.show()
    return


@app.cell
def _():
    # Parcellation path
    parcellation_2507_path = "/home/teitxe/random/learn_neuromaps/parcellation_2507.nii.gz"
    return (parcellation_2507_path,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Get the Neurosynth CogPC1 map, resample it to MNI152 2mm and test correlation with Zstat map
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Own source PC1
    """)
    return


@app.cell
def _(neurosynth_new_pc1_masked_im, stats, z_map_masked_im):
    stats.compare_images(neurosynth_new_pc1_masked_im, z_map_masked_im, metric="pearsonr")
    return


@app.cell
def _():
    # compare_maps(neurosynth_new_pc1_masked_im, z_map_masked_im, n_null=5000, method="pearsonr", parcellation_path=parcellation_2507_path)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Own source PC2
    """)
    return


@app.cell
def _(neurosynth_new_pc2_masked_im, stats, z_map_masked_im):
    stats.compare_images(neurosynth_new_pc2_masked_im, z_map_masked_im, metric="pearsonr")
    return


@app.cell
def _():
    # compare_maps(neurosynth_new_pc2_masked_im, z_map_masked_im, n_null=5000, method="pearsonr", parcellation_path=parcellation_2507_path)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Top 10 loadings for PC1 and test the correlation
    """)
    return


@app.cell
def _(gm_masker, np, z_map):
    # We compare the absolue value of the Zmap with the cognitive concept maps.
    z_map_masked_abs = np.abs(gm_masker.transform(z_map))
    z_map_masked_im_abs = gm_masker.inverse_transform(z_map_masked_abs)
    return (z_map_masked_im_abs,)


@app.cell
def _(pl):
    # Take the top 10 concepts with the highest loadings on PC1
    loadings_pc1_path = "/home/teitxe/random/learn_neuromaps/data/derivatives/neurosynth/cogpc1_loadings.tsv"
    top_10_concepts_cogpc1 = pl.read_csv(loadings_pc1_path, separator="\t", has_header=True).head(10)["Term"].to_list()

    # Take the top 10 concepts with the highest loadings on PC2
    loadings_pc2_path = "/home/teitxe/random/learn_neuromaps/data/derivatives/neurosynth/cogpc2_loadings.tsv"
    top_10_concepts_cogpc2 = pl.read_csv(loadings_pc2_path, separator="\t", has_header=True).head(10)["Term"].to_list()

    # Maps directory
    concept_maps_dir = "/home/teitxe/random/learn_neuromaps/data/raw/neurosynth_nimare/"
    return concept_maps_dir, top_10_concepts_cogpc1, top_10_concepts_cogpc2


@app.cell
def _(
    compare_maps,
    concept_maps_dir,
    gm_masker,
    os,
    parcellation_2507_path,
    top_10_concepts_cogpc1,
    z_map_masked_im_abs,
):
    top_10_concepts_correlations_pc1 = {} # Concept name, and inside concept name, {correlation: p-value}

    for i, concept in enumerate(top_10_concepts_cogpc1):
        concept_map_path = os.path.join(concept_maps_dir, concept, "z_desc-association.nii.gz")
        print(concept_map_path)
        concept_map_masked = gm_masker.transform(concept_map_path)
        concept_map_masked_im = gm_masker.inverse_transform(concept_map_masked)
        corr_value, p_value = compare_maps(concept_map_masked_im, z_map_masked_im_abs,
                                           parcellation_path=parcellation_2507_path, n_null=5000, method="pearsonr")
        top_10_concepts_correlations_pc1[concept] = {"correlation": corr_value, "p_value": p_value}
        print(f"PC1 - Concept: {concept}, Correlation: {corr_value:.4f}, P-value: {p_value:.4f}")
    return (top_10_concepts_correlations_pc1,)


@app.cell
def _(top_10_concepts_correlations_pc1):
    # # Save this as a pickle file
    import pickle

    with open("top_10_concepts_correlations_pc1.pkl", "wb") as f:
        pickle.dump(top_10_concepts_correlations_pc1, f)
    return (pickle,)


@app.cell
def _(
    compare_maps,
    concept_maps_dir,
    gm_masker,
    os,
    parcellation_2507_path,
    pickle,
    top_10_concepts_cogpc2,
    z_map_masked_im_abs,
):
    top_10_concepts_correlations_pc2 = {} # Concept name, and inside concept name, {correlation: p-value}

    for i_pc2, concept_pc2 in enumerate(top_10_concepts_cogpc2):
        concept_map_path_pc2 = os.path.join(concept_maps_dir, concept_pc2, "z_desc-association.nii.gz")
        concept_map_masked_pc2 = gm_masker.transform(concept_map_path_pc2)
        concept_map_masked_im_pc2 = gm_masker.inverse_transform(concept_map_masked_pc2)
        corr_value_pc2, p_value_pc2 = compare_maps(concept_map_masked_im_pc2, z_map_masked_im_abs,
                                           parcellation_path=parcellation_2507_path, n_null=5000, method="pearsonr")
        top_10_concepts_correlations_pc2[concept_pc2] = {"correlation": corr_value_pc2, "p_value": p_value_pc2}
        print(f"PC2 - Concept: {concept_pc2}, Correlation: {corr_value_pc2:.4f}, P-value: {p_value_pc2:.4f}")

    with open("top_10_concepts_correlations_pc2.pkl", "wb") as f_pc2:
        pickle.dump(top_10_concepts_correlations_pc2, f_pc2)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
