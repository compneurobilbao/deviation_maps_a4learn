import marimo

__generated_with = "0.23.5"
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
def _(image, maskers, plotting):
    zstat_path = "./contrast_0/Zstat_contrast.nii.gz"
    gm_mask_path = "../../fMRI/GM_mask_2mm.nii.gz"

    gm_masker = maskers.NiftiMasker(gm_mask_path)
    gm_masker.fit()

    z_map = image.load_img(zstat_path)
    z_map_masked = gm_masker.transform(z_map)
    z_map_masked_im = gm_masker.inverse_transform(z_map_masked)
    plotting.plot_stat_map(z_map_masked_im)
    plotting.show()
    return gm_masker, z_map


@app.cell
def _():
    # Parcellation path
    parcellation_2507_path = "/home/teitxe/random/learn_neuromaps/parcellation_2507.nii.gz"
    return (parcellation_2507_path,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Preclinical concepts and test the correlation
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
    # Take the list of preclinical concepts and put them into a list
    preclinical_concepts = pl.read_csv("./preclinical_concepts.csv", has_header=True, separator=",")["concept"].to_list()

    # Maps directory
    concept_maps_dir = "/home/teitxe/random/learn_neuromaps/data/raw/neurosynth_nimare/"
    return concept_maps_dir, preclinical_concepts


@app.cell
def _(
    compare_maps,
    concept_maps_dir,
    gm_masker,
    os,
    parcellation_2507_path,
    preclinical_concepts,
    z_map_masked_im_abs,
):
    preclinical_concepts_correlations = {} # Concept name, and inside concept name, {correlation: p-value}

    for i, concept in enumerate(preclinical_concepts):
        concept_map_path = os.path.join(concept_maps_dir, concept, "z_desc-association.nii.gz")
        print(concept_map_path)
        concept_map_masked = gm_masker.transform(concept_map_path)
        concept_map_masked_im = gm_masker.inverse_transform(concept_map_masked)
        corr_value, p_value = compare_maps(concept_map_masked_im, z_map_masked_im_abs,
                                           parcellation_path=parcellation_2507_path, n_null=5000, method="pearsonr")
        preclinical_concepts_correlations[concept] = {"correlation": corr_value, "p_value": p_value}
        print(f"Concept: {concept}, Correlation: {corr_value:.4f}, P-value: {p_value:.4f}")
    return (preclinical_concepts_correlations,)


@app.cell
def _(preclinical_concepts_correlations):
    # # Save this as a pickle file
    import pickle

    with open("preclinical_concepts_correlations.pkl", "wb") as f:
        pickle.dump(preclinical_concepts_correlations, f)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
