# Helper functions for generating spatially constrained null maps with BrainSMASH.
import os

import numpy as np
from brainsmash.mapgen.sampled import Sampled
from brainsmash.workbench.geo import volume


def build_volume_geometry_from_parcellation(parcellation_img, temp_dir):
    """Create BrainSMASH volume geometry files from a volumetric parcellation image.

    Parameters
    ----------
    parcellation_img : nibabel.Nifti1Image
        Volumetric parcellation where each ROI is labeled by an integer.
    temp_dir : str
        Directory where BrainSMASH geometry helper files will be stored.

    Returns
    -------
    dict
        Dictionary with at least 'D' and 'index' keys pointing to generated files.
    """
    parcellation_volume = parcellation_img.get_fdata()
    centroids = []

    # ROI centroid coordinates are used by BrainSMASH to compute spatial distances.
    for parcel_id in np.unique(parcellation_volume):
        if parcel_id == 0:
            continue

        coords = np.argwhere(parcellation_volume == parcel_id)
        centroid = coords.mean(axis=0)
        centroids.append(np.round(centroid).astype(int))

    os.makedirs(temp_dir, exist_ok=True)
    coord_file = os.path.join(temp_dir, "parcellation_coordinates.txt")
    np.savetxt(coord_file, centroids, fmt="%d")

    return volume(coord_file, temp_dir)


def generate_sampled_nulls(x, geometry_files, n_null, n_jobs=-1, **sampled_kwargs):
    """Generate spatially constrained null maps with BrainSMASH Sampled.

    Parameters
    ----------
    x : array-like
        1D parcellated brain map values.
    geometry_files : dict
        Output dictionary from build_volume_geometry_from_parcellation.
    n_null : int
        Number of surrogate null maps.
    n_jobs : int, optional
        Number of parallel jobs used by BrainSMASH.
    **sampled_kwargs
        Additional keyword arguments forwarded to brainsmash.mapgen.sampled.Sampled.

    Returns
    -------
    numpy.ndarray
        Generated null maps.
    """
    x = np.asarray(x).squeeze()
    return Sampled(
        x=x,
        D=geometry_files["D"],
        index=geometry_files["index"],
        n_jobs=n_jobs,
        **sampled_kwargs,
    )(n_null)