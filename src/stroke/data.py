"""Finding and loading the two datasets.

Both datasets are stored as NIfTI (.nii.gz): a 3D array of voxel values plus a
header that says how big each voxel is (in mm) and where the volume sits in
the scanner's coordinate system (the "affine" matrix).
"""
from pathlib import Path

import nibabel as nib
import numpy as np

from .config import BHSD_DIR, ISLES_DIR


# ----------------------------------------------------------------------------
# Generic
# ----------------------------------------------------------------------------
def load_nifti(path, canonical=True):
    """Load a NIfTI file and return (array, voxel_spacing_mm, affine).

    canonical=True re-orders the axes to the standard RAS orientation
    (x: left->Right, y: posterior->Anterior, z: inferior->Superior). Scans from
    different scanners can be stored with their axes in different orders; this
    makes "axis 2 = axial slices" true for every file. Because the image and its
    mask share the same affine, they are re-oriented identically and stay aligned.
    """
    img = nib.load(str(path))
    if canonical:
        img = nib.as_closest_canonical(img)
    arr = np.asarray(img.dataobj, dtype=np.float32)  # applies the header's scale/offset
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    return arr, spacing, img.affine


def axial(vol, k):
    """Return axial slice k in radiological display convention.

    Radiologists view scans as if facing the patient: the patient's right side is
    on the LEFT of the screen and the front of the head at the top.
    """
    return np.rot90(vol[:, :, k])[:, ::-1]


# ----------------------------------------------------------------------------
# ISLES 2022 (MRI, ischemic stroke)
# ----------------------------------------------------------------------------
def isles_cases(root=ISLES_DIR):
    """Sorted list of case ids, e.g. 'sub-strokecase0001'."""
    return sorted(p.name for p in Path(root).glob("sub-strokecase*") if p.is_dir())


def isles_paths(case, root=ISLES_DIR):
    root = Path(root)
    ses = root / case / "ses-0001"
    return {
        "dwi": ses / "dwi" / f"{case}_ses-0001_dwi.nii.gz",
        "adc": ses / "dwi" / f"{case}_ses-0001_adc.nii.gz",
        "flair": ses / "anat" / f"{case}_ses-0001_FLAIR.nii.gz",
        "mask": root / "derivatives" / case / "ses-0001" / f"{case}_ses-0001_msk.nii.gz",
    }


def load_isles_case(case, root=ISLES_DIR):
    """DWI, ADC and lesion mask of one patient (all in the same 2 mm DWI space).

    FLAIR is not loaded: in ISLES 2022 it is stored at a different resolution and
    is not registered to the DWI/mask space, and the task only asks for DWI + ADC.
    """
    p = isles_paths(case, root)
    dwi, spacing, _ = load_nifti(p["dwi"])
    adc, _, _ = load_nifti(p["adc"])
    mask, _, _ = load_nifti(p["mask"])
    return {"dwi": dwi, "adc": adc, "mask": (mask > 0.5).astype(np.uint8), "spacing": spacing}


# ----------------------------------------------------------------------------
# BHSD (CT, hemorrhagic stroke)
# ----------------------------------------------------------------------------
def bhsd_cases(root=BHSD_DIR):
    """Sorted list of case ids (file name without .nii.gz)."""
    return sorted(p.name[: -len(".nii.gz")] for p in (Path(root) / "images").glob("*.nii.gz"))


def bhsd_paths(case, root=BHSD_DIR):
    root = Path(root)
    return {
        "ct": root / "images" / f"{case}.nii.gz",
        "mask": root / "ground truths" / f"{case}.nii.gz",
    }


def load_bhsd_case(case, root=BHSD_DIR):
    """CT in Hounsfield units and the subtype mask (0 = none, 1..5 = subtype)."""
    p = bhsd_paths(case, root)
    ct, spacing, _ = load_nifti(p["ct"])
    mask, _, _ = load_nifti(p["mask"])
    return {"ct": ct, "mask": np.rint(mask).astype(np.uint8), "spacing": spacing}
