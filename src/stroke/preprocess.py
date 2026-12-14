"""Intensity preprocessing for CT and MRI.

CT and MRI need different treatment because their numbers mean different things:

* CT voxels are Hounsfield units (HU), a physical scale that is the same on
  every scanner (water = 0, air = -1000). We can therefore use FIXED windows.
* MRI voxels have no fixed unit: the same tissue can be 300 on one scanner and
  1500 on another. We therefore normalise EACH scan by its own statistics.
"""
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

# ----------------------------------------------------------------------------
# CT windowing
# ----------------------------------------------------------------------------
# (window level, window width) in HU. Level = centre of the window, width = range.
CT_WINDOWS = {
    # Brain window: HU 0..80. Brain tissue (~20-45 HU), CSF (~0-15) and fresh blood
    # (~50-80 HU) all fall inside, so they use the full grey range; bone and air are
    # clipped to white/black. This is the standard first window for suspected stroke.
    "brain": (40, 80),
    # Subdural window: HU -20..180. Wider, so a thin bright bleed lying next to the
    # bright skull (subdural/epidural haematoma) is not lost in the white bone.
    "subdural": (80, 200),
    # Soft-tissue window: HU -150..230. Shows the scalp and skull edge, giving the
    # classifier context about where the brain ends.
    "soft_tissue": (40, 380),
}


def window_ct(hu, level=40, width=80):
    """Clip HU to [level - width/2, level + width/2] and rescale to [0, 1]."""
    lo, hi = level - width / 2, level + width / 2
    return ((np.clip(hu, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def multi_window_ct(hu, windows=("brain", "subdural", "soft_tissue")):
    """Stack several windows as channels -> array of shape (n_windows, ...).

    A radiologist flips between windows when reading a head CT; giving all three
    to the network at once lets it see what each window shows. It also yields
    3 channels, which matches ImageNet-pretrained networks that expect RGB.
    """
    return np.stack([window_ct(hu, *CT_WINDOWS[w]) for w in windows], axis=0)


# ----------------------------------------------------------------------------
# MRI normalisation
# ----------------------------------------------------------------------------
def foreground_mask(img):
    """Head/brain voxels vs background air, using Otsu's threshold.

    Otsu picks the intensity that best separates the image histogram into two
    groups (dark background vs bright tissue). Simple, automatic, no extra model.
    """
    thr = threshold_otsu(img[img > np.percentile(img, 1)])
    fg = img > thr * 0.5  # a little lower than Otsu, to keep darker tissue
    # CSF in the ventricles is dark on DWI and would leave holes: fill them slice by slice.
    for k in range(fg.shape[2]):
        fg[:, :, k] = ndimage.binary_fill_holes(fg[:, :, k])
    return fg


def normalize_mri(img, fg=None, clip=(0.5, 99.5)):
    """Z-score normalisation inside the foreground: (x - mean) / std.

    1. Clip extreme outliers (top/bottom 0.5% of foreground voxels).
    2. Subtract the foreground mean and divide by its standard deviation, so every
       scan ends up with mean 0 and std 1 inside the head, whatever the scanner.
    3. Background is set to 0.
    Statistics are computed on the foreground only; otherwise the large amount of
    background air (~50% of the volume) would distort them.
    """
    if fg is None:
        fg = foreground_mask(img)
    vals = img[fg]
    lo, hi = np.percentile(vals, clip)
    img = np.clip(img, lo, hi)
    vals = img[fg]
    out = (img - vals.mean()) / (vals.std() + 1e-8)
    out[~fg] = 0.0
    return out.astype(np.float32), fg
