"""Segmentation metrics and loss (Task 2).

All metrics are computed per patient, in 3D, in the scan's original voxel grid.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

CONN26 = np.ones((3, 3, 3))


# ----------------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------------
def dice_bce_loss(logits, target, smooth=1.0):
    """BCE + soft Dice.

    * BCE (binary cross-entropy) judges every pixel on its own. Alone, it is dominated
      by the ~99.7% background pixels: predicting "no lesion everywhere" already gives
      a low BCE.
    * Soft Dice measures OVERLAP between prediction and lesion, so it only cares about
      the lesion region and is insensitive to how much background there is. This is the
      standard fix for severe class imbalance in lesion segmentation.
    * BCE keeps gradients smooth and stable early in training; Dice targets the metric
      we report. Using both is common practice (e.g. nnU-Net's default).
    Dice is computed over the whole batch, so slices without lesion do not produce 0/0.
    """
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    dice = (2 * inter + smooth) / (p.sum() + target.sum() + smooth)
    return bce + (1 - dice)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def dice_score(pred, gt):
    """Dice = 2|P∩G| / (|P| + |G|), from 0 (no overlap) to 1 (perfect).
    If both are empty the prediction is perfect -> 1."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    denom = pred.sum() + gt.sum()
    return 1.0 if denom == 0 else 2.0 * (pred & gt).sum() / denom


def lesion_wise_f1(pred, gt):
    """Detection quality per LESION, not per voxel (as in the ISLES 2022 challenge).

    Split prediction and ground truth into separate lesions (connected components).
      TP = ground-truth lesions touched by at least one predicted voxel  (found)
      FN = ground-truth lesions with no predicted voxel                  (missed)
      FP = predicted lesions that touch no ground-truth voxel            (false alarm)
    F1 = 2TP / (2TP + FP + FN). This rewards finding small lesions, which Dice ignores
    because a tiny lesion contributes almost nothing to the total voxel overlap.
    """
    gt_lab, n_gt = ndimage.label(gt, structure=CONN26)
    pr_lab, n_pr = ndimage.label(pred, structure=CONN26)
    tp = len(np.setdiff1d(np.unique(gt_lab[pred > 0]), [0]))
    fn = n_gt - tp
    fp = n_pr - len(np.setdiff1d(np.unique(pr_lab[gt > 0]), [0]))
    denom = 2 * tp + fp + fn
    f1 = 1.0 if denom == 0 else 2 * tp / denom
    return f1, tp, fp, fn


def abs_volume_diff_ml(pred, gt, spacing):
    """|predicted volume - true volume| in millilitres. Clinically relevant: infarct
    volume is used in treatment decisions (e.g. thrombectomy eligibility in trials)."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    return abs(int(pred.sum()) - int(gt.sum())) * vox_ml


def remove_small_components(mask, min_voxels):
    """Drop predicted blobs smaller than min_voxels (typical noise specks)."""
    if min_voxels <= 0 or not mask.any():
        return mask
    lab, n = ndimage.label(mask, structure=CONN26)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.isin(lab, np.where(sizes >= min_voxels)[0] + 1)
    return keep.astype(mask.dtype)
