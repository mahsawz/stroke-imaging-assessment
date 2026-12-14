"""Task 2 - Ischemic lesion segmentation on ISLES 2022 with a 2D U-Net (DWI + ADC).

Pipeline:
  1. PREPARE  each patient: z-score DWI and ADC, resample every axial slice to 2 mm pixels
              and pad to 128x128 (scans come from 3 sites with different resolutions).
  2. SPLIT    patients (not slices!) into train 70% / validation 15% / test 15%.
  3. TRAIN    a 2D U-Net on slices from training patients, loss = BCE + Dice.
              Lesion slices are over-sampled (they are only ~30% of slices).
              Light augmentation: left-right flip, small rotation/zoom, intensity jitter.
              After every epoch: Dice on the validation patients -> keep the best model.
  4. EVALUATE on the held-out test patients, in each scan's ORIGINAL voxel grid:
              Dice, lesion-wise F1, absolute volume difference (mL).
  5. FIGURES  training curves, best and worst cases with explanations, volume agreement.

Run:  python scripts/task2_segmentation.py              (full run, ~20-30 min on one GPU)
      python scripts/task2_segmentation.py --quick      (smoke test: 20 patients, 2 epochs)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

from stroke.config import RESULTS_DIR, SEED
from stroke.data import axial, isles_cases, load_isles_case
from stroke.metrics import abs_volume_diff_ml, dice_bce_loss, dice_score, lesion_wise_f1, remove_small_components
from stroke.models import UNet2D
from stroke.preprocess import normalize_mri
from stroke.viz import plt, save, show

OUT = RESULTS_DIR / "task2"
GRID, TARGET_MM = 128, 2.0


# =============================================================================
# 1. Data preparation
# =============================================================================
def _fit(t, size):
    """Centre-pad (or crop) the last two dims of t to size x size. Returns tensor + slices to undo it."""
    out = t.new_zeros(t.shape[:-2] + (size, size))
    idx = []
    for n in t.shape[-2:]:
        if n >= size:
            s = (n - size) // 2
            idx.append((slice(s, s + size), slice(0, size)))
        else:
            d = (size - n) // 2
            idx.append((slice(0, n), slice(d, d + n)))
    (sx, dx), (sy, dy) = idx
    out[..., dx, dy] = t[..., sx, sy]
    return out, idx


def _unfit(t, idx, shape):
    (sx, dx), (sy, dy) = idx
    out = t.new_zeros(t.shape[:-2] + tuple(shape))
    out[..., sx, sy] = t[..., dx, dy]
    return out


def prepare_case(case):
    d = load_isles_case(case)
    dwi, fg = normalize_mri(d["dwi"])
    adc, _ = normalize_mri(d["adc"], fg)
    X, Y, Z = dwi.shape
    sp = d["spacing"]
    # (X, Y, Z) -> (Z slices, channels, X, Y): one 2D sample per axial slice
    img = torch.from_numpy(np.stack([dwi, adc])).permute(3, 0, 1, 2)
    msk = torch.from_numpy(d["mask"]).permute(2, 0, 1)[:, None].float()
    rs = (round(X * sp[0] / TARGET_MM), round(Y * sp[1] / TARGET_MM))  # size at 2 mm per pixel
    img = F.interpolate(img, rs, mode="bilinear", align_corners=False)  # smooth for images
    msk = F.interpolate(msk, rs, mode="nearest")  # nearest keeps the mask binary
    img, idx = _fit(img, GRID)
    msk, _ = _fit(msk, GRID)
    return {
        "case": case,
        "img": img.float(),  # (Z, 2, 128, 128)
        "mask": msk[:, 0].to(torch.uint8),  # (Z, 128, 128)
        "brain": torch.from_numpy(fg.any(axis=(0, 1))),  # slice contains head tissue?
        "native_mask": d["mask"],  # for evaluation in the original grid
        "native_shape": (X, Y),
        "resampled_shape": rs,
        "idx": idx,
        "spacing": sp,
        "dwi_native": dwi,
        "brain_native": fg,
    }


def split_patients(cases, seed=SEED, frac=(0.70, 0.15, 0.15)):
    """Random split at PATIENT level. Slices of one brain are highly similar; putting some
    in training and others in testing would leak information and inflate the scores."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(cases).tolist()
    n_tr, n_va = round(frac[0] * len(perm)), round(frac[1] * len(perm))
    return {"train": sorted(perm[:n_tr]), "val": sorted(perm[n_tr:n_tr + n_va]), "test": sorted(perm[n_tr + n_va:])}


def slice_dataset(cases_data):
    """Stack all slices that contain head tissue from the given patients."""
    imgs, msks = [], []
    for c in cases_data:
        keep = c["brain"]
        imgs.append(c["img"][keep])
        msks.append(c["mask"][keep])
    return TensorDataset(torch.cat(imgs), torch.cat(msks).float()[:, None])


# =============================================================================
# 2. Augmentation (done on the GPU, on a whole batch)
# =============================================================================
def augment(x, y):
    """Plausible variations of a brain slice, so the model does not memorise the training set:
    left-right flip (strokes occur in both hemispheres), rotation +-15 deg, zoom 0.9-1.1,
    and small intensity scale/shift per channel (mimics scanner differences)."""
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(2), x)
    y = torch.where(flip[:, None, None, None], y.flip(2), y)
    ang = (torch.rand(B, device=x.device) - 0.5) * (2 * np.pi * 15 / 180)
    scl = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.2
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1] = torch.cos(ang) / scl, -torch.sin(ang) / scl
    theta[:, 1, 0], theta[:, 1, 1] = torch.sin(ang) / scl, torch.cos(ang) / scl
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", align_corners=False)
    x = x * (1 + 0.1 * torch.randn(B, x.shape[1], 1, 1, device=x.device)) + 0.1 * torch.randn(
        B, x.shape[1], 1, 1, device=x.device)
    return x, y


# =============================================================================
# 3. Prediction for a whole patient (back in the original grid)
# =============================================================================
@torch.no_grad()
def predict_volume(model, c, device):
    """Lesion probability for every voxel of one patient, in its native (X, Y, Z) grid.
    Test-time augmentation: average the prediction on the slice and on its mirror image."""
    model.eval()
    x = c["img"].to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        p = torch.sigmoid(model(x)).float()
        p = 0.5 * (p + torch.sigmoid(model(x.flip(2))).float().flip(2))
    p = _unfit(p.cpu(), c["idx"], c["resampled_shape"])
    p = F.interpolate(p, c["native_shape"], mode="bilinear", align_corners=False)  # (Z,1,X,Y)
    return p[:, 0].permute(1, 2, 0).numpy()  # (X, Y, Z)


def evaluate(model, cases_data, device, min_voxels=0, thr=0.5):
    rows = []
    for c in cases_data:
        prob = predict_volume(model, c, device)
        pred = remove_small_components((prob > thr).astype(np.uint8), min_voxels)
        gt = c["native_mask"]
        f1, tp, fp, fn = lesion_wise_f1(pred, gt)
        vox_ml = float(np.prod(c["spacing"])) / 1000
        rows.append({
            "case": c["case"],
            "spacing_mm": "x".join(f"{s:.2f}" for s in c["spacing"]),
            "dice": dice_score(pred, gt),
            "lesion_f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "true_ml": gt.sum() * vox_ml,
            "pred_ml": pred.sum() * vox_ml,
            "abs_vol_diff_ml": abs_volume_diff_ml(pred, gt, c["spacing"]),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 4. Training
# =============================================================================
def train(args, data, split, device):
    by_case = {c["case"]: c for c in data}
    tr_ds = slice_dataset([by_case[k] for k in split["train"]])
    va_ds = slice_dataset([by_case[k] for k in split["val"]])
    # Over-sample lesion slices so that about half of each batch contains lesion.
    has_les = tr_ds.tensors[1].flatten(1).amax(1) > 0
    w = torch.where(has_les, 0.5 / has_les.sum(), 0.5 / (~has_les).sum())
    sampler = WeightedRandomSampler(w.double(), num_samples=len(tr_ds), replacement=True,
                                    generator=torch.Generator().manual_seed(SEED))
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, sampler=sampler, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch * 2)
    print(f"train slices {len(tr_ds)} ({int(has_les.sum())} with lesion) | val slices {len(va_ds)}")

    model = UNet2D(in_ch=2, out_ch=1, base=32).to(device)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr_dl))
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    hist, best = [], -1
    ckpt = OUT / "checkpoints" / "unet_best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    val_cases = [by_case[k] for k in split["val"]]
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for x, y in tr_dl:
            x, y = augment(x.to(device), y.to(device))
            with torch.autocast(**amp):
                loss = dice_bce_loss(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad(), torch.autocast(**amp):
            vl = np.mean([dice_bce_loss(model(x.to(device)).float(), y.to(device)).item() for x, y in va_dl])
        vdice = evaluate(model, val_cases, device).dice.mean()
        hist.append({"epoch": ep, "train_loss": np.mean(losses), "val_loss": vl, "val_dice": vdice,
                     "lr": sched.get_last_lr()[0], "sec": time.time() - t0})
        flag = ""
        if vdice > best:
            best, flag = vdice, "  * best, saved"
            torch.save(model.state_dict(), ckpt)
        print(f"epoch {ep:3d}  train loss {hist[-1]['train_loss']:.4f}  val loss {vl:.4f}  "
              f"val Dice {vdice:.3f}  ({hist[-1]['sec']:.0f}s){flag}", flush=True)
    pd.DataFrame(hist).to_csv(OUT / "training_history.csv", index=False)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model, pd.DataFrame(hist)


# =============================================================================
# 5. Figures
# =============================================================================
def figure_curves(hist):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(hist.epoch, hist.train_loss, "-o", ms=3, label="training loss")
    ax[0].plot(hist.epoch, hist.val_loss, "-o", ms=3, label="validation loss")
    ax[0].set(xlabel="epoch", ylabel="BCE + Dice loss", title="Loss decreases during training")
    ax[0].legend()
    ax[1].plot(hist.epoch, hist.val_dice, "-o", ms=3, color="#3cb44b")
    b = hist.val_dice.idxmax()
    ax[1].scatter(hist.epoch[b], hist.val_dice[b], s=120, facecolors="none", edgecolors="k",
                  label=f"best (epoch {hist.epoch[b]}) = {hist.val_dice[b]:.3f}")
    ax[1].set(xlabel="epoch", ylabel="mean Dice (3D, per patient)", title="Validation Dice", ylim=(0, 1))
    ax[1].legend()
    save(fig, OUT / "training_curves.png")


def _error_overlay(ax, img, gt, pr, title):
    """Green = correctly found lesion (TP), red = missed lesion (FN), yellow = false alarm (FP)."""
    show(ax, img, title, vmin=-2, vmax=4)
    rgba = np.zeros(gt.shape + (4,))
    rgba[(gt > 0) & (pr > 0)] = (0.1, 0.9, 0.1, 0.6)
    rgba[(gt > 0) & (pr == 0)] = (1.0, 0.1, 0.1, 0.7)
    rgba[(gt == 0) & (pr > 0)] = (1.0, 0.9, 0.0, 0.7)
    ax.imshow(rgba, interpolation="nearest")


def figure_cases(model, res, by_case, device, min_voxels, name, title, show_errors=False):
    """show_errors=False: slice with the largest true lesion (good cases).
    show_errors=True: slice with the most wrong voxels (missed + false alarm), to explain failures."""
    fig, ax = plt.subplots(len(res), 3, figsize=(9, 3.1 * len(res)))
    ax = np.atleast_2d(ax)
    for r, row in enumerate(res.itertuples()):
        c = by_case[row.case]
        prob = predict_volume(model, c, device)
        pred = remove_small_components((prob > 0.5).astype(np.uint8), min_voxels)
        gt = c["native_mask"]
        if show_errors:
            area = (gt != pred).sum((0, 1))
        else:
            area = gt.sum((0, 1)) if gt.any() else pred.sum((0, 1))
        k = int(np.argmax(area))
        dwi = np.where(c["brain_native"], c["dwi_native"], -2)  # background drawn black
        lab = row.case.replace("sub-strokecase", "case ")
        show(ax[r, 0], axial(dwi, k), f"{lab}, slice {k}  ({row.spacing_mm} mm)", vmin=-2, vmax=4)
        show(ax[r, 1], axial(prob, k), "predicted probability", cmap="magma", vmin=0, vmax=1)
        _error_overlay(ax[r, 2], axial(dwi, k), axial(gt, k), axial(pred, k),
                       f"Dice {row.dice:.2f} | F1 {row.lesion_f1:.2f}\n"
                       f"true {row.true_ml:.1f} mL, pred {row.pred_ml:.1f} mL")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ((0.1, 0.9, 0.1), (1, 0.1, 0.1), (1, 0.9, 0))]
    fig.legend(handles, ["found (TP)", "missed (FN)", "false alarm (FP)"], loc="lower center", ncol=3)
    fig.suptitle(title, y=1.0)
    save(fig, OUT / name)


def figure_volume(res):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = res.true_ml.clip(lower=0.01)
    ax[0].scatter(t, res.pred_ml.clip(lower=0.01), c=res.dice, cmap="viridis", vmin=0, vmax=1)
    lim = (0.01, max(t.max(), res.pred_ml.max()) * 1.5)
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="true volume (mL)",
              ylabel="predicted volume (mL)", title="Volume agreement (colour = Dice)")
    ax[1].scatter(t, res.dice, color="#4363d8")
    ax[1].set(xscale="log", xlabel="true lesion volume (mL)", ylabel="Dice", ylim=(-0.02, 1.02),
              title="Small lesions are the hardest")
    save(fig, OUT / "test_volume_and_size.png")


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--quick", action="store_true", help="smoke test on 20 patients, 2 epochs")
    ap.add_argument("--eval-only", action="store_true", help="skip training, load the saved best checkpoint")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)
    OUT.mkdir(parents=True, exist_ok=True)

    cases = isles_cases()
    if args.quick:
        cases, args.epochs = cases[:20], 2
    data = [prepare_case(c) for c in tqdm(cases, desc="preparing")]
    by_case = {c["case"]: c for c in data}
    split = split_patients(cases)
    (OUT / "split.json").write_text(json.dumps(split, indent=1))
    print({k: len(v) for k, v in split.items()}, "patients")

    if args.eval_only:
        model = UNet2D(in_ch=2, out_ch=1, base=32).to(device)
        model.load_state_dict(torch.load(OUT / "checkpoints" / "unet_best.pt", map_location=device))
        hist = pd.read_csv(OUT / "training_history.csv")
    else:
        model, hist = train(args, data, split, device)
    figure_curves(hist)

    # Post-processing chosen on VALIDATION patients only (never on the test set):
    # remove predicted blobs smaller than N voxels if that improves lesion-wise F1.
    val_cases = [by_case[k] for k in split["val"]]
    tune = {n: evaluate(model, val_cases, device, n) for n in (0, 3, 5, 10, 20)}
    tune_tab = pd.DataFrame({n: {"dice": r.dice.mean(), "lesion_f1": r.lesion_f1.mean()} for n, r in tune.items()}).T
    min_voxels = int(tune_tab.lesion_f1.idxmax())
    print("min-component tuning on validation:\n", tune_tab.round(3), "\nchosen:", min_voxels)

    res = evaluate(model, [by_case[k] for k in split["test"]], device, min_voxels)
    res.to_csv(OUT / "test_per_patient.csv", index=False)
    summary = {
        "n_patients": {k: len(v) for k, v in split.items()},
        "best_epoch": int(hist.epoch[hist.val_dice.idxmax()]),
        "val_dice_best": round(float(hist.val_dice.max()), 3),
        "min_component_voxels": min_voxels,
        "test": {m: {"mean": round(float(res[m].mean()), 3), "std": round(float(res[m].std()), 3),
                     "median": round(float(res[m].median()), 3)}
                 for m in ("dice", "lesion_f1", "abs_vol_diff_ml")},
        "test_lesions": {"found": int(res.tp.sum()), "missed": int(res.fn.sum()), "false_alarms": int(res.fp.sum())},
        "test_dice_by_lesion_size": {
            label: round(float(res.loc[mask, "dice"].mean()), 3)
            for label, mask in (("<5 mL", res.true_ml < 5), (">=5 mL", res.true_ml >= 5))
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    figure_volume(res)
    pos = res[res.true_ml > 0].sort_values("dice")
    figure_cases(model, pos.tail(3)[::-1], by_case, device, min_voxels, "test_good_cases.png",
                 "Test set: 3 best cases")
    figure_cases(model, pos.head(3), by_case, device, min_voxels, "test_failure_cases.png",
                 "Test set: 3 worst cases (slice with most errors)", show_errors=True)


if __name__ == "__main__":
    main()
