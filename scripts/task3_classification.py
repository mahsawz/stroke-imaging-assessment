"""Task 3 - Slice-level intracranial hemorrhage classification on BHSD (non-contrast CT).

Pipeline:
  1. LABELS   a slice is positive if its mask contains any hemorrhage voxel (1..5).
              For the multi-label extension we also keep one yes/no flag per subtype.
  2. INPUT    each slice as 3 CT windows (brain, subdural, soft tissue) -> 3-channel
              image, resized 512 -> 256 px for speed.
  3. SPLIT    by PATIENT (file name = ID_<patient>_ID_<study>; one patient has two scans).
  4. MODEL    ResNet-18 pretrained on ImageNet, last layer replaced by
                - 1 output  (binary: hemorrhage yes/no), or
                - 6 outputs (--multilabel: any + EDH, IPH, IVH, SAH, SDH; sigmoid each).
  5. METRICS  ROC AUC (with 95% bootstrap CI over patients), confusion matrix,
              sensitivity/specificity at a threshold chosen on VALIDATION for >=95% sensitivity.
  6. GRAD-CAM heatmaps of where the network looks + a check that it looks at the bleed.

Run:  python scripts/task3_classification.py                 (binary)
      python scripts/task3_classification.py --multilabel    (extension)
"""
import argparse
import json
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from pytorch_grad_cam import GradCAM
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from stroke.config import BHSD_LABELS, DATA_ROOT, RESULTS_DIR, SEED
from stroke.data import axial, bhsd_cases, load_bhsd_case
from stroke.preprocess import multi_window_ct
from stroke.viz import overlay, plt, save, show

SIZE = 256
SUBTYPES = list(BHSD_LABELS.values())  # EDH, IPH, IVH, SAH, SDH
CACHE = DATA_ROOT / "cache" / f"bhsd_slices_{SIZE}.npz"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


# =============================================================================
# 1-2. Build the slice dataset (cached, because windowing 6400 slices takes minutes)
# =============================================================================
def build_cache():
    imgs, msks, labels, cases = [], [], [], []
    for case in tqdm(bhsd_cases(), desc="slicing BHSD"):
        d = load_bhsd_case(case)
        for k in range(d["ct"].shape[2]):
            hu, m = axial(d["ct"], k).copy(), axial(d["mask"], k).copy()
            x = torch.from_numpy(multi_window_ct(hu))[None]  # (1, 3, H, W) in [0, 1]
            x = F.interpolate(x, (SIZE, SIZE), mode="bilinear", align_corners=False)[0]
            mk = F.interpolate(torch.from_numpy(m)[None, None].float(), (SIZE, SIZE), mode="nearest")[0, 0]
            imgs.append((x * 255).round().to(torch.uint8).numpy())  # uint8 to keep RAM low (~1.3 GB)
            msks.append(mk.to(torch.uint8).numpy())
            labels.append([int((m > 0).any())] + [int((m == v).any()) for v in BHSD_LABELS])
            cases.append(case)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, imgs=np.stack(imgs), msks=np.stack(msks), labels=np.array(labels), cases=np.array(cases))


class SliceDataset(Dataset):
    def __init__(self, imgs, labels, idx, train):
        self.imgs, self.labels, self.idx, self.train = imgs, labels, idx, train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = torch.from_numpy(self.imgs[j]).float() / 255
        if self.train:  # augmentation: left-right flip, small rotation and zoom
            if torch.rand(1) < 0.5:
                x = x.flip(2)
            ang = float(torch.empty(1).uniform_(-15, 15))
            scl = float(torch.empty(1).uniform_(0.9, 1.1))
            x = torchvision.transforms.functional.affine(x, angle=ang, translate=[0, 0], scale=scl, shear=[0.0])
        x = (x - IMAGENET_MEAN) / IMAGENET_STD  # same normalisation the pretrained weights expect
        return x, torch.from_numpy(self.labels[j]).float(), j


def patient_of(case):
    return "_".join(case.split("_")[:2])  # 'ID_2db7ee14_ID_xxxx' -> 'ID_2db7ee14'


def split_by_patient(cases, seed=SEED, frac=(0.70, 0.15, 0.15)):
    patients = sorted(set(patient_of(c) for c in cases))
    perm = np.random.default_rng(seed).permutation(patients).tolist()
    n_tr, n_va = round(frac[0] * len(perm)), round(frac[1] * len(perm))
    groups = {"train": set(perm[:n_tr]), "val": set(perm[n_tr:n_tr + n_va]), "test": set(perm[n_tr + n_va:])}
    return {k: np.array([i for i, c in enumerate(cases) if patient_of(c) in g]) for k, g in groups.items()}


# =============================================================================
# 4. Model
# =============================================================================
def make_model(n_out):
    """ResNet-18 pretrained on ImageNet. Edges, textures and shapes learned from 1.2M
    natural images transfer well to CT, which matters with only ~130 training patients."""
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(m.fc.in_features, n_out)
    return m


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    probs, ys, ids = [], [], []
    for x, y, j in dl:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = torch.sigmoid(model(x.to(device)).float())
        probs.append(p.cpu()); ys.append(y); ids.append(j)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy(), torch.cat(ids).numpy()


# =============================================================================
# 5. Threshold and metrics
# =============================================================================
def threshold_for_sensitivity(y, p, target=0.95):
    """Highest threshold whose sensitivity on the VALIDATION set is still >= target.
    Clinical reasoning: a missed bleed can lead to giving clot-dissolving drugs to a
    bleeding patient; a false alarm only costs a radiologist a second look. So we fix
    sensitivity high and accept the specificity that follows."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0]
    return float(thr[ok[0]])  # roc_curve sorts thresholds high -> low


def operating_point(y, p, thr):
    tn, fp, fn, tp = confusion_matrix(y, p >= thr, labels=[0, 1]).ravel()
    return {"threshold": round(thr, 4), "sensitivity": round(tp / (tp + fn), 3), "specificity": round(tn / (tn + fp), 3),
            "ppv": round(tp / max(tp + fp, 1), 3), "npv": round(tn / max(tn + fn, 1), 3),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def bootstrap_auc_ci(y, p, groups, n=1000, seed=SEED):
    """95% CI of the AUC by resampling PATIENTS (slices of one patient are not independent)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    by_g = {g: np.where(groups == g)[0] for g in uniq}
    aucs = []
    for _ in range(n):
        idx = np.concatenate([by_g[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return [round(float(np.percentile(aucs, 2.5)), 3), round(float(np.percentile(aucs, 97.5)), 3)]


# =============================================================================
# 6. Grad-CAM
# =============================================================================
def gradcam_maps(model, ds, ids, device):
    """Grad-CAM: take the last convolutional block's feature maps, weight each map by how
    much it pushes the 'hemorrhage' output up (its gradient), sum, keep positive parts.
    Result: a coarse heatmap of the regions that drove the decision."""
    model.eval()
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

    class AnyTarget:  # explain output 0 = "any hemorrhage"
        def __call__(self, out):
            return out[..., 0] if out.ndim > 0 else out

    pos = {int(j): n for n, j in enumerate(ds.idx)}
    x = torch.stack([ds[pos[int(j)]][0] for j in ids]).to(device)
    return cam(input_tensor=x, targets=[AnyTarget()] * len(ids))  # (N, 256, 256) in [0, 1]


def cam_inside_mask(cams, masks, dilate_px=8):
    """How much of the heatmap falls on the bleed. Mask is dilated a little because the
    CAM is coarse (8x8 grid upsampled). Returns per-slice: fraction of CAM energy inside
    the mask, the mask's share of the head (chance level), and whether the CAM peak is inside."""
    out = []
    k = torch.ones(1, 1, 2 * dilate_px + 1, 2 * dilate_px + 1)
    for c, m in zip(cams, masks):
        md = (F.conv2d(torch.from_numpy(m > 0).float()[None, None], k, padding=dilate_px)[0, 0] > 0).numpy()
        out.append({"cam_energy_in_mask": float(c[md].sum() / (c.sum() + 1e-8)),
                    "mask_area_fraction": float(md.mean()),
                    "peak_in_mask": bool(md.flat[int(np.argmax(c))])})
    return pd.DataFrame(out)


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--multilabel", action="store_true", help="also predict the 5 subtypes")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = RESULTS_DIR / ("task3_multilabel" if args.multilabel else "task3_binary")
    out.mkdir(parents=True, exist_ok=True)

    if not CACHE.exists():
        build_cache()
    z = np.load(CACHE)
    imgs, msks, labels, cases = z["imgs"], z["msks"], z["labels"], z["cases"]
    n_out = 6 if args.multilabel else 1
    labels = labels[:, :n_out].astype(np.float32)
    split = split_by_patient(list(cases))
    if args.quick:
        split = {k: v[:: 10] for k, v in split.items()}
        args.epochs = 2
    for k, v in split.items():
        print(f"{k}: {len(set(cases[v]))} scans, {len(v)} slices, {labels[v, 0].mean():.1%} positive")
    (out / "split.json").write_text(json.dumps({k: sorted(set(cases[v].tolist())) for k, v in split.items()}, indent=1))

    ds = {k: SliceDataset(imgs, labels, v, train=(k == "train")) for k, v in split.items()}
    dl = {k: DataLoader(ds[k], batch_size=args.batch, shuffle=(k == "train"), num_workers=6,
                        drop_last=(k == "train"), persistent_workers=True) for k in ds}

    model = make_model(n_out).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl["train"]))
    # Multi-label: "any" is the main task, so it gets the same weight as the 5 subtypes together.
    w = torch.tensor([5.0] + [1.0] * 5 if args.multilabel else [1.0], device=device)
    ckpt = out / "checkpoints" / "resnet18_best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    hist, best = [], -1
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for x, y, _ in dl["train"]:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x).float()
            loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(0) * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        pv, yv, _ = predict(model, dl["val"], device)
        vloss = F.binary_cross_entropy(torch.from_numpy(pv[:, 0]), torch.from_numpy(yv[:, 0])).item()
        vauc = roc_auc_score(yv[:, 0], pv[:, 0])
        hist.append({"epoch": ep, "train_loss": np.mean(losses), "val_loss_any": vloss, "val_auc_any": vauc,
                     "sec": time.time() - t0})
        flag = ""
        if vauc > best:
            best, flag = vauc, "  * best, saved"
            torch.save(model.state_dict(), ckpt)
        print(f"epoch {ep:2d}  train loss {hist[-1]['train_loss']:.4f}  val loss {vloss:.4f}  val AUC {vauc:.4f}"
              f"  ({hist[-1]['sec']:.0f}s){flag}", flush=True)
    hist = pd.DataFrame(hist)
    hist.to_csv(out / "training_history.csv", index=False)
    model.load_state_dict(torch.load(ckpt, map_location=device))

    # ---- threshold on validation, evaluation on test ---------------------------------------
    pv, yv, _ = predict(model, dl["val"], device)
    pt, yt, it = predict(model, dl["test"], device)
    thr95 = threshold_for_sensitivity(yv[:, 0], pv[:, 0], 0.95)
    fpr, tpr, thr = roc_curve(yv[:, 0], pv[:, 0])
    thr_youden = float(thr[np.argmax(tpr - fpr)])  # balanced point, shown for comparison only
    groups = np.array([patient_of(c) for c in cases[it]])
    summary = {
        "slices": {k: int(len(v)) for k, v in split.items()},
        "best_epoch": int(hist.epoch[hist.val_auc_any.idxmax()]),
        "test_auc": round(float(roc_auc_score(yt[:, 0], pt[:, 0])), 4),
        "test_auc_95ci_patient_bootstrap": bootstrap_auc_ci(yt[:, 0], pt[:, 0], groups),
        "operating_point_sens95_chosen_on_val": operating_point(yt[:, 0], pt[:, 0], thr95),
        "operating_point_youden_for_comparison": operating_point(yt[:, 0], pt[:, 0], thr_youden),
    }
    if args.multilabel:
        summary["test_auc_per_subtype"] = {
            s: round(float(roc_auc_score(yt[:, i + 1], pt[:, i + 1])), 3) if len(np.unique(yt[:, i + 1])) == 2 else None
            for i, s in enumerate(SUBTYPES)}
        summary["test_positive_slices_per_subtype"] = {s: int(yt[:, i + 1].sum()) for i, s in enumerate(SUBTYPES)}
    # Which subtypes does the binary decision miss? (sensitivity per subtype at the chosen threshold)
    full = z["labels"][it]
    summary["test_sensitivity_by_subtype_at_threshold"] = {
        s: round(float((pt[full[:, i + 1] == 1, 0] >= thr95).mean()), 3) for i, s in enumerate(SUBTYPES)
        if full[:, i + 1].sum() > 0}
    pd.DataFrame({"case": cases[it], "slice_index": it, "label": yt[:, 0], "prob": pt[:, 0]}).to_csv(
        out / "test_predictions.csv", index=False)

    # ---- figures ---------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw={"wspace": 0.35})
    ax[0].plot(hist.epoch, hist.train_loss, "-o", ms=3, label="training loss")
    ax[0].plot(hist.epoch, hist.val_loss_any, "-o", ms=3, label="validation loss")
    ax[0].axvline(summary["best_epoch"], color="k", ls="--", lw=1,
                  label=f"kept model: best val AUC (epoch {summary['best_epoch']})")
    ax[0].set(xlabel="epoch", ylabel="BCE", title="Training loss decreases; val loss rises later = overfitting")
    ax[0].legend()
    f, t, _ = roc_curve(yt[:, 0], pt[:, 0])
    ax[1].plot(f, t, lw=2, label=f"test AUC {summary['test_auc']:.3f}")
    for name, th, mk in (("sens >= 95% (chosen)", thr95, "o"), ("Youden (comparison)", thr_youden, "s")):
        op = operating_point(yt[:, 0], pt[:, 0], th)
        ax[1].scatter(1 - op["specificity"], op["sensitivity"], marker=mk, s=70, zorder=3,
                      label=f"{name}: sens {op['sensitivity']:.2f}, spec {op['specificity']:.2f}")
    ax[1].plot([0, 1], [0, 1], "k:", lw=1)
    ax[1].set(xlabel="1 - specificity (false positive rate)", ylabel="sensitivity", title="ROC curve (test set)")
    ax[1].legend(fontsize=8, loc="lower right")
    op = summary["operating_point_sens95_chosen_on_val"]
    cm = np.array([[op["tn"], op["fp"]], [op["fn"], op["tp"]]])
    ax[2].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[2].text(j, i, f"{['TN', 'FP', 'FN', 'TP'][2 * i + j]}\n{v}", ha="center", va="center",
                   color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["no bleed", "bleed"], yticklabels=["no bleed", "bleed"],
              xlabel="predicted", ylabel="true", title=f"Confusion matrix @ threshold {op['threshold']:.3f}")
    save(fig, out / "roc_confusion.png")

    if args.multilabel:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for i, s in enumerate(SUBTYPES):
            if summary["test_auc_per_subtype"][s] is not None:
                f, t, _ = roc_curve(yt[:, i + 1], pt[:, i + 1])
                ax.plot(f, t, label=f"{s}  AUC {summary['test_auc_per_subtype'][s]:.3f}")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(xlabel="1 - specificity", ylabel="sensitivity", title="Subtype ROC curves (test set)")
        ax.legend()
        save(fig, out / "subtype_roc.png")

    # ---- Grad-CAM --------------------------------------------------------------------------
    pred = pt[:, 0] >= thr95
    tp_ids = it[(yt[:, 0] == 1) & pred]
    cams_all = np.concatenate([gradcam_maps(model, ds["test"], tp_ids[i:i + 64], device)
                               for i in range(0, len(tp_ids), 64)])
    cam_stats = cam_inside_mask(cams_all, msks[tp_ids])
    cam_stats.insert(0, "slice_index", tp_ids)
    cam_stats.to_csv(out / "gradcam_stats.csv", index=False)
    summary["gradcam_true_positives"] = {
        "n": len(cam_stats),
        "peak_inside_bleed_pct": round(100 * cam_stats.peak_in_mask.mean(), 1),
        "mean_cam_energy_inside_bleed_pct": round(100 * cam_stats.cam_energy_in_mask.mean(), 1),
        "mean_bleed_area_pct_of_image (chance level)": round(100 * cam_stats.mask_area_fraction.mean(), 1),
    }
    # show: 6 true positives with different subtypes, 2 misses, 2 false alarms
    rng = np.random.default_rng(SEED)
    show_ids = []
    for i, s in enumerate(SUBTYPES):
        cand = [j for j in tp_ids if z["labels"][j, i + 1] == 1 and j not in show_ids]
        if cand:
            show_ids.append(int(rng.choice(cand)))
    show_ids = show_ids[:6]
    fn_ids = it[(yt[:, 0] == 1) & ~pred]
    fp_ids = it[(yt[:, 0] == 0) & pred]
    rows = [(j, "TP") for j in show_ids] + [(int(j), "missed (FN)") for j in rng.choice(fn_ids, min(2, len(fn_ids)), replace=False)] \
        + [(int(j), "false alarm (FP)") for j in rng.choice(fp_ids, min(2, len(fp_ids)), replace=False)]
    cams = gradcam_maps(model, ds["test"], np.array([j for j, _ in rows]), device)
    prob_of = dict(zip(it.tolist(), pt[:, 0].tolist()))
    fig, ax = plt.subplots(2, len(rows), figsize=(2.6 * len(rows), 5.6))
    for c, ((j, kind), cm_) in enumerate(zip(rows, cams)):
        brain = imgs[j, 0] / 255.0
        subs = ",".join(s for i, s in enumerate(SUBTYPES) if z["labels"][j, i + 1]) or "none"
        overlay(ax[0, c], brain, msks[j], title=f"{kind}\n{subs} | p={prob_of[j]:.2f}", contour=True)
        show(ax[1, c], brain)
        ax[1, c].imshow(cm_, cmap="jet", alpha=0.4)
        ax[1, c].contour(msks[j] > 0, levels=[0.5], colors="white", linewidths=0.7)
    fig.suptitle("Grad-CAM (bottom) vs annotated bleed (outline). Top: brain window with mask outline", y=1.0)
    save(fig, out / "gradcam_examples.png")

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
