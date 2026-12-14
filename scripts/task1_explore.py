"""Task 1 - Data handling and preprocessing.

What this script does, in order:
  ISLES 2022 (MRI)
    1. Checks every case: are DWI, ADC (and FLAIR) in the same voxel grid as the mask?
    2. Sanity-checks alignment with physics: an acute infarct should be BRIGHT on DWI
       and DARK on ADC. If the mask were shifted, this would fail.
    3. Measures lesion sizes (mL), number of separate lesions, and how few voxels are lesion.
    4. Saves example slices with the mask overlaid and a before/after normalisation plot.
  BHSD (CT)
    5. Checks CT/mask grids match, measures HU inside each hemorrhage subtype.
    6. Counts how often each subtype appears (per scan and per slice) -> class imbalance.
    7. Saves windowing comparison and one example per subtype.
Outputs go to results/task1/ (figures, CSV tables, summary.json).

Run:  python scripts/task1_explore.py
"""
import json

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

from stroke.config import BHSD_LABEL_NAMES, BHSD_LABELS, RESULTS_DIR, SEED
from stroke.data import (axial, bhsd_cases, bhsd_paths, isles_cases, isles_paths, load_bhsd_case,
                         load_isles_case)
from stroke.preprocess import CT_WINDOWS, normalize_mri, window_ct
from stroke.viz import SUBTYPE_COLORS, overlay, overlay_multiclass, plt, save, show

OUT = RESULTS_DIR / "task1"
rng = np.random.default_rng(SEED)
CONN26 = np.ones((3, 3, 3))  # voxels touching by face, edge or corner count as one lesion


def grids_match(a, b):
    """Same shape AND same affine (position/orientation in the scanner) -> voxel i,j,k is the same point."""
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-3)


# =============================================================================
# ISLES 2022
# =============================================================================
def analyse_isles():
    cases = isles_cases()
    rows, comp_ml, norm_samples = [], [], []
    hist_cases = set(cases[:: max(1, len(cases) // 6)][:6])  # 6 spread-out cases for the histogram figure

    for case in tqdm(cases, desc="ISLES"):
        hdr = {k: nib.load(str(v)) for k, v in isles_paths(case).items()}
        d = load_isles_case(case)
        m, vox_ml = d["mask"], np.prod(d["spacing"]) / 1000.0  # mm^3 -> mL

        labels, n_les = ndimage.label(m, structure=CONN26)
        sizes = ndimage.sum(m, labels, range(1, n_les + 1)) * vox_ml if n_les else []
        comp_ml.extend(sizes)

        dwi_n, fg = normalize_mri(d["dwi"])
        adc_n, _ = normalize_mri(d["adc"], fg)
        row = {
            "case": case,
            "shape": "x".join(map(str, m.shape)),
            "spacing_mm": "x".join(f"{s:.2f}" for s in d["spacing"]),
            "dwi_grid_ok": grids_match(hdr["dwi"], hdr["mask"]),
            "adc_grid_ok": grids_match(hdr["adc"], hdr["mask"]),
            "flair_grid_ok": grids_match(hdr["flair"], hdr["mask"]),
            "lesion_ml": float(m.sum() * vox_ml),
            "n_lesions": int(n_les),
            "largest_lesion_ml": float(max(sizes)) if n_les else 0.0,
            "lesion_voxel_fraction": float(m.mean()),
            "slices": int(m.shape[2]),
            "slices_with_lesion": int((m.sum(axis=(0, 1)) > 0).sum()),
        }
        if m.any():
            healthy = fg & (m == 0)
            # Physics check of alignment (in z-score units after normalisation)
            row["dwi_lesion_vs_healthy"] = float(dwi_n[m > 0].mean() - dwi_n[healthy].mean())
            row["adc_lesion_vs_healthy"] = float(adc_n[m > 0].mean() - adc_n[healthy].mean())
        rows.append(row)

        if case in hist_cases:
            idx = rng.choice(fg.sum(), size=min(20000, fg.sum()), replace=False)
            norm_samples.append((case, d["dwi"][fg][idx], dwi_n[fg][idx]))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "isles_cases.csv", index=False)
    pd.Series(comp_ml, name="lesion_ml").to_csv(OUT / "isles_individual_lesions.csv", index=False)

    figure_isles_examples(df)
    figure_isles_normalisation(norm_samples)
    figure_isles_sizes(df, np.array(comp_ml))

    pos = df[df.lesion_ml > 0]
    return {
        "n_cases": len(df),
        "cases_without_lesion": int((df.lesion_ml == 0).sum()),
        "dwi_adc_mask_same_grid": f"{int((df.dwi_grid_ok & df.adc_grid_ok).sum())}/{len(df)}",
        "flair_same_grid_as_mask": f"{int(df.flair_grid_ok.sum())}/{len(df)}",
        "lesion_brighter_on_dwi": f"{int((pos.dwi_lesion_vs_healthy > 0).sum())}/{len(pos)}",
        "lesion_darker_on_adc": f"{int((pos.adc_lesion_vs_healthy < 0).sum())}/{len(pos)}",
        "lesion_ml_median": round(float(pos.lesion_ml.median()), 2),
        "lesion_ml_iqr": [round(float(pos.lesion_ml.quantile(q)), 2) for q in (0.25, 0.75)],
        "lesion_ml_min_max": [round(float(pos.lesion_ml.min()), 3), round(float(pos.lesion_ml.max()), 1)],
        "cases_under_5ml": f"{int((pos.lesion_ml < 5).sum())}/{len(pos)}",
        "lesions_per_patient_median": float(pos.n_lesions.median()),
        "lesions_per_patient_max": int(pos.n_lesions.max()),
        "individual_lesions_total": len(comp_ml),
        "individual_lesions_under_1ml": f"{int((np.array(comp_ml) < 1).sum())}/{len(comp_ml)}",
        "lesion_voxel_fraction_mean_pct": round(100 * float(df.lesion_voxel_fraction.mean()), 3),
        "slices_with_lesion_pct": round(100 * df.slices_with_lesion.sum() / df.slices.sum(), 1),
    }


def figure_isles_examples(df):
    """4 patients from small to large lesion: DWI, ADC, and both with the mask."""
    pos = df[df.lesion_ml > 0].sort_values("lesion_ml")
    picks = [pos.iloc[int(q * (len(pos) - 1))] for q in (0.15, 0.45, 0.75, 0.97)]
    fig, axes = plt.subplots(len(picks), 4, figsize=(10, 2.7 * len(picks)))
    for r, row in enumerate(picks):
        d = load_isles_case(row.case)
        dwi, fg = normalize_mri(d["dwi"])
        adc, _ = normalize_mri(d["adc"], fg)
        dwi[~fg], adc[~fg] = -2, -2  # display only: draw background black
        k = int(np.argmax(d["mask"].sum(axis=(0, 1))))  # slice with the most lesion
        m = axial(d["mask"], k)
        lab = f"{row.case.replace('sub-strokecase', 'case ')} | {row.lesion_ml:.1f} mL | slice {k}"
        show(axes[r, 0], axial(dwi, k), f"DWI\n{lab}", vmin=-2, vmax=4)
        show(axes[r, 1], axial(adc, k), "ADC", vmin=-2, vmax=3)
        overlay(axes[r, 2], axial(dwi, k), m, title="DWI + lesion mask", vmin=-2, vmax=4)
        overlay(axes[r, 3], axial(adc, k), m, title="ADC + mask outline", contour=True, vmin=-2, vmax=3)
    fig.suptitle("ISLES 2022: lesion is bright on DWI and dark on ADC (mask aligned)", y=1.0)
    save(fig, OUT / "isles_examples.png")


def figure_isles_normalisation(samples):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for case, raw, norm in samples:
        lbl = case.replace("sub-strokecase", "case ")
        ax[0].hist(raw, bins=100, histtype="step", density=True, label=lbl)
        ax[1].hist(norm, bins=100, histtype="step", density=True, label=lbl)
    ax[0].set(title="DWI before: each scan on its own scale", xlabel="raw intensity (arbitrary units)")
    ax[1].set(title="DWI after z-score (inside head)", xlabel="z-score", xlim=(-3, 6))
    ax[1].legend(fontsize=7)
    save(fig, OUT / "isles_normalisation.png")


def figure_isles_sizes(df, comp_ml):
    pos = df[df.lesion_ml > 0]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    bins = np.logspace(np.log10(max(pos.lesion_ml.min(), 1e-3)), np.log10(pos.lesion_ml.max()), 30)
    ax[0].hist(pos.lesion_ml, bins=bins, color="#4363d8")
    ax[0].set(xscale="log", title="Total lesion volume per patient", xlabel="mL (log scale)", ylabel="patients")
    ax[0].axvline(pos.lesion_ml.median(), color="k", ls="--", lw=1, label=f"median {pos.lesion_ml.median():.1f} mL")
    ax[0].legend()
    bins = np.logspace(np.log10(max(comp_ml.min(), 1e-3)), np.log10(comp_ml.max()), 30)
    ax[1].hist(comp_ml, bins=bins, color="#f58231")
    ax[1].set(xscale="log", title="Size of each separate lesion", xlabel="mL (log scale)", ylabel="lesions")
    counts = pos.n_lesions.clip(upper=15).value_counts().sort_index()
    ax[2].bar(counts.index.astype(str).str.replace("15", "15+"), counts.values, color="#3cb44b")
    ax[2].set(title="Separate lesions per patient", xlabel="number of lesions", ylabel="patients")
    save(fig, OUT / "isles_lesion_sizes.png")


# =============================================================================
# BHSD
# =============================================================================
def analyse_bhsd():
    cases = bhsd_cases()
    rows, slice_rows = [], []
    for case in tqdm(cases, desc="BHSD"):
        hdr = {k: nib.load(str(v)) for k, v in bhsd_paths(case).items()}
        d = load_bhsd_case(case)
        ct, m = d["ct"], d["mask"]
        vox_ml = np.prod(d["spacing"]) / 1000.0
        brain = (ct > 15) & (ct < 45) & (m == 0)  # rough "normal brain" HU range for comparison
        row = {
            "case": case,
            "shape": "x".join(map(str, ct.shape)),
            "spacing_mm": "x".join(f"{s:.2f}" for s in d["spacing"]),
            "grid_ok": grids_match(hdr["ct"], hdr["mask"]),
            "hu_min": float(ct.min()),
            "hu_max": float(ct.max()),
            "slices": int(ct.shape[2]),
            "slices_positive": int((m.reshape(-1, m.shape[2]) > 0).any(0).sum()),
            "hemorrhage_ml": float((m > 0).sum() * vox_ml),
            "brain_mean_hu": float(ct[brain].mean()) if brain.any() else np.nan,
        }
        for v, name in BHSD_LABELS.items():
            mv = m == v
            row[f"{name}_ml"] = float(mv.sum() * vox_ml)
            row[f"{name}_mean_hu"] = float(ct[mv].mean()) if mv.any() else np.nan
        rows.append(row)

        px = d["spacing"][0]
        for k in range(m.shape[2]):
            mk = m[:, :, k]
            sr = {"case": case, "slice": k, "hemorrhage": int(mk.any())}
            # Anatomical label check: distance (mm, in-plane) from each voxel to the nearest
            # skull bone (HU > 300). Epidural/subdural blood lies against the skull,
            # intraventricular/intraparenchymal blood lies deep. Wrong labels would break this.
            bone_dist = ndimage.distance_transform_edt(ct[:, :, k] < 300) * px if mk.any() else None
            for v, name in BHSD_LABELS.items():
                sel = mk == v
                sr[name] = int(sel.any())
                sr[f"{name}_area_px"] = int(sel.sum())
                sr[f"{name}_bone_mm"] = float(np.median(bone_dist[sel])) if sel.any() else np.nan
            slice_rows.append(sr)

    df, sl = pd.DataFrame(rows), pd.DataFrame(slice_rows)
    df.to_csv(OUT / "bhsd_cases.csv", index=False)
    sl.to_csv(OUT / "bhsd_slices.csv", index=False)  # reused as slice-level labels in Task 3

    figure_bhsd_windowing(df)
    figure_bhsd_subtypes(sl)
    figure_bhsd_balance(df, sl)
    figure_bhsd_label_check(sl)

    names = list(BHSD_LABELS.values())
    return {
        "n_cases": len(df),
        "ct_mask_same_grid": f"{int(df.grid_ok.sum())}/{len(df)}",
        "slice_thickness_mm_range": [float(df.spacing_mm.str.split("x").str[2].astype(float).min()),
                                     float(df.spacing_mm.str.split("x").str[2].astype(float).max())],
        "cases_without_hemorrhage": int((df.hemorrhage_ml == 0).sum()),
        "slices_total": len(sl),
        "slices_positive": int(sl.hemorrhage.sum()),
        "slices_positive_pct": round(100 * sl.hemorrhage.mean(), 1),
        "scans_containing_subtype": {n: int((df[f"{n}_ml"] > 0).sum()) for n in names},
        "slices_containing_subtype": {n: int(sl[n].sum()) for n in names},
        "subtype_median_ml_when_present": {n: round(float(df.loc[df[f"{n}_ml"] > 0, f"{n}_ml"].median()), 2)
                                           for n in names},
        "mean_hu_inside_subtype": {n: round(float(df[f"{n}_mean_hu"].mean()), 1) for n in names},
        "mean_hu_normal_brain": round(float(df.brain_mean_hu.mean()), 1),
        "slices_with_more_than_one_subtype": int((sl[names].sum(1) > 1).sum()),
        "median_distance_to_skull_mm": {n: round(float(sl[f"{n}_bone_mm"].median()), 1) for n in names},
    }


def figure_bhsd_windowing(df):
    """Same slice under different windows + where the windows sit on the HU histogram."""
    case = df.sort_values("hemorrhage_ml").iloc[int(0.85 * len(df))].case
    d = load_bhsd_case(case)
    k = int(np.argmax((d["mask"] > 0).sum(axis=(0, 1))))
    hu, m = axial(d["ct"], k), axial(d["mask"], k)
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.8))
    show(ax[0], hu, "Full range (no window)", vmin=hu.min(), vmax=hu.max())
    for a, name in zip(ax[1:4], CT_WINDOWS):
        L, W = CT_WINDOWS[name]
        show(a, window_ct(hu, L, W), f"{name} window  WL {L} / WW {W}")
    vals = d["ct"][(d["ct"] > -200) & (d["ct"] < 300)]
    ax[4].hist(vals, bins=250, color="grey", density=True, label="all voxels")
    ax[4].hist(d["ct"][d["mask"] > 0], bins=80, color="#e6194b", alpha=0.7, density=True, label="hemorrhage")
    ax[4].axvspan(0, 80, color="#4363d8", alpha=0.15, label="brain window 0..80 HU")
    ax[4].set(xlim=(-200, 300), xlabel="HU", title="Where the window sits", yticks=[])
    ax[4].legend(fontsize=7)
    fig.suptitle(f"BHSD {case}, slice {k}: brain window makes blood (bright) stand out from brain")
    save(fig, OUT / "bhsd_windowing.png")


def figure_bhsd_subtypes(sl):
    """For each subtype a TYPICAL example: among the 20 slices where it is largest, the one
    whose distance to the skull is closest to that subtype's median (avoids odd outliers)."""
    fig, ax = plt.subplots(2, 5, figsize=(17, 7.2))
    for c, (v, name) in enumerate(BHSD_LABELS.items()):
        cand = sl[sl[name] == 1].nlargest(20, f"{name}_area_px")
        if cand.empty:
            ax[0, c].set_axis_off(); ax[1, c].set_axis_off()
            continue
        typical = sl[f"{name}_bone_mm"].median()
        r = cand.loc[(cand[f"{name}_bone_mm"] - typical).abs().idxmin()]
        d = load_bhsd_case(r.case)
        img = window_ct(axial(d["ct"], int(r.slice)))
        lab = axial(d["mask"], int(r.slice))
        show(ax[0, c], img, f"{name} - {BHSD_LABEL_NAMES[name]}")
        overlay_multiclass(ax[1, c], img, lab, title="mask (colour = subtype)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SUBTYPE_COLORS[v]) for v in BHSD_LABELS]
    fig.legend(handles, list(BHSD_LABELS.values()), loc="lower center", ncol=5)
    fig.suptitle("BHSD: one example per hemorrhage subtype (brain window)")
    save(fig, OUT / "bhsd_subtype_examples.png")


def figure_bhsd_balance(df, sl):
    names = list(BHSD_LABELS.values())
    cols = [SUBTYPE_COLORS[v] for v in BHSD_LABELS]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    scans = [(df[f"{n}_ml"] > 0).sum() for n in names]
    ax[0].bar(names, scans, color=cols)
    ax[0].set(title=f"Scans containing each subtype (of {len(df)})", ylabel="scans")
    slices = [sl[n].sum() for n in names]
    ax[1].bar(names, slices, color=cols)
    ax[1].set(title="Slices containing each subtype", ylabel="slices")
    for a, vals in ((ax[0], scans), (ax[1], slices)):
        for i, v in enumerate(vals):
            a.text(i, v, str(int(v)), ha="center", va="bottom", fontsize=8)
    pos, neg = int(sl.hemorrhage.sum()), int((sl.hemorrhage == 0).sum())
    ax[2].bar(["no hemorrhage", "hemorrhage"], [neg, pos], color=["#999999", "#e6194b"])
    ax[2].set(title=f"Slice-level labels (Task 3): {100 * pos / len(sl):.0f}% positive", ylabel="slices")
    save(fig, OUT / "bhsd_class_balance.png")


def figure_bhsd_label_check(sl):
    """Left: distance to skull per subtype (anatomy check of the label map).
    Right: the most atypical epidural label (far from bone), an example of label noise."""
    names = list(BHSD_LABELS.values())
    fig = plt.figure(figsize=(13, 4.2))
    ax0 = fig.add_subplot(1, 3, (1, 2))
    data = [sl[f"{n}_bone_mm"].dropna() for n in names]
    bp = ax0.boxplot(data, tick_labels=names, showfliers=False, patch_artist=True)
    for patch, v in zip(bp["boxes"], BHSD_LABELS):
        patch.set_facecolor(SUBTYPE_COLORS[v]); patch.set_alpha(0.6)
    ax0.set(ylabel="median distance to skull (mm)",
            title="Label sanity check: EDH/SDH lie against the skull, IPH/IVH lie deep")
    edh = sl[(sl.EDH == 1) & (sl.EDH_area_px > 200)]
    ax1 = fig.add_subplot(1, 3, 3)
    if not edh.empty:
        r = edh.loc[edh.EDH_bone_mm.idxmax()]
        d = load_bhsd_case(r.case)
        overlay_multiclass(ax1, window_ct(axial(d["ct"], int(r.slice))), axial(d["mask"], int(r.slice)),
                           title=f"Atypical 'EDH' label, {r.EDH_bone_mm:.0f} mm from skull\n(possible label noise)")
    save(fig, OUT / "bhsd_label_check.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"isles": analyse_isles(), "bhsd": analyse_bhsd()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
