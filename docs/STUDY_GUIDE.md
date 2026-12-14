# Study guide: concepts behind this project

A plain-language summary of the clinical and technical ideas used in this repository,
followed by questions you may be asked and short answers.

---

## 1. Clinical background

### Stroke
A stroke happens when part of the brain suddenly loses its blood supply, so brain cells
start to die within minutes ("time is brain": roughly 1.9 million neurons are lost per
minute in an untreated large-vessel stroke). There are two main types:

| | **Ischemic stroke** (~85%) | **Hemorrhagic stroke** (~15%) |
|---|---|---|
| Cause | An artery is **blocked** by a clot | A vessel **ruptures** and bleeds |
| Acute treatment | Open the artery: **thrombolysis** (IV alteplase / tenecteplase) and/or **endovascular thrombectomy** (EVT, a catheter pulls the clot out) | Control blood pressure, reverse anticoagulants, sometimes surgery |
| Key danger | Delay → infarct grows | Giving clot-dissolving drugs makes bleeding worse |

Because the two need opposite treatments, **the first imaging step in every suspected stroke
is a non-contrast CT to exclude hemorrhage**. That is the clinical motivation for Task 3.

### Core, penumbra, and why imaging matters
* **Infarct core**: tissue already irreversibly damaged.
* **Penumbra**: tissue at risk but still salvageable if blood flow returns.
* Treatment decisions (especially EVT) use imaging: how big the core is, where the
  occlusion is, how good the collateral circulation is.
* **ASPECTS** (Alberta Stroke Program Early CT Score, developed in Calgary): a 10-point
  CT score of early ischemic change in the middle cerebral artery territory; 10 = normal,
  each affected region subtracts 1. Low ASPECTS = large core.
* Calgary (Dr. Menon's group, Calgary Stroke Program) has led landmark trials such as
  **ESCAPE** (thrombectomy, 2015) and **AcT** (tenecteplase vs alteplase, 2022), and
  multiphase CT angiography for collateral assessment. Worth reading the abstracts.

### Intracranial hemorrhage subtypes (BHSD labels)
| Label | Subtype | Where | Typical look on CT |
|---|---|---|---|
| 1 | **EDH** epidural | Between skull and dura | Lens-shaped (biconvex), against the skull; often arterial, after skull fracture |
| 2 | **IPH** intraparenchymal | Inside the brain tissue | Round/irregular blob in the brain; hypertension, amyloid angiopathy |
| 3 | **IVH** intraventricular | Inside the ventricles (CSF spaces) | Blood filling/layering in the ventricles |
| 4 | **SAH** subarachnoid | In the sulci and cisterns around the brain | Thin bright lines following the brain's folds; aneurysm rupture, trauma |
| 5 | **SDH** subdural | Between dura and arachnoid | Crescent along the brain surface, can cross suture lines; tearing of bridging veins |

Our Task 1 "distance to skull" check reproduces this anatomy from the masks:
EDH (5.5 mm) and SDH (4.9 mm) lie against the skull, IVH (30 mm) and IPH (23 mm) lie deep.

---

## 2. Imaging background

### CT and Hounsfield units (HU)
CT measures how much each tissue absorbs X-rays, on a calibrated scale:
air −1000, fat ≈ −100, water 0, CSF 0–15, brain 20–45 (white matter lower than grey),
**fresh blood 50–80** (dense because of packed red cells/protein), bone > 700.
Because the scale is physical and the same on every scanner, **fixed windows** work.

**Windowing**: a display trick. Choose a level (centre) and width; values below the window
become black, above it white, and the window is stretched over the grey range.
* Brain window **WL 40 / WW 80** → 0..80 HU: brain, CSF and blood use all grey levels,
  so blood (brighter than brain) stands out. Our data: blood 38–57 HU vs brain 31 HU on average.
* Subdural window (80/200): wider, separates a thin bleed from the adjacent bright skull.
* Bone window (e.g. 600/2800): for fractures.

### MRI sequences in ISLES
* **DWI** (diffusion-weighted imaging): measures how freely water molecules move. In acute
  ischemia, cells swell (cytotoxic edema) and water movement is restricted → **bright on DWI**
  within minutes. Most sensitive sequence for acute infarct.
* **ADC** (apparent diffusion coefficient): a map calculated from DWI scans. Restricted
  diffusion → **dark on ADC**. Bright DWI + dark ADC = true restriction. Bright DWI with
  normal ADC = "T2 shine-through" (not acute). That is why the model gets both.
* **FLAIR**: T2-weighted with CSF suppressed. Becomes bright a few hours after onset;
  the DWI–FLAIR mismatch helps estimate onset time in wake-up strokes. In ISLES 2022 it is
  not registered to the DWI space, so we did not use it.
* MRI intensities have **no absolute unit** → each scan is normalised (z-score).

### NIfTI and the affine
Medical volumes are stored as NIfTI: a 3D array + header. The **affine** maps voxel
indices (i, j, k) to millimetre positions in the scanner. Two volumes are voxel-aligned
when they have the same shape **and** affine. **Voxel spacing** (e.g. 2×2×2 mm) is needed
to convert voxel counts into volumes (mL = voxels × voxel volume in mm³ / 1000).

---

## 3. Machine-learning concepts used

| Concept | Plain meaning | Where |
|---|---|---|
| **Segmentation** | Label every pixel (lesion or not) | Task 2 |
| **Classification** | One label per image (bleed or not) | Task 3 |
| **U-Net** | Encoder shrinks the image to understand context, decoder enlarges it back; skip connections pass fine detail across | Task 2 |
| **ResNet-18** | 18-layer CNN with "residual" shortcuts that make deep nets trainable | Task 3 |
| **Transfer learning** | Start from weights trained on ImageNet; edges/textures transfer to CT | Task 3 |
| **Class imbalance** | Lesion is ~0.3% of voxels; most slices have no lesion | Tasks 1–3 |
| **Dice loss** | Optimises overlap directly, insensitive to the huge background | Task 2 |
| **BCE** | Binary cross-entropy: penalises confident wrong per-pixel/per-image predictions | Tasks 2–3 |
| **Patient-level split** | All slices of one patient stay in one set; otherwise near-identical slices leak from train to test | Tasks 2–3 |
| **Validation set** | Used to pick the best epoch, post-processing, and threshold; test set touched once | Tasks 2–3 |
| **Augmentation** | Random flips/rotations/intensity changes so the model generalises | Tasks 2–3 |
| **Grad-CAM** | Heatmap of which regions increased the "bleed" score, from gradients of the last conv layer | Task 3 |

### Metrics
* **Dice** = 2|P∩G| / (|P|+|G|). 0 = no overlap, 1 = perfect. Dominated by large lesions.
* **Lesion-wise F1**: count lesions found / missed / false alarms (connected components).
  Rewards detecting small lesions that Dice barely notices.
* **Absolute volume difference (mL)**: clinically meaningful because infarct volume enters
  treatment decisions.
* **Sensitivity** (recall) = TP/(TP+FN): of the real bleeds, how many did we catch?
* **Specificity** = TN/(TN+FP): of the normal slices, how many did we correctly clear?
* **ROC curve / AUC**: sensitivity vs false-positive rate across all thresholds; AUC = the
  probability a random positive slice gets a higher score than a random negative one.
  Threshold-independent.
* **PPV / NPV**: of the flagged slices, how many truly bleed; of the cleared, how many are truly clear.

---

## 4. Likely questions and short answers

**What is a stroke? Ischemic vs hemorrhagic?** See section 1. Blocked vessel vs ruptured vessel;
opposite treatments, so hemorrhage must be excluded first, with non-contrast CT.

**Why both DWI and ADC?** DWI is bright in acute infarct but also in T2 shine-through;
ADC confirms true diffusion restriction (dark). Together they are more specific.

**Why WL 40 / WW 80?** Covers 0–80 HU where brain (20–45), CSF (0–15) and acute blood (50–80) lie,
spreading them over all grey levels; everything else (bone, air) is irrelevant for the bleed.

**Why z-score MRI but not CT?** CT is in physical HU (same on every scanner); MRI intensities
are arbitrary and scanner-dependent, so each scan is put on a common scale.

**Why split by patient?** Neighbouring slices of one brain are almost identical; if they are in
both train and test, the test score measures memory, not generalisation.

**Why 2D and not 3D?** Fast, simple, and enough to show the pipeline works; BHSD slices are
~5 mm thick so 3D context is coarse anyway. Cost: loses through-plane context, which hurts small
lesions spanning few slices. With more time: 3D U-Net or nnU-Net.

**Why Dice + BCE loss?** Only ~0.3% of voxels are lesion; BCE alone is satisfied by predicting
"no lesion". Dice targets overlap; BCE stabilises early training.

**Why ≥95% sensitivity for the bleed classifier?** A missed hemorrhage could mean giving a
thrombolytic to a bleeding patient; a false positive only costs a second look by a radiologist.
The threshold is chosen on the validation set and then applied unchanged to the test set.

**What does Grad-CAM show, and its limits?** Where the evidence for "bleed" came from. It is
coarse (8×8 grid for ResNet-18 at 256 px) and only shows correlation, not causation; a model
can be right for the wrong reason (e.g. looking at surgical hardware), which is why we check
how often the heatmap peak lands on the annotated bleed.

**What are the limitations?** Small datasets; three ISLES sites with different scanners and
resolutions; label noise (we found an "epidural" label 43 mm from the skull); BHSD contains only
hemorrhage-positive scans so negative slices come from the same bleeding patients; 2D models;
no external validation.

**What would you do with more time?** nnU-Net/3D models, 5-fold cross-validation, external test
set (e.g. AISD, RSNA ICH), calibration, scan-level aggregation for the classifier, uncertainty
estimates, per-site analysis, and checking performance on very small lesions.
