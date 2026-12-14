# Stroke Imaging Assessment: Write-up

*Mahsa Anvarian · December 2026 · code: <https://github.com/mahsawz/stroke-imaging-assessment>*

## 1. Methods and the reasons behind them

**Data and preprocessing (Task 1).** I used ISLES 2022 (250 MRI cases, three centres) and the
labelled BHSD set (192 non-contrast CTs, 191 patients).

**CT** is in Hounsfield units, which are the same on every scanner, so I used fixed windows.
The **brain window (WL 40 / WW 80 → 0–80 HU)** spreads brain (≈31 HU on average in our data)
and acute blood (38–57 HU per subtype) over the whole grey range, and clips bone and air.
For the classifier I stacked three windows as channels:
* brain (40/80);
* subdural (80/200), to separate thin bleeds from the bright skull;
* soft tissue (40/380).

This copies how radiologists switch between windows, and it gives the 3-channel input that
ImageNet-pretrained networks expect.

**MRI** intensities have no physical unit, so each DWI/ADC volume was **z-scored inside an Otsu
head mask** after clipping the 0.5/99.5 percentiles.

**Alignment** was checked two ways:
* **Geometry.** Image and mask must have the same shape and affine. This held for 250/250 ISLES
  DWI/ADC. FLAIR matched in 0/250 because it is not registered in ISLES 2022, so I did not use it.
  It held for 188/192 BHSD CTs; the other 4 differ only in how the header stores the gantry tilt.
* **Physics.** Lesions should be brighter on DWI and darker on ADC than healthy tissue. This held
  in 246/247 cases with a lesion.

I also checked the BHSD label map anatomically. Epidural and subdural labels lie about 5 mm from
the skull, while intraventricular and intraparenchymal labels lie 23–30 mm deep.

**Class imbalance** is severe:
* Lesions make up 0.33% of ISLES voxels. The median lesion volume is 7.2 mL (range 0.04–482),
  and 2055 of 2349 individual lesions are under 1 mL.
* In BHSD, 37% of slices contain blood. Subtypes are unequal: epidural bleeds appear in only
  23 of 192 scans, and 887 slices contain more than one subtype.

**Segmentation (Task 2).** I used a **2D U-Net** (7.8 M parameters) with DWI and ADC as two input
channels. I wrote it in plain PyTorch, so every part can be explained. DWI shows the acute lesion,
and ADC confirms true diffusion restriction (as opposed to T2 shine-through).
* **Resampling.** Slices were resampled to 2 mm pixels and padded to 128×128, so one pixel covers
  the same anatomy at every site.
* **Split.** Patients were split 70/15/15 (175/38/37). Neighbouring slices of one brain are almost
  identical, so a slice-level split would leak training data into the test set.
* **Loss.** I used **BCE + soft Dice**. Dice is not affected by the 99.7% background; BCE keeps
  early training stable.
* **Sampling and augmentation.** Lesion slices were oversampled to half of each batch. Augmentation
  was mild: left–right flip, ±15° rotation, ±10% zoom and intensity jitter.
* **Model and post-processing choices.** All were made on the **validation** patients: the best
  epoch, and the minimum component size (3 voxels, chosen for lesion-wise F1).
* **Evaluation.** Metrics were computed once on the test patients, in each scan's original voxel
  grid.

**Classification (Task 3).** I used an ImageNet-pretrained **ResNet-18** on 256×256 slices.
Pretraining matters because only about 135 training scans are available. The split is again by
patient: one patient had two scans, and both stayed in the same set.
* **Early stopping.** The kept model is the epoch with the best validation AUC.
* **Clinical threshold.** I fixed the threshold on the validation set as the highest one that
  still gives **≥95% sensitivity**. A missed hemorrhage could lead to thrombolysis in a bleeding
  patient, while a false positive only costs a second read. I report the Youden (balanced)
  threshold for comparison only.
* **Uncertainty.** The AUC 95% CI comes from bootstrapping **patients**, because slices of one
  patient are not independent.
* **Extension.** The same network with 6 sigmoid outputs: any bleed plus the 5 subtypes. It is
  multi-label because slices can contain several subtypes at once.

## 2. Results (held-out test sets)

| Task 2 – segmentation (37 patients) | mean ± SD | median |
|---|---|---|
| Dice | 0.736 ± 0.21 | 0.836 |
| Lesion-wise F1 | 0.651 ± 0.22 | 0.667 |
| Absolute volume difference | 13.6 ± 48.6 mL | 1.2 mL |

Dice was 0.80 for patients with ≥5 mL of lesion and 0.64 for those with <5 mL. Of 388 test
lesions, 170 were found, 218 were missed (mostly tiny ones) and there were 56 false alarms.
Training loss decreased steadily from 1.55 to 0.14 (`results/task2/training_curves.png`).

| Task 3 – classification (28 scans, 942 slices) | value |
|---|---|
| AUC (95% CI) | **0.920** (0.894–0.941) |
| Sensitivity / specificity at chosen threshold | **0.962 / 0.599** (13 missed bleeds, 242 false alarms) |
| PPV / NPV | 0.573 / 0.965 |
| Youden threshold, for comparison | 0.754 / 0.891 |
| Multi-label subtype AUC | IVH 0.955, IPH 0.933, SAH 0.860, EDH 0.764, SDH 0.744 |

## 3. Failure analysis

**Segmentation** (`results/task2/test_failure_cases.png`). The three worst cases fail in three
different ways:
* **Domain shift (case 0137, Dice 0.15).** This is the *only* scan in the whole dataset acquired
  at 1.35×1.35×4.4 mm, so the model never saw this protocol. It produced large false positives on
  a slice with no lesion.
* **Many tiny emboli (case 0007, F1 0.20).** Seven small lesions were missed. There was also a false-alarm
  region in the posterior (occipital) area.
* **Large heterogeneous infarct (case 0140, 141 mL true vs 28 mL predicted).** Most of the infarct
  is only mildly bright on DWI, consistent with an older or evolving lesion. A 2D slice-wise model
  using DWI and ADC alone under-segments it.

**Classification.**
* **Missed bleeds.** The 13 missed slices hold small bleeds: median 127 pixels, against 961 for
  detected bleeds. Ten of the 13 lie in the lowest 30% of the head, near the skull base, where bone
  and beam-hardening artefacts dominate. Seven involve thin subarachnoid blood.
* **Grad-CAM** (`gradcam_examples.png`). The heatmap peak falls inside the dilated bleed mask in
  41% of true positives, against a chance level of 4% (the bleed's share of the image). So the model
  does attend to the bleed, but it often also uses wider context, and some false positives (p = 0.91
  on a clean slice) have diffuse maps. One reason: **BHSD contains only patients with a bleed**, so
  every "negative" slice comes from a bleeding brain. Swelling, midline shift or blood just outside
  the annotated slices can make such negatives look positive.
* **Overfitting.** Validation loss was lowest at epoch 3 and rose afterwards while training loss
  kept falling. Early stopping handled this, but it also shows the dataset is small.

## 4. Limitations

* **Small, selected datasets.** 250 and 192 cases, and no truly negative CT scans, so specificity
  is measured on slices from patients who do have a bleed.
* **Scanner and site differences.** These are visible directly in the worst segmentation case.
  There is no external validation set.
* **Label noise.** For example, a BHSD "epidural" label lies 43 mm from the skull. On 5 mm slices,
  partial-volume effects blur whether a boundary slice counts as positive.
* **2D models.** They ignore through-plane context, which hurts small lesions that span one or two
  slices.
* **Single training run.** One seed and one split, so there are no confidence intervals across
  folds for Task 2.

## 5. With more time

* **Segmentation.** Use **nnU-Net or a 3D/2.5D U-Net**, with 5-fold cross-validation and an
  ensemble. Report performance by site and by lesion size.
* **Classification.** Use **2.5D input** (neighbouring slices as channels), scan-level aggregation,
  and probability calibration.
* **External testing.** Test on RSNA ICH or AISD and on local Calgary data; add domain-robust
  augmentation or harmonisation.
* **Explainability.** Use finer-grained maps (layer3 Grad-CAM, or a segmentation head that
  localises the bleed directly) and a review with a neuroradiologist.
* **Clinical alignment.** Report results in the terms clinicians use: infarct volume thresholds
  for treatment selection, and time-to-flag for a hemorrhage triage tool.
