# Stroke Imaging Assessment: Lesion Segmentation and Hemorrhage Classification

**Mahsa Anvarian** · Master's student in Computer Science · December 2026

Code: <https://github.com/mahsawz/stroke-imaging-assessment>

## Summary

This report describes what I did for each task of the assessment and why I made each choice.

| Task | What I did | Main result on held-out patients |
|---|---|---|
| 1. Data handling | Checked, normalised and explored 250 MRI cases (ISLES 2022) and 192 CT scans (BHSD) | Masks align with the images; lesions are small and rare |
| 2. Segmentation | Trained a 2D U-Net on DWI and ADC to outline ischemic lesions | Mean Dice 0.736 (median 0.836), lesion-wise F1 0.651 |
| 3. Classification | Trained a ResNet-18 to detect hemorrhage on CT slices, with a subtype extension | AUC 0.920 (95% CI 0.894–0.941); sensitivity 96.2%, specificity 59.9% |

Both models are baselines. The segmentation model outlines most large lesions well but misses many tiny ones. The
classifier catches most bleeds, at the cost of many false alarms. Neither has been tested on data from another hospital.

## 1. Background

A stroke happens when part of the brain loses its blood supply or is damaged by bleeding.

- **Ischemic stroke:** a clot blocks an artery. Treatment aims to reopen it, with clot-dissolving drugs (thrombolysis)
  or by removing the clot (thrombectomy).
- **Hemorrhagic stroke:** a blood vessel bleeds. Clot-dissolving drugs can make this much worse.

Imaging therefore has to answer two questions, and these match the two modelling tasks:

1. **Is there a bleed?** Non-contrast CT is fast and shows fresh blood as bright. This is Task 3.
2. **Where is the ischemic damage, and how large is it?** Diffusion MRI shows it early and clearly. This is Task 2.

## 2. Task 1: Data handling and preprocessing

### 2.1 Datasets

| | ISLES 2022 | BHSD (labelled set) |
|---|---|---|
| Scan | MRI: DWI, ADC, FLAIR | Non-contrast CT |
| Disease | Ischemic stroke | Hemorrhagic stroke |
| Size | 250 patients | 192 scans from 191 patients |
| Labels | Lesion mask (0 or 1) | Mask with five hemorrhage subtypes (1 to 5) |
| Used in | Task 2 | Task 3 |

The files are NIfTI volumes: a 3D array plus a header with the voxel size in mm and the position in the scanner (the
affine matrix). I reoriented every volume to the same axis order, so that the third axis always runs through the axial
slices.

### 2.2 Checking that images and masks are aligned

A shifted mask would teach the model the wrong thing without causing any error message, so I checked alignment in two ways.

**Geometry.** The image and mask must have the same shape and the same affine.

| Check | Result | Decision |
|---|---|---|
| DWI and ADC vs mask | 250/250 match | Use both directly |
| FLAIR vs mask | 0/250 match | Do not use FLAIR |
| CT vs mask | 188/192 match | Keep all 192 |

FLAIR would have needed registration and resampling, which can introduce errors, and the task asks for DWI and ADC. The
four CT mismatches have the same shape and differ only in the tilt stored in the header. The HU values inside their masks
were higher than in normal brain, as expected for blood, so I kept them.

**Physics.** Matching headers do not prove that a mask sits on the lesion. An acute infarct should be bright on DWI and
dark on ADC, so I compared the mean intensity inside the mask with the rest of the head. Both conditions held in
**246 of the 247** patients with a lesion. The exception has a lesion of only 0.08 mL.

![ISLES examples](../results/task1/isles_examples.png)
*Figure 1. Four patients, from small to large lesions, with the expert mask overlaid.*

### 2.3 CT windowing

CT values are in Hounsfield units (HU), a calibrated scale on which water is 0 and air is -1000. The full range covers
several thousand units, but in this dataset normal brain averages 31 HU and blood 38 to 57 HU. Without windowing, this
difference is almost invisible.

I used the **brain window (level 40, width 80)**. It clips values to 0–80 HU and rescales them to 0–1, so that fluid,
brain and acute blood share the full grey range. Because HU is calibrated, the same fixed window can be used for every scan.

For the classifier I stacked three windows as input channels:

| Window | Level / width | Range (HU) | Reason |
|---|---|---|---|
| Brain | 40 / 80 | 0 to 80 | Separates blood from brain |
| Subdural | 80 / 200 | -20 to 180 | Keeps thin blood beside the skull from blending into white bone |
| Soft tissue | 40 / 380 | -150 to 230 | Gives wider context |

This is similar to a radiologist switching between windows, and it also matches the three channels that a pretrained
network expects.

![CT windowing](../results/task1/bhsd_windowing.png)
*Figure 2. The same CT slice without a window and with the three windows.*

### 2.4 MRI normalisation

DWI has no standard unit, so the same tissue can have different values on two scanners. I normalised each scan with its
own statistics:

1. Find the head with Otsu's threshold, halved so that darker tissue is kept, and fill holes slice by slice.
2. Clip intensities to the 0.5 and 99.5 percentiles, to limit the effect of outliers.
3. Apply a z-score, `(x - mean) / std`, using head voxels only.
4. Set the background to 0.

I left the background out of the statistics because it contains a very large number of near-zero voxels, which would
distort the mean and standard deviation. ADC does have physical units, so a fixed scale would also have been possible. I
z-scored it as well to keep both channels in a similar range, at the cost of losing its absolute values.

![MRI normalisation](../results/task1/isles_normalisation.png)
*Figure 3. DWI intensities of six patients before and after normalisation.*

### 2.5 Class imbalance

**ISLES 2022**
- Lesions fill only **0.33%** of voxels on average, and 30.8% of slices contain lesion.
- The median lesion volume per patient is 7.2 mL, with a range from 0.04 to 482 mL.
- Of 2349 separate lesions, 2055 (87%) are smaller than 1 mL.
- Three patients have no lesion.

**BHSD**
- 2368 of 6404 slices (37%) contain blood.
- 887 slices contain more than one subtype.

| Subtype | EDH | IPH | IVH | SAH | SDH |
|---|---|---|---|---|---|
| Full name | Epidural | Intraparenchymal | Intraventricular | Subarachnoid | Subdural |
| Scans (of 192) | 23 | 127 | 104 | 109 | 70 |
| Slices | 181 | 888 | 713 | 976 | 765 |
| Median distance to skull (mm) | 5.5 | 23.0 | 30.1 | 13.7 | 4.9 |

The last row is a check of the labels. Epidural and subdural blood should lie against the skull, and intraparenchymal and
intraventricular blood should lie deeper, which is what I found. A few labels look unusual. For example, one "epidural"
bleed lies 43 mm from the skull, which may be label noise.

![Subtype examples](../results/task1/bhsd_subtype_examples.png)
*Figure 4. One typical example of each hemorrhage subtype.*

These findings shaped the next two tasks. The rare, tiny lesions led to the loss, sampling and metrics in Task 2, and the
overlapping subtypes led to the multi-label design in Task 3.

## 3. Task 2: Ischemic lesion segmentation

### 3.1 Method and reasons

| Choice | Reason | Cost or alternative |
|---|---|---|
| **DWI + ADC** as two channels | DWI alone can be misleading: old lesions may stay bright (T2 shine-through). Low ADC supports true restricted diffusion | FLAIR could add information, but needs registration |
| **2D U-Net**, 7.8 M parameters | Standard baseline for medical segmentation. The encoder captures context and the skip connections recover fine borders. 2D gives many training samples and needs little memory | It cannot see neighbouring slices. 3D U-Net or nnU-Net are stronger options |
| **Split by patient**, 70/15/15 | Neighbouring slices are nearly identical, so a slice-level split would leak training data into the test set | Fewer independent test cases (37) |
| **Resample to 2 mm, then pad to 128×128** | One pixel covers the same physical size in every scan. Resizing directly would scale each scan differently | Very small lesions can lose detail |
| **BCE + soft Dice loss** | BCE gives stable gradients. Dice measures overlap, so it is much less affected by the 99.7% background | Focal or Tversky loss could favour small lesions more |
| **Oversampling lesion slices** to about half of those drawn | Only about a third of the training slices contain lesion | Applied to training data only |
| **Mild augmentation**: flip, ±15° rotation, ±10% zoom, intensity changes | Reduces overfitting and imitates differences between scanners | Stronger changes could look unrealistic |

Images were resampled with bilinear interpolation and masks with nearest neighbour, because averaging category labels would
create invalid values.

**Training.** I trained for 60 epochs with AdamW, a one-cycle learning-rate schedule (maximum 0.001) and batches of 32
slices, on one NVIDIA A100 GPU of the University of Calgary ARC cluster. The whole job took about 12 minutes. The training
set had 10,137 slices from 175 patients.

**Choices made on the validation set.** I used the 38 validation patients to choose the best epoch (47, validation Dice
0.785) and the smallest predicted region to keep (3 voxels). Removing smaller specks raised validation lesion-wise F1 from
0.667 to 0.748 with almost no change in Dice.

**Prediction.** For each slice I averaged the predictions for the original and the mirrored image. I then mapped the result
back to the scan's original grid, so that the metrics are computed against the original expert mask.

![Training curves](../results/task2/training_curves.png)
*Figure 5. Training loss fell from 1.55 to 0.14. Validation Dice levelled off at about 0.78.*

### 3.2 Why these three metrics

- **Dice** measures voxel overlap, but large lesions dominate it.
- **Lesion-wise F1** counts lesions, so it shows whether small ones are found. A lesion counts as found if at least one
  predicted voxel touches it, which is a lenient rule.
- **Absolute volume difference** matters because infarct volume can inform treatment decisions. It ignores location, so it
  should not be used alone.

### 3.3 Results

| Metric (37 test patients) | Mean ± SD | Median |
|---|---|---|
| Dice | 0.736 ± 0.210 | 0.836 |
| Lesion-wise F1 | 0.651 ± 0.224 | 0.667 |
| Absolute volume difference (mL) | 13.6 ± 48.6 | 1.2 |

The medians are better than the means because a few patients went badly wrong. The two largest volume errors (278 mL in case
0023 and 113 mL in case 0140) account for most of the mean volume difference.

Dice was 0.80 in patients with at least 5 mL of lesion and 0.64 in the others. The model found **170 of 388 lesions (44%)**,
missed 218 and raised 56 false alarms. A good Dice can therefore hide many missed lesions, because tiny lesions add very
little to the voxel overlap.

![Good cases](../results/task2/test_good_cases.png)
*Figure 6. The three best test cases. Green is correctly found, red is missed and yellow is a false alarm.*

### 3.4 Failure cases

![Failure cases](../results/task2/test_failure_cases.png)
*Figure 7. The three worst test cases, each shown at the slice with the most errors.*

| Case | What went wrong | Likely reason |
|---|---|---|
| **0137** (Dice 0.15) | Large false alarms: 2.3 mL true, 15.6 mL predicted | The only scan in the dataset with 1.35×1.35×4.4 mm voxels, so the model never saw this protocol in training (domain shift) |
| **0007** (Dice 0.18) | Missed 7 of 9 lesions and marked a false region at the back of the brain | Small scattered lesions, and normal tissue that looks slightly bright on DWI |
| **0140** (Dice 0.31) | 141 mL true, only 28 mL predicted | Most of the infarct is only mildly bright on DWI, which may mean that it is older or evolving |

These reasons are my interpretation of the images. I did not test them with separate experiments.

## 4. Task 3: Hemorrhage classification

### 4.1 Method and reasons

A slice is **positive** if its mask contains any hemorrhage voxel, as the task defines.

| Choice | Reason | Cost or alternative |
|---|---|---|
| **ResNet-18 pretrained on ImageNet** | Only 135 scans are available for training. Basic features such as edges and textures transfer to CT, and a small network overfits less | Medical pretraining or a larger network might do better |
| **Three CT windows** as channels | Each shows different information, and they match the three-channel input | Neighbouring slices could be used as channels instead |
| **Resize to 256×256** and apply ImageNet normalisation | Faster training, and input on the scale the pretrained weights expect | Very thin bleeds lose some detail |
| **Split by patient** (135/29/28 scans) | Avoids leakage. The one patient with two scans stays in a single set | Small test set |
| **BCE loss without oversampling** | 37% of slices are positive, so the imbalance is mild | None needed at this ratio |
| **Keep the epoch with the best validation AUC** | The model overfits quickly. Epoch 3 was best; afterwards training loss kept falling while validation loss rose | Stronger regularisation or more data |

I trained for 15 epochs with AdamW, a maximum learning rate of 0.0003, batches of 64, and flips, small rotations and zoom as
augmentation.

### 4.2 Choosing the threshold

The model gives each slice a probability, and the threshold decides which slices are called "hemorrhage". The two possible
errors do not have the same cost:

- **A missed bleed** could lead to thrombolysis in a bleeding patient, which can be fatal.
- **A false alarm** costs a radiologist extra reading time.

I therefore chose the highest threshold that still gave **at least 95% sensitivity on the validation set**, which was 0.129.
Choosing it on the test set would have made the results look better than they are.

### 4.3 Results

The AUC on the test set (28 scans, 942 slices) was **0.920 (95% CI 0.894–0.941)**. I computed the interval by resampling
patients, because slices from one patient are not independent.

| Confusion matrix | Predicted bleed | Predicted no bleed |
|---|---|---|
| **Bleed** (338) | 325 | 13 |
| **No bleed** (604) | 242 | 362 |

| Threshold | Sensitivity | Specificity | PPV | NPV | Missed | False alarms |
|---|---|---|---|---|---|---|
| **0.129 (chosen)** | 96.2% | 59.9% | 57.3% | 96.5% | 13 | 242 |
| 0.514 (Youden, balanced) | 75.4% | 89.1% | 79.4% | 86.6% | 83 | 66 |

The low specificity follows from the threshold I chose. The balanced threshold raises fewer false alarms but misses 83 bleed
slices instead of 13. With the chosen threshold, the model could support a radiologist, for example by putting urgent
scans first. It should not make decisions alone. PPV and NPV also depend on how common bleeds are, so they would change in a
hospital where bleeds are rarer.

![ROC and confusion matrix](../results/task3_binary/roc_confusion.png)
*Figure 8. Training history, ROC curve and confusion matrix.*

**Missed bleeds.** The 13 missed slices contain small bleeds, with a median area of 127 pixels compared with 961 for detected
ones. Ten of the 13 are in the lowest 30% of the scan, near the skull base, where dense bone makes blood harder to see.

### 4.4 Does the model look at the bleed?

I used Grad-CAM, which highlights the image regions that increased the hemorrhage score. A model can be right for the wrong
reason, such as a scanner artefact, so accuracy alone is not enough.

In the correctly detected slices, the hottest point fell inside the slightly enlarged bleed mask in **40.9%** of cases. This
region covers only 4.1% of the image on average, so the model looks at the bleed far more often than chance. In the other
59.1% the peak was outside it. Part of the reason is that the heatmap is coarse (8×8 before enlarging), but the model may
also use wider context. Grad-CAM shows where the model is sensitive, and does not prove how it reasons.

![Grad-CAM examples](../results/task3_binary/gradcam_examples.png)
*Figure 9. Grad-CAM for detected bleeds, missed bleeds and false alarms.*

### 4.5 Extension: hemorrhage subtypes

I trained a second version with six outputs: any hemorrhage plus the five subtypes. Each output has its own **sigmoid**.
Softmax would force the subtypes to compete, but one slice can contain several. The "any hemorrhage" output was weighted as
much as the five subtypes together, because it is the main clinical question.

| Output | Any | IVH | IPH | SAH | EDH | SDH |
|---|---|---|---|---|---|---|
| Test AUC | 0.912 | 0.955 | 0.933 | 0.860 | 0.764 | 0.744 |
| Positive test slices | 338 | 94 | 148 | 169 | 25 | 96 |

EDH is rare, so its result is also the least certain. SDH is often a thin layer beside bright bone. These are the likely
reasons for the two lowest scores.

## 5. Limitations

- **Small test sets.** I tested on 37 MRI patients and 28 CT scans, with one split and one random seed.
- **No external testing.** Performance may drop on other scanners or hospitals. Case 0137 suggests that this is a real risk.
- **No healthy CT scans.** Every BHSD patient has a bleed, so the negative slices come from patients with hemorrhage.
  Specificity in a general emergency population is unknown.
- **Label noise.** Some labels look unusual, and on thick slices the edge of a bleed is uncertain.
- **2D models.** They cannot use the slices above and below, which probably hurts small lesions.
- **Slice-level results.** A clinical tool would need a decision for the whole scan.

## 6. What I would do next

1. **Test on external data**, ideally from local scanners, and include patients without a bleed.
2. **Compare with nnU-Net or a 3D U-Net** using cross-validation, to see how much 3D context helps.
3. **Improve small-lesion detection**, with a loss that penalises missed lesions more and training at a finer resolution.
4. **Use neighbouring CT slices as input** and combine slice scores into one result per scan.
5. **Review failures and unusual labels with a neuroradiologist.**

## 7. Reproducibility and use of AI

The code, per-patient results and figures are in the repository, and the README explains how to run each task. Random seeds
are fixed (42). Retraining both Task 3 models gave the same metrics. I trained the Task 2 model once and repeated only its
evaluation. The 60-epoch run uses `python scripts/task2_segmentation.py --epochs 60`.

I used an AI assistant (Claude) to help write and debug the code, to explain concepts that were new to me, and to draft this
report.

## References

1. Hernandez Petzsche MR, et al. ISLES 2022: A multi-center magnetic resonance imaging stroke lesion segmentation dataset.
   *Scientific Data* 9, 762 (2022).
2. Wu B, et al. BHSD: A 3D multi-class brain hemorrhage segmentation dataset. *MLMI* (2023).
3. Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. *MICCAI* (2015).
4. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR* (2016).
5. Selvaraju RR, et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV* (2017).
6. Isensee F, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.
   *Nature Methods* 18, 203–211 (2021).
7. Otsu N. A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics* 9,
   62–66 (1979).
