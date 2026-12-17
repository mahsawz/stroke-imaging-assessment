# Stroke Imaging Assessment: Segmentation and Classification

Deep-learning pipeline for two core problems in acute stroke imaging, built with PyTorch and trained on the
University of Calgary **ARC** cluster:

| Task | Dataset | Problem | Headline result (held-out test set) |
|---|---|---|---|
| 1 | ISLES 2022 (MRI), BHSD (CT) | Loading, windowing, normalisation, alignment checks, class imbalance | 250/250 MRI and 188/192 CT voxel grids match; alignment confirmed by lesion intensity |
| 2 | ISLES 2022, DWI + ADC | Ischemic lesion **segmentation**, 2D U-Net | **Dice 0.736** (median 0.836), lesion-wise **F1 0.651**, median volume error **1.2 mL** |
| 3 | BHSD, non-contrast CT | Slice-level **hemorrhage detection**, ResNet-18 (+ subtype extension) | **AUC 0.920** (95% CI 0.894–0.941); **sensitivity 0.96**, specificity 0.60 at the clinical threshold |
| 4 | — | Write-up | [`docs/WRITEUP.md`](docs/WRITEUP.md) |

📄 **Write-up (Task 4):** [docs/WRITEUP.md](docs/WRITEUP.md)  ·  📘 **Full report:** [docs/REPORT.md](docs/REPORT.md)  ·  📓 **Task 1 notebook:** [notebooks/task1_walkthrough.ipynb](notebooks/task1_walkthrough.ipynb)  ·  📚 **Concepts and glossary:** [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md)

---

## Task 1: Data handling and preprocessing

* **CT windowing.** The brain window **WL 40 / WW 80** maps 0–80 HU to the full grey range. In this
  data, blood measures 38–57 HU and normal brain about 31 HU, so blood stands out. Two more windows
  (subdural, soft tissue) are stacked as channels for the classifier.
* **MRI normalisation.** Each scan is z-scored inside an Otsu head mask, because MRI intensities
  have no physical unit.
* **Alignment, checked two ways.**
  * Geometry: same shape and affine for image and mask.
  * Physics: lesions are brighter on DWI and darker on ADC in **246/247** cases with a lesion.
  * FLAIR is *not* registered to the mask space in ISLES 2022 (0/250), so it was not used.
* **Label sanity check.** Measured distance to the skull matches the anatomy of each BHSD subtype.
  Epidural and subdural bleeds lie about 5 mm from bone; intraventricular and intraparenchymal
  bleeds lie 23–30 mm deep.
* **Class imbalance.** Lesions are 0.33% of ISLES voxels, and 2055/2349 individual lesions are under
  1 mL. In BHSD, 37% of slices contain blood, and epidural bleeds appear in only 23/192 scans.

| | |
|---|---|
| ![ISLES examples](results/task1/isles_examples.png) | ![BHSD subtypes](results/task1/bhsd_subtype_examples.png) |
| ![Windowing](results/task1/bhsd_windowing.png) | ![Class balance](results/task1/bhsd_class_balance.png) |
| ![Lesion sizes](results/task1/isles_lesion_sizes.png) | ![Label check](results/task1/bhsd_label_check.png) |

## Task 2: Ischemic lesion segmentation (ISLES 2022)

* **Model.** 2D U-Net (7.8 M parameters) with **DWI + ADC** as two input channels.
* **Input grid.** Slices are resampled to 2 mm pixels and padded to 128×128.
* **Split.** **By patient**: 175 / 38 / 37 for train / validation / test.
* **Loss.** **BCE + soft Dice**, to handle the 0.3% foreground.
* **Training.** Lesion-slice oversampling, mild augmentation, AdamW with a one-cycle learning-rate
  schedule, 60 epochs, about 11 s per epoch on one A100.
* **Selection.** The best epoch and post-processing (minimum component size) were chosen on the
  validation patients. Test metrics are computed in each scan's **original** voxel grid.

| Metric (37 test patients) | Mean ± SD | Median |
|---|---|---|
| Dice | 0.736 ± 0.21 | 0.836 |
| Lesion-wise F1 | 0.651 ± 0.22 | 0.667 |
| Absolute volume difference (mL) | 13.6 ± 48.6 | 1.2 |

![Training curves](results/task2/training_curves.png)

| Best cases | Worst cases |
|---|---|
| ![Good](results/task2/test_good_cases.png) | ![Failures](results/task2/test_failure_cases.png) |

**Why the failures happen:**
1. **Unseen scanner protocol.** Case 0137 is the only scan in the dataset at 1.35×1.35×4.4 mm. The
   model produced large false positives on it.
2. **Many tiny emboli.** In case 0007, seven of nine lesions were missed.
3. **Large heterogeneous infarct.** In case 0140, most of the lesion is only mildly bright on DWI,
   and the model under-segments it (28 mL predicted vs 141 mL true).

Overall, Dice is 0.80 for lesions ≥5 mL and 0.64 for lesions under 5 mL
([test_volume_and_size.png](results/task2/test_volume_and_size.png)).

## Task 3: Hemorrhage classification (BHSD)

* **Labels.** A slice is positive if its mask contains any hemorrhage. This gives 2368 positive
  slices out of 6404.
* **Input and model.** Three CT windows form a 3-channel image at 256×256, fed to an
  ImageNet-pretrained **ResNet-18**. The split is **by patient** (191 patients, one of whom has
  two scans).
* **Threshold.** Chosen on **validation** as the highest threshold that keeps **sensitivity at or
  above 95%**. Missing a bleed could lead to thrombolysis in a bleeding patient, while a false alarm
  only costs a second read. The Youden (balanced) point is shown for comparison.

| Test set (28 scans, 942 slices) | Value |
|---|---|
| ROC AUC (95% CI, bootstrapped by patient) | **0.920** (0.894–0.941) |
| Sensitivity / specificity at the clinical threshold (0.129) | **0.962 / 0.599** |
| PPV / NPV | 0.573 / 0.965 |
| Youden threshold, for comparison only | 0.754 / 0.891 |
| Grad-CAM peak inside the bleed (true positives) | 40.9%, vs 4.1% expected by chance |

![ROC and confusion matrix](results/task3_binary/roc_confusion.png)
![Grad-CAM](results/task3_binary/gradcam_examples.png)

**Extension: multi-label subtypes.** The same network with 6 sigmoid outputs (any bleed + EDH, IPH,
IVH, SAH, SDH). Test AUC per subtype:

| Subtype | IVH | IPH | SAH | EDH | SDH |
|---|---|---|---|---|---|
| AUC | 0.955 | 0.933 | 0.860 | 0.764 | 0.744 |

EDH is the rarest subtype (23 scans), and SDH is often a thin rim next to bright bone; both make
these the hardest subtypes. Full results are in [results/task3_multilabel](results/task3_multilabel).

---

## Repository layout

```
├── src/stroke/                 # importable package
│   ├── config.py               # paths (env-overridable), seed, BHSD label map
│   ├── data.py                 # NIfTI loading (RAS orientation), display helpers
│   ├── preprocess.py           # CT windowing, MRI z-score normalisation
│   ├── models.py               # 2D U-Net
│   ├── metrics.py              # Dice+BCE loss, Dice, lesion-wise F1, volume difference
│   └── viz.py                  # overlays and plotting
├── scripts/
│   ├── task1_explore.py        # Task 1: checks, statistics, figures
│   ├── task2_segmentation.py   # Task 2: prepare, split, train, evaluate, figures
│   └── task3_classification.py # Task 3: slice labels, train, threshold, Grad-CAM
├── slurm/                      # ARC job scripts (CPU for Task 1, A100 GPU for Tasks 2–3)
├── results/                    # figures, per-case CSV tables, summary.json for each task
├── notebooks/
│   └── task1_walkthrough.ipynb # Task 1 step by step, with saved figures
└── docs/
    ├── WRITEUP.md              # Task 4
    ├── REPORT.md               # full report: each choice and its reason
    └── STUDY_GUIDE.md          # clinical and technical background
```

## How to run

### 1. Environment

```bash
git clone https://github.com/mahsawz/stroke-imaging-assessment.git
cd stroke-imaging-assessment
python -m venv venv && source venv/bin/activate     # Python >= 3.10
pip install -r requirements.txt
pip install -e .
```

### 2. Data (not included: size and licence terms)

```bash
export STROKE_DATA=~/stroke-ra/data        # default location; any folder works
mkdir -p $STROKE_DATA/raw && cd $STROKE_DATA

# ISLES 2022 (CC BY 4.0), 1.7 GB
wget -O raw/ISLES-2022.zip "https://zenodo.org/records/7153326/files/ISLES-2022.zip?download=1"
unzip -q raw/ISLES-2022.zip -d isles

# BHSD labelled set (non-commercial use), 1.4 GB
wget -O raw/label_192.zip https://huggingface.co/datasets/WuBiao/BHSD/resolve/main/label_192.zip
unzip -q raw/label_192.zip -d bhsd
```

### 3. Run

```bash
python scripts/task1_explore.py                       # CPU, ~15 min
python scripts/task2_segmentation.py --epochs 60      # GPU, ~12 min on an A100
python scripts/task3_classification.py                # GPU, ~2 min (first run also builds a slice cache)
python scripts/task3_classification.py --multilabel   # extension
```

Add `--quick` to Task 2 or Task 3 for a smoke test that takes about a minute.
`python scripts/task2_segmentation.py --eval-only` re-evaluates the saved checkpoint.

**On the ARC cluster (Slurm):**

```bash
mkdir -p logs
sbatch slurm/task1.slurm
sbatch slurm/task2.slurm --epochs 60
sbatch slurm/task3.slurm
sbatch slurm/task3.slurm --multilabel
```

Random seeds are fixed (`SEED = 42`). Retraining both Task 3 models gave the same metrics; the Task 2
model was trained once, and only its evaluation was repeated. Outputs go to
`results/` (override with `STROKE_RESULTS`). Model checkpoints are not committed.

## Datasets and licences

- **ISLES 2022**: Hernandez Petzsche M. R. et al., *ISLES 2022: A multi-center magnetic resonance
  imaging stroke lesion segmentation dataset*, Scientific Data 9, 762 (2022). CC BY 4.0.
- **BHSD**: Wu B. et al., *BHSD: A 3D Multi-Class Brain Hemorrhage Segmentation Dataset*, MLMI 2023.
  Non-commercial use. Label map from the authors' `dataset.json`.

The datasets are not redistributed here.
