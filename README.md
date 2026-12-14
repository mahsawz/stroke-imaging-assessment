# Stroke Imaging Assessment: Segmentation and Classification

Deep-learning pipeline for two core problems in acute stroke imaging:

| Task | Dataset | Modality | Problem |
|---|---|---|---|
| 1 | ISLES 2022, BHSD | MRI, CT | Data handling, preprocessing, class-imbalance analysis |
| 2 | ISLES 2022 | MRI (DWI + ADC) | Ischemic lesion **segmentation** |
| 3 | BHSD | Non-contrast CT | Intracranial hemorrhage **classification** (slice level) |
| 4 | — | — | Short write-up: methods, limitations, future work |

> **Status:** 🚧 work in progress. Task 1 code is in place; Tasks 2–4 are in progress.

---

## Repository layout

```
├── src/stroke/            # shared, importable code
│   ├── config.py          # paths (overridable by env vars), seed, BHSD label map
│   ├── data.py            # NIfTI loading for ISLES and BHSD, display orientation
│   ├── preprocess.py      # CT windowing, MRI z-score normalisation
│   └── viz.py             # overlay / plotting helpers
├── scripts/
│   └── task1_explore.py   # Task 1: checks, figures, statistics
├── slurm/                 # job scripts for the UCalgary ARC cluster
├── results/               # figures + metric tables (committed); checkpoints (ignored)
├── requirements.txt
└── pyproject.toml
```

## Setup

```bash
git clone https://github.com/mahsawz/stroke-imaging-assessment.git
cd stroke-imaging-assessment
python -m venv venv && source venv/bin/activate     # Python >= 3.10
pip install -r requirements.txt
pip install -e .                                    # makes `import stroke` work
```

### Data (not included in this repository)

The datasets are not redistributed here (size and licence terms). Download them into one folder:

```bash
export STROKE_DATA=~/stroke-ra/data        # any folder; this is the default
mkdir -p $STROKE_DATA/raw && cd $STROKE_DATA

# ISLES 2022 (CC BY 4.0) – 250 MRI cases, 1.7 GB
wget -O raw/ISLES-2022.zip "https://zenodo.org/records/7153326/files/ISLES-2022.zip?download=1"
unzip -q raw/ISLES-2022.zip -d isles

# BHSD labelled set – 192 CT volumes, 1.4 GB
wget -O raw/label_192.zip https://huggingface.co/datasets/WuBiao/BHSD/resolve/main/label_192.zip
unzip -q raw/label_192.zip -d bhsd
```

Expected layout: `$STROKE_DATA/isles/ISLES-2022/sub-strokecase*/…` and
`$STROKE_DATA/bhsd/label_192/{images,ground truths}/*.nii.gz`.

## Running

```bash
python scripts/task1_explore.py        # Task 1 (CPU, a few minutes)
```

On ARC (Slurm): `mkdir -p logs && sbatch slurm/task1.slurm`.

Outputs are written to `results/` (override with `STROKE_RESULTS`).

## Datasets and licences

- **ISLES 2022**: Hernandez Petzsche et al., *Scientific Data* 2022. CC BY 4.0.
- **BHSD**: Wu et al., *BHSD: A 3D Multi-Class Brain Hemorrhage Segmentation Dataset*, MLMI 2023. Non-commercial use.
