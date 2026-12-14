"""Central place for paths and constants, so every script agrees on them.

Paths can be overridden with environment variables, which lets the same code
run on a laptop, on Google Colab or on the ARC cluster without edits:

    STROKE_DATA     folder that contains isles/ and bhsd/   (default ~/stroke-ra/data)
    STROKE_RESULTS  where figures, tables and checkpoints go (default <repo>/results)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(os.environ.get("STROKE_DATA", Path.home() / "stroke-ra" / "data"))
ISLES_DIR = DATA_ROOT / "isles" / "ISLES-2022"
BHSD_DIR = DATA_ROOT / "bhsd" / "label_192"

RESULTS_DIR = Path(os.environ.get("STROKE_RESULTS", REPO_ROOT / "results"))

# One seed for every random choice (data split, weight init, augmentation),
# so results can be reproduced exactly.
SEED = 42

# BHSD mask values -> hemorrhage subtype.
# Source: dataset.json in the official BHSD repository (github.com/White65534/BHSD).
BHSD_LABELS = {1: "EDH", 2: "IPH", 3: "IVH", 4: "SAH", 5: "SDH"}
BHSD_LABEL_NAMES = {
    "EDH": "Epidural",
    "IPH": "Intraparenchymal",
    "IVH": "Intraventricular",
    "SAH": "Subarachnoid",
    "SDH": "Subdural",
}
