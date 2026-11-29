"""Paths, column names and constants shared by every script.

The data directory defaults to ``data/`` at the repository root. Override it
with the ``HI_DATA_DIR`` environment variable, e.g.

    export HI_DATA_DIR="$HOME/Desktop/Hi!"
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
<<<<<<< HEAD
RESULTS_DIR = ROOT / "results"
=======
>>>>>>> 3624c944c28c2c9efdfa4bfb20c9e85a0d0a3415
DATA_DIR = Path(os.environ.get("HI_DATA_DIR", ROOT / "data")).expanduser()
SUBMISSION_DIR = ROOT / "submissions"
MODEL_DIR = ROOT / "models"

# Input files, as delivered by the organisers.
<<<<<<< HEAD
# File names can be overridden (e.g. HI_X_TRAIN=x_train_extract.csv.gz).
X_TRAIN = DATA_DIR / os.environ.get("HI_X_TRAIN", "x_train_final.csv")
X_TEST = DATA_DIR / os.environ.get("HI_X_TEST", "x_test_final.csv")
=======
X_TRAIN = DATA_DIR / "x_train_final.csv"
X_TEST = DATA_DIR / "x_test_final.csv"
>>>>>>> 3624c944c28c2c9efdfa4bfb20c9e85a0d0a3415
X_ITALY = DATA_DIR / "x_Italia.csv"
Y_TEST_TEMPLATE = DATA_DIR / "y_test_zero.csv"
# Shared cross-validation folds of the training set (id, fold), made once for the
# whole team: 5 folds grouped by normalised text and stratified by source, seed 42.
FOLDS = DATA_DIR / "folds.csv"

ID = "id"
TEXT = "clean_text"
DATE = "date"
SOURCE = "source"
META_COLS = [ID, TEXT, DATE, SOURCE]

VALENCE = "valence_chunks_weighted_mean"
AROUSAL = "arousal_chunks_weighted_mean"
TARGETS = [VALENCE, AROUSAL]

SEED = 42
N_FOLDS = 5

# The challenge is unsupervised: no training targets exist. Predictions are
# scored with Lin's concordance correlation coefficient (CCC), one per target,
# and must lie in [0, 1].
PRED_RANGE = (0.0, 1.0)

# Feature families, by column prefix (see Features_dictionary_EN_FR.xlsx).
# Families E (tfidf_svd_*) and I (char_tfidf_svd_*) are described in the
# dictionary but absent from the delivered files.
FAMILY_PREFIXES = {
    "B_nrc": ("nrc_",),
    "D_glove": ("glove_mean_",),
    "F_native": ("native_",),
    "G_english": ("en_",),
    "H_context": ("ctx_",),
}
