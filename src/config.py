from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
COMP_DIR = DATA_DIR / "competition"
ORIG_PATH = DATA_DIR / "original" / "bank-full.csv"
FOLDS_PATH = DATA_DIR / "folds.csv"

ARTIFACTS_DIR = ROOT / "artifacts"
OOF_DIR = ARTIFACTS_DIR / "oof"      # out-of-fold predictions on train, one .npy per model
TEST_DIR = ARTIFACTS_DIR / "test"    # fold-averaged test predictions, one .npy per model
SUB_DIR = ROOT / "submissions"
RESULTS_PATH = ROOT / "results.csv"  # one row per model run

TARGET = "y"
ID = "id"
SEED = 42
N_FOLDS = 5

CAT_COLS = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "poutcome",
]
NUM_COLS = [
    "age", "balance", "day", "duration", "campaign", "pdays", "previous",
]
BASE_FEATURES = NUM_COLS + CAT_COLS
