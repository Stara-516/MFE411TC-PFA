"""Central configuration for the PFA defect factor analysis project.

All paths, model parameters and the random seed are defined here so that
the whole workflow is reproducible and easy to adjust in one place.
"""

from pathlib import Path

# Project directories (resolved relative to this file, no absolute paths).
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Cut.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

# Name of the binary outcome column: 1 = defect, 0 = good.
TARGET = "Y"

# Train/test split settings. A fixed seed guarantees reproducible splits.
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Number of features shown in the SHAP importance plot.
TOP_N_FEATURES = 15

# Number of quantile bins used in the grinding-disc lifetime analysis.
N_THRESHOLD_BINS = 10
