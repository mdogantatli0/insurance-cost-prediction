"""Central configuration: paths, column names and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "insurance.csv"
MODEL_PATH = ROOT / "models" / "insurance_cost_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
INTERVALS_PATH = ROOT / "models" / "interval_quantiles.json"
FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "Charges"
RAW_NUMERIC = ["Age", "BMI", "Children"]
RAW_CATEGORICAL = ["Sex", "Smoker", "Region"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL

COLUMN_RENAME = {
    "age": "Age",
    "sex": "Sex",
    "bmi": "BMI",
    "children": "Children",
    "smoker": "Smoker",
    "region": "Region",
    "charges": "Charges",
}

# Domain thresholds (WHO adult BMI classes)
OBESITY_BMI = 30.0
