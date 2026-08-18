"""Validate submission.csv format for playground-series-s6e8."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
path = ROOT / "submission.csv"
sample_path = ROOT / "data" / "sample_submission.csv"

df = pd.read_csv(path)
assert list(df.columns) == ["id", "addicted_label"], df.columns.tolist()
assert df["id"].is_unique
assert df["addicted_label"].between(0, 1).all()
assert df["addicted_label"].notna().all()

if sample_path.exists():
    sample = pd.read_csv(sample_path)
    assert len(df) == len(sample), (len(df), len(sample))
    assert df["id"].tolist() == sample["id"].tolist()

print("OK:", path.name, df.shape)
print(df.head(3).to_string(index=False))
print("addicted_label mean:", round(float(df["addicted_label"].mean()), 5))
