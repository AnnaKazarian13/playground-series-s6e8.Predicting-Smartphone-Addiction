"""Blend 74-model OOF library + full-length FM members (no band subsets)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
LIB = ROOT / "oof_library"
OOF_DIR = LIB / "oof"
FM = ROOT / "fm_lattice"
DATA = ROOT / "data"
OUT = ROOT / "submission.csv"


def load_pair(directory: Path, names: list[str], oof_fmt: str, test_fmt: str):
    O = np.column_stack([np.load(directory / oof_fmt.format(n=n)) for n in names]).astype(np.float64)
    T = np.column_stack([np.load(directory / test_fmt.format(n=n)) for n in names]).astype(np.float64)
    return O, T


def main():
    keys = pd.read_parquet(LIB / "train_keys.parquet")
    test_keys = pd.read_parquet(LIB / "test_keys.parquet")
    y = keys["addicted_label"].to_numpy()

    lib_names = sorted(p.name[4:-4] for p in OOF_DIR.glob("oof_*.npy"))
    O1, T1 = load_pair(OOF_DIR, lib_names, "oof_{n}.npy", "test_{n}.npy")

    fm_names = sorted(
        p.name[4:-4]
        for p in FM.glob("oof_*.npy")
        if (FM / f"test_{p.name[4:]}").exists()
    )
    O2, T2 = load_pair(FM, fm_names, "oof_{n}.npy", "test_{n}.npy")
    print(f"lib={len(lib_names)} fm={len(fm_names)}", flush=True)

    # Verify FM length matches train
    assert O2.shape[0] == O1.shape[0] == len(y)
    assert T2.shape[0] == T1.shape[0]

    O = np.hstack([O1, O2])
    T = np.hstack([T1, T2])
    OL = logit(np.clip(O, 1e-6, 1 - 1e-6))
    TL = logit(np.clip(T, 1e-6, 1 - 1e-6))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=np.float64)
    for fold, (itr, iva) in enumerate(skf.split(OL, y), 1):
        meta = LogisticRegression(max_iter=5000, C=1.0, solver="lbfgs")
        meta.fit(OL[itr], y[itr])
        oof[iva] = meta.predict_proba(OL[iva])[:, 1]
        print(f"fold {fold} auc={roc_auc_score(y[iva], oof[iva]):.5f}", flush=True)
    print("blend OOF AUC", roc_auc_score(y, oof), flush=True)

    meta = LogisticRegression(max_iter=5000, C=1.0, solver="lbfgs")
    meta.fit(OL, y)
    test_pred = meta.predict_proba(TL)[:, 1]

    sample = pd.read_csv(DATA / "sample_submission.csv")
    pred_by_id = dict(zip(test_keys["id"].to_numpy(), test_pred))
    sub = sample.copy()
    sub["addicted_label"] = np.clip(sub["id"].map(pred_by_id).astype(np.float64), 1e-6, 1 - 1e-6)
    sub.to_csv(OUT, index=False)
    print("wrote", OUT, flush=True)

    # Secondary: average of nested CV probs (often slightly safer for LB)
    test_cv = np.zeros(len(T), dtype=np.float64)
    for itr, iva in skf.split(OL, y):
        meta = LogisticRegression(max_iter=5000, C=1.0, solver="lbfgs")
        meta.fit(OL[itr], y[itr])
        test_cv += meta.predict_proba(TL)[:, 1] / 5
    sub2 = sample.copy()
    sub2["addicted_label"] = np.clip(
        sub2["id"].map(dict(zip(test_keys["id"].to_numpy(), test_cv))).astype(np.float64),
        1e-6,
        1 - 1e-6,
    )
    p2 = ROOT / "submission_nested.csv"
    sub2.to_csv(p2, index=False)
    print("wrote", p2, flush=True)


if __name__ == "__main__":
    main()
