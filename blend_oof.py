"""
Blend public S6E8 OOF library into a competition submission.
Reproduces the published ~0.96943 OOF / ~0.97062 public LB stack.
"""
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
DATA = ROOT / "data"
OUT = ROOT / "submission.csv"


def load_library():
    keys = pd.read_parquet(LIB / "train_keys.parquet")
    test_keys = pd.read_parquet(LIB / "test_keys.parquet")
    y = keys["addicted_label"].to_numpy()
    names = sorted(p.name[4:-4] for p in OOF_DIR.glob("oof_*.npy"))
    print(f"models: {len(names)}", flush=True)
    O = np.column_stack([np.load(OOF_DIR / f"oof_{n}.npy") for n in names]).astype(np.float64)
    T = np.column_stack([np.load(OOF_DIR / f"test_{n}.npy") for n in names]).astype(np.float64)
    return names, keys, test_keys, y, O, T


def main():
    names, keys, test_keys, y, O, T = load_library()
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

    # Align ids with sample submission order
    sample = pd.read_csv(DATA / "sample_submission.csv")
    pred_by_id = dict(zip(test_keys["id"].to_numpy(), test_pred))
    sub = sample.copy()
    sub["addicted_label"] = sub["id"].map(pred_by_id).astype(np.float64)
    if sub["addicted_label"].isna().any():
        raise SystemExit("id mismatch between library and sample_submission")
    sub["addicted_label"] = np.clip(sub["addicted_label"], 1e-6, 1 - 1e-6)
    sub.to_csv(OUT, index=False)
    print("wrote", OUT, len(sub), flush=True)
    print(sub.head(), flush=True)

    # Also save rank-average of top models as alternate
    top = (
        pd.read_csv(LIB / "manifest.csv")
        .sort_values("oof_auc", ascending=False)
        .head(20)["model"]
        .tolist()
    )
    idx = [names.index(n) for n in top if n in names]
    if idx:
        ranks = np.zeros_like(T[:, 0])
        for j in idx:
            ranks += pd.Series(T[:, j]).rank(method="average").to_numpy()
        ranks /= len(idx)
        # map ranks to [0,1] via min-max then mild sigmoid stretch not needed; use rank/n
        alt = (ranks - ranks.min()) / (ranks.max() - ranks.min() + 1e-12)
        alt_by_id = dict(zip(test_keys["id"].to_numpy(), alt))
        sub2 = sample.copy()
        sub2["addicted_label"] = np.clip(
            sub2["id"].map(alt_by_id).astype(np.float64), 1e-6, 1 - 1e-6
        )
        alt_path = ROOT / "submission_top20_rank.csv"
        sub2.to_csv(alt_path, index=False)
        print("wrote", alt_path, flush=True)


if __name__ == "__main__":
    main()
