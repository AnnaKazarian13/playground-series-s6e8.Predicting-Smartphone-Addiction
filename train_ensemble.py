"""
Playground Series S6E8 — Predicting Smartphone Addiction
Fast path: HistGradientBoosting on full data with 3-fold CV
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "submission.csv"
TARGET = "addicted_label"
ID_COL = "id"
N_SPLITS = 3
CAT_COLS = ["gender", "stress_level", "academic_work_impact"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in [
        "age",
        "daily_screen_time_hours",
        "social_media_hours",
        "gaming_hours",
        "work_study_hours",
        "sleep_hours",
        "notifications_per_day",
        "app_opens_per_day",
        "weekend_screen_time",
    ]:
        out[f"{c}_isna"] = out[c].isna().astype(np.float32)

    out["screen_per_sleep"] = out["daily_screen_time_hours"] / (out["sleep_hours"] + 1e-3)
    out["social_share"] = out["social_media_hours"] / (out["daily_screen_time_hours"] + 1e-3)
    out["game_share"] = out["gaming_hours"] / (out["daily_screen_time_hours"] + 1e-3)
    out["weekend_vs_daily"] = out["weekend_screen_time"] / (out["daily_screen_time_hours"] + 1e-3)
    out["notif_per_open"] = out["notifications_per_day"] / (out["app_opens_per_day"] + 1e-3)
    out["opens_per_hour"] = out["app_opens_per_day"] / (out["daily_screen_time_hours"] + 1e-3)
    out["work_vs_screen"] = out["work_study_hours"] / (out["daily_screen_time_hours"] + 1e-3)
    out["social_plus_game"] = out["social_media_hours"].fillna(0) + out["gaming_hours"].fillna(0)
    out["leisure"] = out["social_plus_game"] + out["daily_screen_time_hours"].fillna(0)
    out["sleep_debt"] = (7.5 - out["sleep_hours"]).clip(lower=0)
    out["low_sleep"] = (out["sleep_hours"] < 6.5).astype(np.float32)
    out["high_screen"] = (out["daily_screen_time_hours"] > 8).astype(np.float32)
    out["high_notif"] = (out["notifications_per_day"] > 180).astype(np.float32)
    out["young"] = (out["age"] <= 22).astype(np.float32)
    out["screen_x_notif"] = out["daily_screen_time_hours"] * out["notifications_per_day"]
    out["weekend_x_social"] = out["weekend_screen_time"] * out["social_media_hours"]
    out["age_x_screen"] = out["age"] * out["daily_screen_time_hours"]
    out["stress_x_screen"] = out["stress_level"].astype(float) * out["daily_screen_time_hours"]
    return out.replace([np.inf, -np.inf], np.nan)


def prepare():
    print("loading...", flush=True)
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")
    for c in CAT_COLS:
        le = LabelEncoder()
        vals = pd.concat([train[c].astype(str), test[c].astype(str)], axis=0)
        le.fit(vals)
        train[c] = le.transform(train[c].astype(str)).astype(np.int16)
        test[c] = le.transform(test[c].astype(str)).astype(np.int16)
    print("features...", flush=True)
    train = add_features(train)
    test = add_features(test)
    feats = [c for c in train.columns if c not in {TARGET, ID_COL}]
    X = train[feats].astype(np.float32)
    X_test = test[feats].astype(np.float32)
    y = train[TARGET].astype(np.int8)
    return X, y, X_test, sample


def main():
    X, y, X_test, sample = prepare()
    print("train", X.shape, "test", X_test.shape, flush=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    oof = np.zeros(len(X), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        print(f"fold {fold} fitting...", flush=True)
        clf = HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_depth=10,
            max_leaf_nodes=96,
            min_samples_leaf=50,
            l2_regularization=0.05,
            early_stopping=True,
            validation_fraction=0.08,
            n_iter_no_change=25,
            random_state=42 + fold,
        )
        clf.fit(X.iloc[tr].to_numpy(), y.iloc[tr].to_numpy())
        oof[va] = clf.predict_proba(X.iloc[va].to_numpy())[:, 1]
        test_pred += clf.predict_proba(X_test.to_numpy())[:, 1] / N_SPLITS
        print(f"fold {fold} auc={roc_auc_score(y.iloc[va], oof[va]):.5f}", flush=True)

    auc = roc_auc_score(y, oof)
    print("OOF AUC:", auc, flush=True)
    sub = sample.copy()
    sub[TARGET] = np.clip(test_pred, 1e-6, 1 - 1e-6)
    sub.to_csv(OUT, index=False)
    print("wrote submission.csv", len(sub), flush=True)
    print(sub.head(), flush=True)


if __name__ == "__main__":
    main()
