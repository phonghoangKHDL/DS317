"""Train the LightGBM model served by the demo.

Same protocol as the group's pipeline: train on months 0-5 (V1: keep missing
values, no resampling), pick the alert threshold on month 6 at FPR <= 5%,
report month 7. Writes demo/backend/artifacts/ (git-ignored, re-creatable).

    python demo/backend/train_model.py --data data/raw/Base.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import baf  # noqa: E402

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
SEED = 42
OLDER_AGE = 50


def categorical_vocab(train):
    return {c: sorted(map(str, train[c].dropna().unique())) for c in baf.CATEGORICAL_COLUMNS}


def to_model_frame(features, vocab):
    out = features.copy()
    for column, values in vocab.items():
        out[column] = out[column].astype(pd.CategoricalDtype(categories=values))
    return out


def month_summary(labels, scores, threshold, ages):
    labels = np.asarray(labels)
    alert = np.asarray(scores) >= threshold
    older = np.asarray(ages) >= OLDER_AGE

    def fpr(mask):
        negatives = (labels == 0) & mask
        return float(alert[negatives].mean()) if negatives.any() else None

    return {
        "n": int(len(labels)),
        "fraud": int(labels.sum()),
        "alerts": int(alert.sum()),
        "caught": int((alert & (labels == 1)).sum()),
        "missed": int((~alert & (labels == 1)).sum()),
        "false_alerts": int((alert & (labels == 0)).sum()),
        "fpr_older": fpr(older),
        "fpr_younger": fpr(~older),
    }


def pr_points(labels, scores, n=120):
    precision, recall, _ = precision_recall_curve(labels, scores)
    idx = np.unique(np.linspace(0, len(recall) - 1, n).astype(int))
    return [{"recall": float(recall[i]), "precision": float(precision[i])} for i in idx]


def threshold_curve(labels, scores, n=160):
    """Month-6 trade-off for the threshold page: alert rate, recall, FPR, precision per threshold."""
    order = np.argsort(-scores)
    sorted_scores, sorted_labels = scores[order], labels[order]
    tp, fp = np.cumsum(sorted_labels), np.cumsum(1 - sorted_labels)
    positives, negatives = labels.sum(), len(labels) - labels.sum()
    cut = np.unique(np.geomspace(1, len(scores), n).astype(int)) - 1
    return [{
        "threshold": float(sorted_scores[i]),
        "alert_rate": float((i + 1) / len(scores)),
        "recall": float(tp[i] / positives),
        "fpr": float(fp[i] / negatives),
        "precision": float(tp[i] / (i + 1)),
    } for i in cut]


def feature_schema(raw_train):
    schema = []
    for column in raw_train.columns:
        if column in ("fraud_bool", "month"):
            continue
        values = raw_train[column]
        if column in baf.CATEGORICAL_COLUMNS:
            schema.append({
                "name": column, "type": "categorical",
                "options": sorted(map(str, values.dropna().unique())),
                "default": str(values.mode().iloc[0]),
            })
        else:
            integer = bool(np.all(np.mod(values.dropna(), 1) == 0))
            schema.append({
                "name": column, "type": "integer" if integer else "number",
                "min": float(values.min()), "max": float(values.max()),
                "default": float(values.median()),
                "missing_code": column in baf.MISSING_MINUS_ONE or column == "intended_balcon_amount",
            })
    return schema


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/raw/Base.csv"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    frame = baf.load_data(args.data)
    parts = baf.temporal_parts(frame)
    train = baf.clean_features(parts["train"])
    vocab = categorical_vocab(train)

    start = time.perf_counter()
    model = LGBMClassifier(**baf.TREE_PARAMETERS, random_state=SEED, n_jobs=args.threads)
    model.fit(to_model_frame(train, vocab), parts["train"].fraud_bool,
              categorical_feature=baf.CATEGORICAL_COLUMNS)
    fit_seconds = time.perf_counter() - start

    scores = {}
    for name in ("validation", "test"):
        scores[name] = model.predict_proba(to_model_frame(baf.clean_features(parts[name]), vocab))[:, 1]
    threshold = baf.select_threshold(parts["validation"].fraud_bool, scores["validation"])

    metrics, months = {}, {}
    for name, month in (("validation", 6), ("test", 7)):
        y = parts[name].fraud_bool.to_numpy()
        m = baf.evaluate(y, scores[name], threshold)
        metrics[name] = {k: m[k] for k in (
            "ap", "roc_auc", "recall_at_fpr5_curve", "recall_frozen_threshold",
            "fpr_frozen_threshold", "precision_frozen_threshold", "alert_rate_frozen_threshold")}
        months[str(month)] = month_summary(y, scores[name], threshold, parts[name].customer_age)

    y_test = parts["test"].fraud_bool.to_numpy()
    rng = np.random.default_rng(SEED)
    fraud_idx = rng.choice(np.flatnonzero(y_test == 1), 60, replace=False)
    legit_idx = rng.choice(np.flatnonzero(y_test == 0), 240, replace=False)
    pick = np.sort(np.concatenate([fraud_idx, legit_idx]))
    samples = parts["test"].iloc[pick].drop(columns=["month"]).reset_index(drop=True)
    samples.insert(0, "application_id", [f"M7-{i:04d}" for i in pick])

    # One simulated working day for the review app: a random 1/30 of month 7,
    # with synthetic submission times (month 7 has no timestamps in BAF).
    day_idx = np.sort(rng.choice(len(y_test), len(y_test) // 30, replace=False))
    day = parts["test"].iloc[day_idx].drop(columns=["month"]).reset_index(drop=True)
    seconds = np.sort(rng.integers(0, 24 * 3600, len(day)))
    day.insert(0, "submitted_at", [f"{s // 3600:02d}:{s % 3600 // 60:02d}" for s in seconds])
    day.insert(0, "application_id", [f"HS-{7_000_000 + i}" for i in day_idx])

    gain = model.booster_.feature_importance("gain")
    importance = sorted(
        ({"feature": f, "gain": float(g)} for f, g in zip(model.booster_.feature_name(), gain)),
        key=lambda r: -r["gain"])

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    # LightGBM's C writer fails on non-ASCII paths (e.g. "Đại học"), so write from Python.
    (ARTIFACTS / "model.txt").write_text(model.booster_.model_to_string(), encoding="utf-8")
    samples.to_csv(ARTIFACTS / "samples.csv", index=False)
    day.to_csv(ARTIFACTS / "day.csv", index=False)
    meta = {
        "model": "LightGBM (lgbm_none), data scenario V1",
        "seed": SEED,
        "params": baf.TREE_PARAMETERS,
        "fit_seconds": fit_seconds,
        "threshold": threshold,
        "max_fpr": 0.05,
        "older_age": OLDER_AGE,
        "split": {k: {"months": v["months"], "n": v["n"], "fraud": v["positive"]}
                  for k, v in baf.profile(parts).items()},
        "metrics": metrics,
        "months": months,
        "pr_curve_test": pr_points(y_test, scores["test"]),
        "threshold_curve": threshold_curve(parts["validation"].fraud_bool.to_numpy(), scores["validation"]),
        "importance": importance,
        "categorical_vocab": vocab,
        "feature_order": list(train.columns),
        "schema": feature_schema(parts["train"]),
        "base_sha256": baf.sha256(args.data),
    }
    baf.write_json(ARTIFACTS / "meta.json", meta)
    print(json.dumps({"threshold": threshold, **{k: v["ap"] for k, v in metrics.items()},
                      "fit_seconds": round(fit_seconds, 1)}, indent=2))


if __name__ == "__main__":
    main()
