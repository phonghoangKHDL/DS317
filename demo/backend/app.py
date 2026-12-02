"""FastAPI backend for the BAF fraud demo.

    uvicorn app:app --app-dir demo/backend --port 8000

Endpoints (all under /api):
  GET  /overview        model, split, threshold, month 6/7 results
  GET  /schema          input fields for the scoring form
  GET  /samples         month-7 applications to try (with true label)
  POST /predict         score one or more applications (JSON)
  POST /predict-csv     score an uploaded CSV
  GET  /experiments     every Vn_bi_metrics.csv found, merged
If demo/frontend/dist exists it is served at / as well.
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import baf  # noqa: E402

ARTIFACTS = HERE / "artifacts"
METRICS_DIR = Path(os.environ.get("BI_METRICS_DIR", HERE.parent / "data" / "bi_metrics"))
DIST = HERE.parent / "frontend" / "dist"

SCENARIOS = {
    "V1": {"missing": "Giữ nguyên ô thiếu", "imbalance": "Không xử lý", "ratio": None},
    "V2": {"missing": "Điền trung vị", "imbalance": "Không xử lý", "ratio": None},
    "V3": {"missing": "Giữ nguyên ô thiếu", "imbalance": "ROS", "ratio": 0.10},
    "V4": {"missing": "Điền trung vị", "imbalance": "ROS", "ratio": 0.10},
    "V5": {"missing": "Điền trung vị", "imbalance": "SMOTENC", "ratio": 0.10},
    "V6": {"missing": "Điền trung vị", "imbalance": "SMOTENC", "ratio": 0.05},
}
PAIRS = [
    {"a": "V1", "b": "V2", "question": "Giữ ô thiếu hay điền trung vị?"},
    {"a": "V2", "b": "V4", "question": "Có nên nhân bản mẫu gian lận (ROS)?"},
    {"a": "V4", "b": "V5", "question": "ROS hay SMOTENC ở cùng tỷ lệ 0,10?"},
    {"a": "V5", "b": "V6", "question": "SMOTENC 0,10 hay 0,05?"},
    {"a": "V1", "b": "V3", "question": "ROS khi vẫn giữ ô thiếu?"},
]
SUITE_LABELS = {
    "lightgbm": "LightGBM", "losses": "Hàm mất mát", "meta": "Meta-weighting",
    "xgboost": "XGBoost", "lsr": "LSR",
}


def load_artifacts():
    if not (ARTIFACTS / "model.txt").is_file():
        raise RuntimeError("Chưa có mô hình. Chạy: python demo/backend/train_model.py --data <Base.csv>")
    meta = json.loads((ARTIFACTS / "meta.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_str=(ARTIFACTS / "model.txt").read_text(encoding="utf-8"))
    samples = pd.read_csv(ARTIFACTS / "samples.csv")
    return meta, booster, samples


META, BOOSTER, SAMPLES = load_artifacts()
FEATURES = META["feature_order"]
SCHEMA = {f["name"]: f for f in META["schema"]}

app = FastAPI(title="BAF Fraud Demo – Nhóm 7 DS317")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def prepare(records: list[dict]) -> pd.DataFrame:
    raw = pd.DataFrame(records)
    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        raise HTTPException(422, f"Thiếu cột: {', '.join(missing)}")
    raw = raw[FEATURES].copy()
    raw["fraud_bool"], raw["month"] = 0, 0
    for column in baf.CATEGORICAL_COLUMNS:
        raw[column] = raw[column].astype(str)
    try:
        features = baf.clean_features(raw)
    except (ValueError, TypeError) as error:
        raise HTTPException(422, f"Giá trị không hợp lệ: {error}") from error
    for column, values in META["categorical_vocab"].items():
        unknown = set(features[column].dropna()) - set(values)
        if unknown:
            raise HTTPException(422, f"{column}: giá trị lạ {sorted(unknown)}")
        features[column] = features[column].astype(pd.CategoricalDtype(categories=values))
    return features


def score(records: list[dict], top_k: int = 6) -> list[dict]:
    features = prepare(records)
    probs = BOOSTER.predict(features)
    contrib = BOOSTER.predict(features, pred_contrib=True)  # log-odds, last column = bias
    results = []
    for i, p in enumerate(probs):
        row = contrib[i, :-1]
        order = np.argsort(-np.abs(row))[:top_k]
        results.append({
            "probability": float(p),
            "alert": bool(p >= META["threshold"]),
            "risk_ratio": float(p / META["threshold"]),
            "base_logit": float(contrib[i, -1]),
            "drivers": [{
                "feature": FEATURES[j],
                "value": None if pd.isna(features.iloc[i, j]) else str(features.iloc[i, j]),
                "contribution": float(row[j]),
            } for j in order],
        })
    return results


class PredictRequest(BaseModel):
    records: list[dict]


@app.get("/api/overview")
def overview():
    keys = ("model", "seed", "params", "fit_seconds", "threshold", "max_fpr", "older_age",
            "split", "metrics", "months", "pr_curve_test", "importance")
    return {k: META[k] for k in keys}


@app.get("/api/schema")
def schema():
    return {"fields": META["schema"]}


SAMPLE_PROBS = BOOSTER.predict(prepare(SAMPLES.to_dict(orient="records")))


@app.get("/api/samples")
def samples():
    rows = json.loads(SAMPLES.to_json(orient="records"))
    for row, p in zip(rows, SAMPLE_PROBS):
        row["model_alert"] = bool(p >= META["threshold"])
    return {"rows": rows}


@app.post("/api/predict")
def predict(request: PredictRequest):
    if not request.records:
        raise HTTPException(422, "Không có hồ sơ nào")
    if len(request.records) > 5000:
        raise HTTPException(413, "Tối đa 5000 hồ sơ mỗi lần")
    return {"threshold": META["threshold"], "results": score(request.records)}


@app.post("/api/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "File tối đa 20 MB")
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as error:  # noqa: BLE001
        raise HTTPException(422, f"Không đọc được CSV: {error}") from error
    if len(frame) > 5000:
        raise HTTPException(413, "Tối đa 5000 hồ sơ mỗi lần")
    results = score(frame.to_dict(orient="records"), top_k=3)
    ids = frame["application_id"].astype(str).tolist() if "application_id" in frame else \
        [str(i + 1) for i in range(len(frame))]
    labels = frame["fraud_bool"].tolist() if "fraud_bool" in frame else [None] * len(frame)
    rows = [{"id": i, "label": l, **r} for i, l, r in zip(ids, labels, results)]
    summary = {"n": len(rows), "alerts": sum(r["alert"] for r in rows)}
    if "fraud_bool" in frame:
        y = frame["fraud_bool"].to_numpy()
        a = np.array([r["alert"] for r in rows])
        summary |= {"fraud": int(y.sum()), "caught": int((a & (y == 1)).sum()),
                    "false_alerts": int((a & (y == 0)).sum())}
    return {"threshold": META["threshold"], "summary": summary, "rows": rows}


@app.get("/api/experiments")
def experiments():
    files = sorted(METRICS_DIR.glob("V*_bi_metrics.csv"))
    if not files:
        return {"versions": [], "rows": [], "scenarios": SCENARIOS, "pairs": PAIRS}
    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    frame = frame.drop(columns=["base_sha256", "partition_sha256", "protocol_sha256", "mode"],
                       errors="ignore")
    frame = frame.replace([np.inf, -np.inf], np.nan).astype(object).where(frame.notna(), None)
    return {
        "versions": sorted(frame["version"].unique().tolist()),
        "expected_versions": list(SCENARIOS),
        "scenarios": SCENARIOS,
        "pairs": PAIRS,
        "suites": SUITE_LABELS,
        "rows": frame.to_dict(orient="records"),
    }


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
