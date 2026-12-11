#!/usr/bin/env python3
"""Build self-contained 3-tab BI dashboard (bi_dashboard.html) and leaders.csv for DS317 Group 7.

Usage:
    python build_bi.py --data <path/to/data_versions> --out <output_dir>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

TIE_TOL = 1e-9
REF_TOL = 1e-9

EXPECTED_VERSIONS = ["V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_TOTAL_ROWS = 792
EXPECTED_ROWS_PER_VERSION = 132
EXPECTED_METHODS_PER_VERSION = 22
EXPECTED_SEEDS_PER_GROUP = 3

REQUIRED_COLUMNS = [
    "version",
    "suite",
    "method",
    "split",
    "month",
    "seed",
    "ap",
    "roc_auc",
    "recall_frozen_threshold",
    "fpr_frozen_threshold",
    "precision_frozen_threshold",
    "fpr_gap_older_minus_younger",
]

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "lgbm_none": "LightGBM",
    "lgbm_balanced": "LightGBM · class weight",
    "xgb_none": "XGBoost",
    "xgb_weighted": "XGBoost · weighted",
    "xgb_focal": "XGBoost · focal",
    "ce": "MLP · Cross-entropy",
    "balanced": "MLP · CE cân bằng lớp",
    "focal": "MLP · Focal loss",
    "cb_ce": "MLP · Class-balanced CE",
    "cb_focal": "MLP · Class-balanced Focal",
    "drw": "MLP · DRW",
    "norm_ce": "MLP · Normalized CE",
    "ldam_drw": "MLP · LDAM-DRW",
    "ce_batch256": "MLP · CE batch 256",
    "lre": "MLP · Learning to Reweight",
    "mwn": "MLP · Meta-Weight-Net",
    "lsr_lgbm_none": "LSR · LightGBM",
    "lsr_lgbm_balanced": "LSR · LightGBM cân bằng",
    "lsr_lgbm_weighted": "LSR · LightGBM weighted",
    "lsr_nn_none": "LSR · MLP",
    "lsr_nn_balanced": "LSR · MLP cân bằng",
    "lsr_nn_weighted": "LSR · MLP weighted",
}

SUITE_DISPLAY_NAMES: dict[str, str] = {
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "lsr": "LSR",
    "losses": "Hàm mất mát",
    "meta": "Meta-weighting",
}

SUITE_ORDER = ["lightgbm", "xgboost", "lsr", "losses", "meta"]

SUITE_META: dict[str, dict[str, str]] = {
    "lightgbm": {
        "backbone": "Cây quyết định (GBDT)",
        "tag": "Cây tăng cường · tốc độ cao",
        "source": "LightGBM (Ke et al., NeurIPS 2017)",
        "summary": (
            "Họ cây quyết định tăng cường theo lá (leaf-wise), hỗ trợ trực tiếp giá trị thiếu (NaN) "
            "nên đặc biệt thích hợp với dữ liệu hồ sơ tài chính dạng bảng."
        ),
        "note": "Trong đồ án, nhóm so sánh trực tiếp bản gốc không trọng số với bản cân bằng lớp để làm chuẩn đối chiếu.",
    },
    "xgboost": {
        "backbone": "Cây quyết định (GBDT)",
        "tag": "Cây tăng cường · hàm mất mát tùy biến",
        "source": "Imbalance-XGBoost (Wang et al., Pattern Recognition Letters 2020)",
        "summary": (
            "Ứng dụng gradient và Hessian tùy biến từ thư viện Imbalance-XGBoost để xử lý mất cân bằng ngay "
            "trong bước tách nhánh của cây, với ngân sách 300 cây mỗi cấu hình."
        ),
        "note": "Gồm bản gốc làm đối chứng và 2 biến thể hàm mất mát (weighted cross-entropy, focal loss).",
    },
    "lsr": {
        "backbone": "VAE + Diffusion kết hợp LightGBM / MLP",
        "tag": "Tự học trọng số không gian ẩn",
        "source": "Latent Score-Based Reweighting (Tong et al., ICML 2025)",
        "summary": (
            "Huấn luyện mô hình phụ VAE và hai mô hình khuếch tán (diffusion) để đo độ bất thường của từng hồ sơ "
            "trong không gian ẩn, từ đó sinh trọng số mẫu cho bộ phân loại LightGBM hoặc MLP."
        ),
        "note": (
            "Nhánh LSR gồm cả 4 cấu hình đối chứng không dùng trọng số LSR (none / cân bằng). "
            "Trên một số phiên bản (V1, V5, V6), cấu hình LSR · LightGBM chọn trúng đúng mô hình LightGBM gốc nên cho kết quả đồng hạng."
        ),
    },
    "losses": {
        "backbone": "Mạng nơ-ron (MLP)",
        "tag": "Điều chỉnh hàm mất mát",
        "source": "Focal (ICCV 2017) · Class-Balanced (CVPR 2019) · LDAM-DRW (NeurIPS 2019)",
        "summary": (
            "Giữ nguyên kiến trúc mạng nơ-ron MLP nhưng thay đổi cách tính lỗi (loss) để phạt nặng hơn "
            "khi mô hình bỏ sót lớp gian lận hiếm hoặc các mẫu khó phân biệt."
        ),
        "note": "Gồm 2 mốc đối chứng (Cross-entropy thường, Normalized CE) và 6 phương pháp điều chỉnh trọng số/biên lớp.",
    },
    "meta": {
        "backbone": "Mạng nơ-ron (MLP) + tập tham chiếu",
        "tag": "Học trọng số bằng Meta-learning",
        "source": "LRE (Ren et al., ICML 2018) · Meta-Weight-Net (Shu et al., NeurIPS 2019)",
        "summary": (
            "Dùng một tập tham chiếu nhỏ cân bằng lớp (128 gian lận + 128 hợp lệ tách từ tháng 5) "
            "để dẫn hướng quá trình cập nhật trọng số mẫu tự động ở mỗi bước huấn luyện."
        ),
        "note": "Tất cả cấu hình chạy cùng batch size 256 để so sánh công bằng với mốc đối chứng MLP · CE batch 256.",
    },
}

METHOD_CATALOG: dict[str, dict[str, str]] = {
    "lgbm_none": {
        "role": "Đối chứng",
        "desc": "LightGBM chuẩn không gán trọng số lớp. Giữ nguyên phân phối xác suất tự nhiên và xử lý trực tiếp ô trống ở V1, V3.",
    },
    "lgbm_balanced": {
        "role": "Trọng số lớp",
        "desc": "LightGBM gán trọng số nghịch đảo tần suất lớp (class weight cân bằng), buộc cây ưu tiên nhận diện các hồ sơ gian lận hiếm.",
    },
    "xgb_none": {
        "role": "Đối chứng",
        "desc": "XGBoost chuẩn với hàm mất mát logistic thông thường (ngân sách 300 cây), làm mốc so sánh cho hai biến thể Imbalance-XGBoost.",
    },
    "xgb_weighted": {
        "role": "Hàm mất mát",
        "desc": "Imbalance-XGBoost dùng weighted cross-entropy với hệ số phạt α theo tỷ lệ mất cân bằng lớp, điều chỉnh trực tiếp gradient và Hessian.",
    },
    "xgb_focal": {
        "role": "Hàm mất mát",
        "desc": "Imbalance-XGBoost tích hợp Focal loss (γ = 2) để giảm ảnh hưởng của các hồ sơ hợp lệ dễ đoán và tập trung vào ca khó gần ranh giới.",
    },
    "lsr_lgbm_none": {
        "role": "Đối chứng",
        "desc": "LightGBM huấn luyện không dùng trọng số trong nhánh LSR để tách riêng tác động của việc gán trọng số mẫu LSR.",
    },
    "lsr_lgbm_balanced": {
        "role": "Đối chứng",
        "desc": "LightGBM dùng cân bằng lớp trong nhánh LSR, làm mốc so sánh với trọng số mẫu học từ không gian ẩn.",
    },
    "lsr_lgbm_weighted": {
        "role": "Trọng số LSR",
        "desc": "LightGBM kết hợp trọng số từng mẫu do mô hình phụ VAE + Diffusion của LSR ước lượng (trung bình trọng số = 1).",
    },
    "lsr_nn_none": {
        "role": "Đối chứng",
        "desc": "Mạng MLP học trên biểu diễn tiền xử lý chuẩn hóa phân vị của nhánh LSR, không gán trọng số mẫu.",
    },
    "lsr_nn_balanced": {
        "role": "Đối chứng",
        "desc": "Mạng MLP trong nhánh LSR áp dụng trọng số cân bằng lớp cơ bản thay cho trọng số khuếch tán.",
    },
    "lsr_nn_weighted": {
        "role": "Trọng số LSR",
        "desc": "Mạng MLP dùng trọng số từng hồ sơ ước lượng từ chênh lệch lỗi khử nhiễu (diffusion score) trong không gian ẩn của LSR.",
    },
    "ce": {
        "role": "Đối chứng",
        "desc": "Mạng MLP dùng Cross-entropy tiêu chuẩn, không can thiệp trọng số lớp — mốc gốc của nhóm hàm mất mát.",
    },
    "balanced": {
        "role": "Trọng số lớp",
        "desc": "Cross-entropy nhân trọng số nghịch đảo tỷ lệ lớp để tăng hình phạt khi mô hình bỏ lọt hồ sơ gian lận.",
    },
    "focal": {
        "role": "Hàm mất mát",
        "desc": "Focal Loss (γ = 2) giảm trọng số của những hồ sơ đã phân loại chắc chắn đúng, dồn năng lực học vào các hồ sơ khó.",
    },
    "cb_ce": {
        "role": "Trọng số hiệu dụng",
        "desc": "Class-Balanced Cross-Entropy tính trọng số dựa trên “số mẫu hiệu dụng” (1 − β^n)/(1 − β) thay vì nghịch đảo số lượng thô.",
    },
    "cb_focal": {
        "role": "Kết hợp CB + Focal",
        "desc": "Kết hợp trọng số theo số mẫu hiệu dụng (Class-Balanced) với cơ chế tập trung ca khó của Focal Loss.",
    },
    "drw": {
        "role": "Lịch trọng số trễ",
        "desc": "Deferred Re-Weighting: 80% epoch đầu học biểu diễn tự nhiên chưa gán trọng số, 20% epoch cuối mới bật trọng số cân bằng lớp.",
    },
    "norm_ce": {
        "role": "Đối chứng",
        "desc": "Cross-entropy với đầu phân loại chuẩn hóa cosine (scale = 30), làm mốc đối chứng riêng cho LDAM-DRW.",
    },
    "ldam_drw": {
        "role": "Biên lớp + DRW",
        "desc": "Kết hợp biên quyết định phụ thuộc phân phối lớp (LDAM, dành biên rộng hơn cho lớp gian lận hiếm) với lịch gán trọng số trễ DRW.",
    },
    "ce_batch256": {
        "role": "Đối chứng",
        "desc": "Mạng MLP dùng Cross-entropy chuẩn ở batch size 256, làm mốc so sánh ngang hàng cho LRE và Meta-Weight-Net.",
    },
    "lre": {
        "role": "Meta-learning",
        "desc": "Learning to Reweight: thực hiện một bước cập nhật giả (virtual SGD) và tính meta-gradient trên tập tham chiếu để gán trọng số từng mẫu theo batch.",
    },
    "mwn": {
        "role": "Meta-learning",
        "desc": "Meta-Weight-Net: huấn luyện thêm một mạng nhỏ (1 → 100 → 1) ánh xạ trực tiếp giá trị loss thành trọng số mẫu nhờ phản hồi từ tập tham chiếu.",
    },
}

FEATURE_VI_NAMES: dict[str, str] = {
    "intended_balcon_amount": "Số tiền dự định chuyển ban đầu",
    "prev_address_months_count": "Số tháng ở địa chỉ trước đó",
    "bank_months_count": "Số tháng sử dụng ngân hàng cũ",
    "current_address_months_count": "Số tháng ở địa chỉ hiện tại",
    "session_length_in_minutes": "Thời lượng phiên đăng ký (phút)",
    "device_distinct_emails_8w": "Số email khác trên thiết bị (8 tuần)",
}

DEFAULT_SCENARIO_META: dict[str, dict[str, str]] = {
    "V1": {"missing": "raw", "sampling": "none", "short": "Giữ ô trống · Không tăng cường"},
    "V2": {"missing": "median", "sampling": "none", "short": "Điền trung vị · Không tăng cường"},
    "V3": {"missing": "raw", "sampling": "ros", "short": "Giữ ô trống · ROS 0,10"},
    "V4": {"missing": "median", "sampling": "ros", "short": "Điền trung vị · ROS 0,10"},
    "V5": {"missing": "median", "sampling": "smotenc", "short": "Điền trung vị · SMOTENC 0,10"},
    "V6": {"missing": "median", "sampling": "smotenc", "short": "Điền trung vị · SMOTENC 0,05"},
}

VERSION_PURPOSE: dict[str, str] = {
    "V1": "Mốc gốc giữ nguyên đặc trưng thiếu để đo khả năng xử lý NaN tự nhiên.",
    "V2": "Đối chứng trực tiếp với V1 để đo tác động của việc điền trung vị.",
    "V3": "Lặp ngẫu nhiên hồ sơ gian lận (ROS 0,10) nhưng vẫn giữ nguyên ô trống.",
    "V4": "Điền trung vị kết hợp ROS 0,10 — đối chứng trực tiếp với SMOTENC ở V5.",
    "V5": "Sinh mẫu gian lận nhân tạo SMOTENC (tỷ lệ 0,10) trên dữ liệu đã điền trung vị.",
    "V6": "Giảm cường độ SMOTENC xuống một nửa (tỷ lệ 0,05) để kiểm tra độ nhạy nhiễu.",
}

TREE_METHODS = {
    "lgbm_none",
    "lgbm_balanced",
    "xgb_none",
    "xgb_weighted",
    "xgb_focal",
    "lsr_lgbm_none",
    "lsr_lgbm_balanced",
    "lsr_lgbm_weighted",
}


class ValidationError(RuntimeError):
    """Raised when input data or calculated checks fail verification."""


def fmt_vn(val: float, decimals: int = 3) -> str:
    s = f"{val:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_int_vn(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


def is_tree_method(method: str) -> bool:
    return method in TREE_METHODS


def load_eda_data(data_dir: Path) -> dict[str, Any]:
    """Load optional EDA CSVs (eda/class_by_month.csv, eda/missing_by_feature.csv) and partition_counts.csv."""
    eda_candidates = [data_dir.parent / "eda", data_dir / "eda"]
    eda_dir = next((p for p in eda_candidates if p.exists() and p.is_dir()), None)

    monthly_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    total_features = 0
    zero_missing_features = 0
    partitions: dict[str, dict[str, Any]] = {}

    if eda_dir is not None:
        cm_path = eda_dir / "class_by_month.csv"
        if cm_path.exists():
            cm = pd.read_csv(cm_path).sort_values("month")
            for _, r in cm.iterrows():
                m = int(r["month"])
                role = "Huấn luyện" if m <= 5 else ("Xác thực (chọn)" if m == 6 else "Đánh giá cuối")
                monthly_rows.append(
                    {
                        "month": m,
                        "label": f"Tháng {m}",
                        "rows": int(r["rows"]),
                        "fraud": int(r["fraud"]),
                        "legit": int(r["legit"]),
                        "fraud_share": float(r["fraud_share"]),
                        "role": role,
                        "is_eval": m >= 6,
                    }
                )

        mf_path = eda_dir / "missing_by_feature.csv"
        if mf_path.exists():
            mf = pd.read_csv(mf_path).sort_values("missing_share", ascending=False)
            total_features = int(len(mf))
            zero_missing_features = int((mf["missing_rows"] == 0).sum())
            for _, r in mf[mf["missing_rows"] > 0].iterrows():
                feat = str(r["feature"])
                missing_rows.append(
                    {
                        "feature": feat,
                        "label": FEATURE_VI_NAMES.get(feat, feat),
                        "missing_rows": int(r["missing_rows"]),
                        "missing_share": float(r["missing_share"]),
                    }
                )

    pc_path = data_dir / "partition_counts.csv"
    if pc_path.exists():
        pc = pd.read_csv(pc_path)
        v1_pc = pc[pc["version"] == "V1"]
        for _, r in v1_pc.iterrows():
            part = str(r["partition"])
            partitions[part] = {
                "rows": int(r["rows"]),
                "positive": int(r["positive"]),
                "negative": int(r["negative"]),
                "ratio": float(r["minority_majority_ratio"]),
            }

    total_rows = sum(r["rows"] for r in monthly_rows) if monthly_rows else 0
    total_fraud = sum(r["fraud"] for r in monthly_rows) if monthly_rows else 0
    fraud_rate = (total_fraud / total_rows) if total_rows > 0 else 0.0
    train_rows = sum(r["rows"] for r in monthly_rows if r["month"] <= 5) if monthly_rows else 0
    val_rows = sum(r["rows"] for r in monthly_rows if r["month"] == 6) if monthly_rows else 0
    test_rows = sum(r["rows"] for r in monthly_rows if r["month"] == 7) if monthly_rows else 0

    return {
        "has_monthly": len(monthly_rows) > 0,
        "has_missing": len(missing_rows) > 0,
        "monthly": monthly_rows,
        "missing": missing_rows,
        "total_rows": total_rows,
        "total_fraud": total_fraud,
        "fraud_rate": fraud_rate,
        "total_features": total_features,
        "missing_feature_count": len(missing_rows),
        "zero_missing_features": zero_missing_features,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "partitions": partitions,
    }


def build_scenario_descriptions(
    data_dir: Path, versions: list[str]
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Read train_sampling_targets.csv if available to derive scenario labels and sampling chart data."""
    targets_path = data_dir / "train_sampling_targets.csv"
    scenario_map: dict[str, dict[str, Any]] = {}
    sampling_records: list[dict[str, Any]] = []

    if targets_path.exists():
        tdf = pd.read_csv(targets_path)
        for _, r in tdf.iterrows():
            v = str(r["version"])
            missing_raw = str(r["missing"]).strip().lower()
            sampling_raw = str(r["sampling"]).strip().lower()
            ratio = float(r["actual_target_ratio"])
            missing_vi = "Giữ ô trống" if missing_raw == "raw" else "Điền trung vị"
            if sampling_raw == "none":
                sampling_vi = "Không tăng cường"
            elif sampling_raw == "ros":
                sampling_vi = f"ROS {fmt_vn(round(ratio, 2), 2)}"
            elif sampling_raw == "smotenc":
                sampling_vi = f"SMOTENC {fmt_vn(round(ratio, 2), 2)}"
            else:
                sampling_vi = f"{sampling_raw.upper()} {fmt_vn(round(ratio, 2), 2)}"

            scenario_map[v] = {
                "missing": missing_raw,
                "sampling": sampling_raw,
                "missing_vi": missing_vi,
                "sampling_vi": sampling_vi,
                "short": f"{missing_vi} · {sampling_vi}",
                "purpose": VERSION_PURPOSE.get(v, ""),
                "target_ratio": ratio,
            }
            sampling_records.append(
                {
                    "version": v,
                    "scenario": f"{missing_vi} · {sampling_vi}",
                    "missing_vi": missing_vi,
                    "sampling_vi": sampling_vi,
                    "purpose": VERSION_PURPOSE.get(v, ""),
                    "missing": missing_raw,
                    "sampling": sampling_raw,
                    "legit": int(r["legit"]),
                    "fraud_before": int(r["fraud_before"]),
                    "fraud_after": int(r["fraud_after"]),
                    "fraud_added": int(r["fraud_added"]),
                    "actual_target_ratio": ratio,
                    "count_source": str(r["count_source"]),
                    "count_source_vi": (
                        "Đo trực tiếp"
                        if str(r["count_source"]).strip() == "measured"
                        else "Suy ra từ quy tắc lấy mẫu"
                    ),
                }
            )

    for v in versions:
        if v not in scenario_map:
            fb = DEFAULT_SCENARIO_META.get(v, {"missing": "unknown", "sampling": "unknown", "short": v})
            parts = fb["short"].split(" · ")
            scenario_map[v] = {
                "missing": fb["missing"],
                "sampling": fb["sampling"],
                "missing_vi": parts[0],
                "sampling_vi": parts[1] if len(parts) > 1 else "",
                "short": fb["short"],
                "purpose": VERSION_PURPOSE.get(v, ""),
                "target_ratio": None,
            }

    sampling_records.sort(key=lambda x: versions.index(x["version"]) if x["version"] in versions else 999)
    return scenario_map, sampling_records


def load_and_validate_raw(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load bi_metrics.csv and perform structural integrity checks (Section 4 & 8)."""
    csv_path = data_dir / "bi_metrics.csv"
    if not csv_path.exists():
        raise ValidationError(f"Không tìm thấy file bắt buộc: {csv_path}")

    df = pd.read_csv(csv_path)
    checks_log: list[str] = []

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValidationError(f"bi_metrics.csv thiếu cột bắt buộc: {missing_cols}")

    na_counts = df[REQUIRED_COLUMNS].isna().sum()
    bad_na = {k: int(v) for k, v in na_counts.items() if v > 0}
    if bad_na:
        raise ValidationError(f"bi_metrics.csv có giá trị trống (NaN) ở cột bắt buộc: {bad_na}")
    checks_log.append("PASS: Đủ cột bắt buộc, không có NaN.")

    if len(df) != EXPECTED_TOTAL_ROWS:
        raise ValidationError(
            f"bi_metrics.csv có {len(df)} dòng, yêu cầu đúng {EXPECTED_TOTAL_ROWS} dòng."
        )
    checks_log.append(f"PASS: Tổng số dòng = {len(df)} (đúng {EXPECTED_TOTAL_ROWS}).")

    found_versions = sorted(df["version"].unique().tolist())
    if found_versions != EXPECTED_VERSIONS:
        raise ValidationError(
            f"Danh sách phiên bản là {found_versions}, yêu cầu đúng {EXPECTED_VERSIONS}."
        )
    checks_log.append(f"PASS: Đủ 6 phiên bản ({', '.join(found_versions)}).")

    rows_per_v = df.groupby("version").size().to_dict()
    bad_rows_v = {v: n for v, n in rows_per_v.items() if n != EXPECTED_ROWS_PER_VERSION}
    if bad_rows_v:
        raise ValidationError(
            f"Số dòng mỗi phiên bản không đúng {EXPECTED_ROWS_PER_VERSION}: {bad_rows_v}"
        )

    methods_per_v = df.groupby("version")["method"].nunique().to_dict()
    bad_methods_v = {v: n for v, n in methods_per_v.items() if n != EXPECTED_METHODS_PER_VERSION}
    if bad_methods_v:
        raise ValidationError(
            f"Số phương pháp mỗi phiên bản không đúng {EXPECTED_METHODS_PER_VERSION}: {bad_methods_v}"
        )
    checks_log.append(
        f"PASS: Mỗi phiên bản có đúng {EXPECTED_ROWS_PER_VERSION} dòng và {EXPECTED_METHODS_PER_VERSION} phương pháp."
    )

    dup_mask = df.duplicated(subset=["version", "method", "split", "seed"], keep=False)
    if dup_mask.any():
        dup_sample = df.loc[dup_mask, ["version", "method", "split", "seed"]].head(5).to_dict("records")
        raise ValidationError(
            f"Phát hiện {int(dup_mask.sum())} dòng trùng trên (version, method, split, seed): {dup_sample}"
        )
    checks_log.append("PASS: Không có dòng trùng trên (version, method, split, seed).")

    valid_pair = ((df["split"] == "validation") & (df["month"] == 6)) | (
        (df["split"] == "test") & (df["month"] == 7)
    )
    if not valid_pair.all():
        bad_pairs = df.loc[~valid_pair, ["version", "method", "split", "month"]].head(5).to_dict("records")
        raise ValidationError(f"Cặp (split, month) không hợp lệ: {bad_pairs}")
    checks_log.append("PASS: Cặp (split, month) đúng quy ước (validation+6, test+7).")

    unknown_methods = sorted(set(df["method"].unique()) - set(METHOD_DISPLAY_NAMES.keys()))
    if unknown_methods:
        raise ValidationError(f"Có mã phương pháp chưa khai báo tên hiển thị ở mục 6: {unknown_methods}")
    unknown_suites = sorted(set(df["suite"].unique()) - set(SUITE_DISPLAY_NAMES.keys()))
    if unknown_suites:
        raise ValidationError(f"Có mã họ (suite) chưa khai báo tên hiển thị ở mục 6: {unknown_suites}")
    checks_log.append("PASS: 100% phương pháp và họ đều có tên hiển thị tiếng Việt.")

    return df, checks_log


def aggregate_and_rank(
    df: pd.DataFrame,
    data_dir: Path,
    scenario_map: dict[str, dict[str, Any]],
    skip_ref_check: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[str]]:
    """Implement Section 4 calculation rules and run Section 8 self-checks."""
    checks_log: list[str] = []

    grouped = (
        df.groupby(["version", "suite", "method", "split", "month"], as_index=False)
        .agg(
            ap_mean=("ap", "mean"),
            ap_std=("ap", lambda s: float(s.std(ddof=1))),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", lambda s: float(s.std(ddof=1))),
            recall_mean=("recall_frozen_threshold", "mean"),
            recall_std=("recall_frozen_threshold", lambda s: float(s.std(ddof=1))),
            fpr_mean=("fpr_frozen_threshold", "mean"),
            fpr_std=("fpr_frozen_threshold", lambda s: float(s.std(ddof=1))),
            precision_mean=("precision_frozen_threshold", "mean"),
            precision_std=("precision_frozen_threshold", lambda s: float(s.std(ddof=1))),
            fpr_gap_mean=("fpr_gap_older_minus_younger", "mean"),
            fpr_gap_std=("fpr_gap_older_minus_younger", lambda s: float(s.std(ddof=1))),
            n_seeds=("seed", "nunique"),
            n_rows=("seed", "size"),
        )
    )

    bad_seeds = grouped[
        (grouped["n_seeds"] != EXPECTED_SEEDS_PER_GROUP) | (grouped["n_rows"] != EXPECTED_SEEDS_PER_GROUP)
    ]
    if not bad_seeds.empty:
        raise ValidationError(
            f"Có nhóm không đủ đúng {EXPECTED_SEEDS_PER_GROUP} seed: "
            f"{bad_seeds[['version', 'method', 'split', 'n_seeds']].head(5).to_dict('records')}"
        )
    checks_log.append(
        f"PASS: Tất cả {len(grouped)} nhóm (version, suite, method, split, month) đều có đúng 3 seed."
    )

    summary_ref_path = data_dir / "metrics_summary.csv"
    if summary_ref_path.exists() and not skip_ref_check:
        sref = pd.read_csv(summary_ref_path)
        smerged = grouped.merge(
            sref,
            on=["version", "suite", "method", "split", "month"],
            how="outer",
            suffixes=("_calc", "_ref"),
        )
        if len(smerged) != len(grouped) or len(smerged) != len(sref):
            raise ValidationError(
                f"Số dòng tổng hợp ({len(grouped)}) không khớp metrics_summary.csv ({len(sref)})."
            )
        col_pairs = [
            ("ap_mean_calc", "ap_mean_ref"),
            ("ap_std_calc", "ap_std_ref"),
            ("roc_auc_mean_calc", "roc_auc_mean_ref"),
            ("recall_mean", "recall_frozen_threshold_mean"),
            ("fpr_mean", "fpr_frozen_threshold_mean"),
            ("fpr_gap_mean", "fpr_gap_older_minus_younger_mean"),
        ]
        max_diff_summary = 0.0
        for c_calc, c_ref in col_pairs:
            if c_ref in smerged.columns:
                diff = float((smerged[c_calc] - smerged[c_ref]).abs().max())
                max_diff_summary = max(max_diff_summary, diff)
                if diff >= REF_TOL or math.isnan(diff):
                    raise ValidationError(
                        f"Sai lệch so với metrics_summary.csv ở cột {c_ref}: max_diff={diff:.3e} >= {REF_TOL}"
                    )
        checks_log.append(f"PASS: Khớp metrics_summary.csv (sai lệch lớn nhất = {max_diff_summary:.2e} < 1e-9).")

    val_df = grouped[(grouped["split"] == "validation") & (grouped["month"] == 6)].copy()
    test_df = grouped[(grouped["split"] == "test") & (grouped["month"] == 7)].copy()

    joined = val_df.merge(
        test_df,
        on=["version", "suite", "method"],
        how="outer",
        suffixes=("_m6", "_m7"),
        validate="one_to_one",
    )
    if joined["ap_mean_m6"].isna().any() or joined["ap_mean_m7"].isna().any():
        raise ValidationError("Có phương pháp thiếu dữ liệu tháng 6 hoặc tháng 7 khi nối sau gộp seed.")

    version_rankings: list[pd.DataFrame] = []
    leader_records: list[dict[str, Any]] = []
    validation_leader_check_rows: list[dict[str, Any]] = []

    for v in EXPECTED_VERSIONS:
        sub = joined[joined["version"] == v].copy()
        sub["_is_lsr"] = (sub["suite"] == "lsr").astype(int)
        sub = sub.sort_values(
            by=["ap_mean_m6", "_is_lsr", "suite", "method"],
            ascending=[False, True, True, True],
            kind="mergesort",
        ).reset_index(drop=True)

        ranks: list[int] = []
        current_rank = 1
        tier_anchor = float(sub.loc[0, "ap_mean_m6"])
        for idx, row in sub.iterrows():
            val_ap = float(row["ap_mean_m6"])
            if idx == 0:
                ranks.append(1)
            elif abs(tier_anchor - val_ap) < TIE_TOL:
                ranks.append(current_rank)
            else:
                current_rank += 1
                tier_anchor = val_ap
                ranks.append(current_rank)

        sub["rank_m6"] = ranks
        # Trong cùng một hạng (lệch < TIE_TOL), thứ tự không được phụ thuộc nhiễu float:
        # ưu tiên phương pháp không phải LSR, rồi theo suite và tên phương pháp.
        sub = sub.sort_values(
            by=["rank_m6", "_is_lsr", "suite", "method"],
            kind="mergesort",
        ).reset_index(drop=True)
        rank_counts = sub["rank_m6"].value_counts().to_dict()
        sub["is_tied_m6"] = sub["rank_m6"].map(lambda r: rank_counts[r] > 1)
        sub["display_name"] = sub["method"].map(METHOD_DISPLAY_NAMES)
        sub["suite_display"] = sub["suite"].map(SUITE_DISPLAY_NAMES)

        best_m7_val = float(sub["ap_mean_m7"].max())
        oracle_rows = sub[(best_m7_val - sub["ap_mean_m7"]).abs() < TIE_TOL]
        oracle_primary = oracle_rows.iloc[0]

        leaders = sub[sub["rank_m6"] == 1].copy()
        rank2s = sub[sub["rank_m6"] == 2].copy()
        if leaders.empty or rank2s.empty:
            raise ValidationError(f"Không xác định được hạng 1 hoặc hạng 2 cho {v}.")

        primary = leaders.iloc[0]
        tied_others = leaders.iloc[1:]

        for _, lr in leaders.iterrows():
            validation_leader_check_rows.append(
                {
                    "version": v,
                    "suite": lr["suite"],
                    "method": lr["method"],
                    "ap_mean_month_6": float(lr["ap_mean_m6"]),
                    "ap_mean_month_7": float(lr["ap_mean_m7"]),
                }
            )

        r2_primary = rank2s.iloc[0]
        gap_to_r2 = float(primary["ap_mean_m6"] - r2_primary["ap_mean_m6"])
        near_rank2 = bool(gap_to_r2 < float(primary["ap_std_m6"]))
        regret_m7 = float(oracle_primary["ap_mean_m7"] - primary["ap_mean_m7"])
        if abs(regret_m7) < TIE_TOL:
            regret_m7 = 0.0

        leader_records.append(
            {
                "version": v,
                "scenario": scenario_map[v]["short"],
                "missing": scenario_map[v]["missing"],
                "sampling": scenario_map[v]["sampling"],
                "missing_vi": scenario_map[v].get("missing_vi", ""),
                "sampling_vi": scenario_map[v].get("sampling_vi", ""),
                "purpose": scenario_map[v].get("purpose", ""),
                "leader_method": str(primary["method"]),
                "leader_display_name": str(primary["display_name"]),
                "leader_suite": str(primary["suite"]),
                "leader_suite_display": str(primary["suite_display"]),
                "tied_methods": [str(x) for x in tied_others["method"].tolist()],
                "tied_display_names": [str(x) for x in tied_others["display_name"].tolist()],
                "is_tied": len(tied_others) > 0,
                "ap_m6_mean": float(primary["ap_mean_m6"]),
                "ap_m6_std": float(primary["ap_std_m6"]),
                "ap_m7_mean": float(primary["ap_mean_m7"]),
                "ap_m7_std": float(primary["ap_std_m7"]),
                "roc_auc_m7_mean": float(primary["roc_auc_mean_m7"]),
                "roc_auc_m7_std": float(primary["roc_auc_std_m7"]),
                "recall_m7_mean": float(primary["recall_mean_m7"]),
                "recall_m7_std": float(primary["recall_std_m7"]),
                "fpr_m7_mean": float(primary["fpr_mean_m7"]),
                "fpr_m7_std": float(primary["fpr_std_m7"]),
                "precision_m7_mean": float(primary["precision_mean_m7"]),
                "precision_m7_std": float(primary["precision_std_m7"]),
                "fpr_gap_age_m7_mean": float(primary["fpr_gap_mean_m7"]),
                "fpr_gap_age_m7_std": float(primary["fpr_gap_std_m7"]),
                "rank2_methods": [str(x) for x in rank2s["method"].tolist()],
                "rank2_display_names": [str(x) for x in rank2s["display_name"].tolist()],
                "rank2_ap_m6_mean": float(r2_primary["ap_mean_m6"]),
                "rank2_ap_m6_std": float(r2_primary["ap_std_m6"]),
                "rank2_ap_m7_mean": float(r2_primary["ap_mean_m7"]),
                "gap_to_rank2_m6": gap_to_r2,
                "near_rank2_within_1sd": near_rank2,
                "oracle_best_m7_methods": [str(x) for x in oracle_rows["method"].tolist()],
                "oracle_best_m7_display_names": [str(x) for x in oracle_rows["display_name"].tolist()],
                "oracle_best_m7_ap": float(oracle_primary["ap_mean_m7"]),
                "selection_regret_m7": regret_m7,
                "matches_oracle_m7": regret_m7 < TIE_TOL,
            }
        )

        version_rankings.append(sub.drop(columns=["_is_lsr"]))

    ranked_all = pd.concat(version_rankings, ignore_index=True)

    leaders_ref_path = data_dir / "validation_leaders.csv"
    if leaders_ref_path.exists() and not skip_ref_check:
        lref = pd.read_csv(leaders_ref_path)
        lcalc = pd.DataFrame(validation_leader_check_rows)
        lmerged = lcalc.merge(
            lref,
            on=["version", "suite", "method"],
            how="outer",
            suffixes=("_calc", "_ref"),
        )
        if len(lmerged) != len(lcalc) or len(lmerged) != len(lref):
            missing_in_calc = lmerged[lmerged["ap_mean_month_6_calc"].isna()][["version", "method"]].to_dict("records")
            extra_in_calc = lmerged[lmerged["ap_mean_month_6_ref"].isna()][["version", "method"]].to_dict("records")
            raise ValidationError(
                f"Danh sách phương pháp đứng đầu không khớp validation_leaders.csv! "
                f"Thiếu: {missing_in_calc}; Dư: {extra_in_calc}"
            )
        max_m6 = float((lmerged["ap_mean_month_6_calc"] - lmerged["ap_mean_month_6_ref"]).abs().max())
        max_m7 = float((lmerged["ap_mean_month_7_calc"] - lmerged["ap_mean_month_7_ref"]).abs().max())
        if max_m6 >= REF_TOL or max_m7 >= REF_TOL or math.isnan(max_m6) or math.isnan(max_m7):
            raise ValidationError(
                f"Sai lệch AP so với validation_leaders.csv: max_m6={max_m6:.3e}, max_m7={max_m7:.3e} (ngưỡng {REF_TOL})"
            )
        checks_log.append(
            f"PASS: Khớp tuyệt đối validation_leaders.csv ({len(lcalc)} dòng gồm cả đồng hạng; "
            f"sai lệch lớn nhất T6 = {max_m6:.2e}, T7 = {max_m7:.2e} < 1e-9)."
        )
    else:
        checks_log.append("INFO: Không đối chiếu validation_leaders.csv (file không có hoặc đã bỏ qua).")

    return ranked_all, joined, leader_records, checks_log


CHOSEN_VERSION = "V1"
CHOSEN_METHOD = "lgbm_none"

# Mỗi họ mô hình có một bản không trọng số (đối chứng) và các bản có đánh trọng số mẫu.
WEIGHTING_FAMILIES: list[dict[str, Any]] = [
    {
        "family": "LightGBM",
        "base": "lgbm_none",
        "weighted": [("lgbm_balanced", "Trọng số theo lớp (class weight)")],
    },
    {
        "family": "XGBoost",
        "base": "xgb_none",
        "weighted": [("xgb_weighted", "Cross-entropy có trọng số")],
    },
    {
        "family": "Mạng nơ-ron (MLP)",
        "base": "ce",
        "weighted": [
            ("balanced", "Trọng số nghịch tần suất lớp"),
            ("cb_ce", "Class-balanced (số mẫu hiệu dụng)"),
            ("drw", "Trọng số trễ (DRW)"),
        ],
    },
    {
        "family": "MLP học trọng số (meta)",
        "base": "ce_batch256",
        "weighted": [
            ("lre", "Learning to Reweight (L2RW)"),
            ("mwn", "Meta-Weight-Net"),
        ],
    },
]

OPS_DEFAULTS = {
    "loss_per_fraud_vnd": 5_000_000,
    "review_cost_vnd": 50_000,
    "days_per_month": 30,
}


def load_ops_curve(bi_dir: Path) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Đường cong ngưỡng tháng 6 của mô hình demo (V1 · LightGBM không trọng số, seed 42)."""
    csv_path = bi_dir / "ops" / "threshold_curve_month6.csv"
    json_path = bi_dir / "ops" / "threshold_curve_month6.json"
    if not csv_path.exists() or not json_path.exists():
        raise ValidationError(f"Thiếu đường cong ngưỡng tháng 6: {csv_path}")
    curve = pd.read_csv(csv_path).sort_values("alert_rate")
    info = json.loads(json_path.read_text(encoding="utf-8"))
    rows = [
        {k: float(r[k]) for k in ["threshold", "alert_rate", "recall", "fpr", "precision"]}
        for _, r in curve.iterrows()
    ]
    return rows, info


def _seed_stats(df: pd.DataFrame, version: str, method: str, month: int) -> dict[str, float]:
    sub = df[(df["version"] == version) & (df["method"] == method) & (df["month"] == month)]
    if len(sub) != EXPECTED_SEEDS_PER_GROUP:
        raise ValidationError(f"{version}/{method}/tháng {month}: cần {EXPECTED_SEEDS_PER_GROUP} seed, có {len(sub)}.")
    cols = {
        "ap": "ap",
        "tpr": "recall_frozen_threshold",
        "fpr": "fpr_frozen_threshold",
        "precision": "precision_frozen_threshold",
        "alert_rate": "alert_rate_frozen_threshold",
        "older_fpr": "older_fpr",
        "younger_fpr": "younger_fpr",
        "older_tpr": "older_tpr",
        "younger_tpr": "younger_tpr",
        "fpr_ratio": "fpr_ratio_min_max",
    }
    out: dict[str, float] = {}
    for key, col in cols.items():
        out[key] = float(sub[col].mean())
        out[key + "_sd"] = float(sub[col].std(ddof=1))
    out["older_n"] = int(sub["older_n"].iloc[0])
    out["younger_n"] = int(sub["younger_n"].iloc[0])
    return out


def build_dashboard_payload(
    df: pd.DataFrame,
    ranked_all: pd.DataFrame,
    scenario_map: dict[str, dict[str, Any]],
    eda_data: dict[str, Any],
    ops_curve: list[dict[str, float]],
    ops_info: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Gom số liệu cho 4 trang BI. Mọi con số hiển thị đều tính từ CSV đầu vào."""
    checks: list[str] = []
    parts = eda_data["partitions"]
    test = parts["test"]

    chosen = {
        "version": CHOSEN_VERSION,
        "method": CHOSEN_METHOD,
        "display_name": METHOD_DISPLAY_NAMES[CHOSEN_METHOD],
        "m6": _seed_stats(df, CHOSEN_VERSION, CHOSEN_METHOD, 6),
        "m7": _seed_stats(df, CHOSEN_VERSION, CHOSEN_METHOD, 7),
    }

    # Vị trí của cấu hình đã chọn trong 132 cấu hình theo AP tháng 6 (quy tắc chọn).
    m6_rank = ranked_all.sort_values("ap_mean_m6", ascending=False).reset_index(drop=True)
    best = m6_rank.iloc[0]
    chosen_row = ranked_all[(ranked_all["version"] == CHOSEN_VERSION) & (ranked_all["method"] == CHOSEN_METHOD)].iloc[0]
    gap = float(best["ap_mean_m6"] - chosen_row["ap_mean_m6"])
    if gap > float(chosen_row["ap_std_m6"]):
        raise ValidationError("Cấu hình đã chọn không còn nằm trong 1 độ lệch chuẩn của cấu hình tốt nhất tháng 6.")
    chosen["selection"] = {
        "n_configs": int(len(ranked_all)),
        "best_version": str(best["version"]),
        "best_method": str(best["method"]),
        "best_display_name": METHOD_DISPLAY_NAMES[str(best["method"])],
        "best_ap_m6": float(best["ap_mean_m6"]),
        "gap_to_best_m6": gap,
        "chosen_ap_m6_sd": float(chosen_row["ap_std_m6"]),
    }
    checks.append(
        f"PASS: Cấu hình chọn {CHOSEN_VERSION} · {METHOD_DISPLAY_NAMES[CHOSEN_METHOD]} cách cấu hình tốt nhất tháng 6 "
        f"{gap:.2e} AP (< 1 SD = {float(chosen_row['ap_std_m6']):.2e})."
    )

    comparison: dict[str, list[dict[str, Any]]] = {}
    delta_rows: list[dict[str, Any]] = []
    for v in EXPECTED_VERSIONS:
        families = []
        for fam in WEIGHTING_FAMILIES:
            base = _seed_stats(df, v, fam["base"], 7)
            variants = []
            for method, label in fam["weighted"]:
                w = _seed_stats(df, v, method, 7)
                pooled_sd = ((base["ap_sd"] ** 2 + w["ap_sd"] ** 2) / 2) ** 0.5
                d_ap = w["ap"] - base["ap"]
                verdict = "up" if d_ap > pooled_sd else ("down" if d_ap < -pooled_sd else "flat")
                variants.append({"method": method, "label": label, "stats": w, "d_ap": d_ap, "pooled_sd": pooled_sd, "verdict": verdict})
                delta_rows.append({"version": v, "family": fam["family"], "method": method, "label": label, "d_ap": d_ap, "verdict": verdict})
            families.append({"family": fam["family"], "base_method": fam["base"], "base_label": "Không trọng số", "base": base, "variants": variants})
        comparison[v] = families

    verdict_counts = {k: sum(1 for r in delta_rows if r["verdict"] == k) for k in ["up", "flat", "down"]}
    v1_counts = {k: sum(1 for r in delta_rows if r["verdict"] == k and r["version"] == "V1") for k in ["up", "flat", "down"]}
    checks.append(
        f"PASS: So sánh {len(delta_rows)} cặp có/không trọng số × 6 phiên bản "
        f"(tăng rõ {verdict_counts['up']}, ngang {verdict_counts['flat']}, giảm rõ {verdict_counts['down']})."
    )

    # Cấu hình có trọng số tốt nhất ở mỗi phiên bản so với cấu hình đã chọn (tháng 7).
    best_weighted = []
    for v in EXPECTED_VERSIONS:
        cands = [(var["stats"]["ap"], var["method"]) for fam in comparison[v] for var in fam["variants"]]
        ap, method = max(cands)
        best_weighted.append({"version": v, "method": method, "display_name": METHOD_DISPLAY_NAMES[method], "ap": ap})

    scenarios = [
        {
            "version": v,
            "missing": scenario_map[v].get("missing_vi", scenario_map[v]["missing"]),
            "sampling": scenario_map[v].get("sampling_vi", scenario_map[v]["sampling"]),
            "short": scenario_map[v]["short"],
        }
        for v in EXPECTED_VERSIONS
    ]

    m7_info = ops_info["month7_at_frozen_threshold"]
    payload = {
        "data": {
            "total_rows": eda_data["total_rows"],
            "total_fraud": eda_data["total_fraud"],
            "fraud_rate": eda_data["fraud_rate"],
            "total_features": eda_data["total_features"],
            "monthly": eda_data["monthly"],
            "missing": eda_data["missing"],
            "partitions": parts,
        },
        "test": {"rows": test["rows"], "fraud": test["positive"], "legit": test["negative"]},
        "validation": {"rows": parts["validation"]["rows"], "fraud": parts["validation"]["positive"]},
        "chosen": chosen,
        "comparison": comparison,
        "delta_rows": delta_rows,
        "verdict_counts": verdict_counts,
        "v1_counts": v1_counts,
        "best_weighted": best_weighted,
        "scenarios": scenarios,
        "versions": EXPECTED_VERSIONS,
        "ops": {
            "curve": ops_curve,
            "frozen_threshold": float(ops_info["frozen_threshold"]),
            "max_fpr": float(ops_info["max_fpr"]),
            "seed": int(ops_info["seed"]),
            "month7_seed": {k: int(m7_info[k]) for k in ["n", "fraud", "alerts", "caught", "missed", "false_alerts"]},
            **OPS_DEFAULTS,
        },
    }
    return payload, checks


TEMPLATE_PATH = Path(__file__).with_name("dashboard_template.html")



def write_leaders_csv(leader_records: list[dict[str, Any]], out_path: Path) -> None:
    """Export full-precision leaders.csv (1 row per version) for handover."""
    rows = []
    for r in leader_records:
        rows.append(
            {
                "version": r["version"],
                "scenario": r["scenario"],
                "leader_method": r["leader_method"],
                "leader_display_name": r["leader_display_name"],
                "leader_suite": r["leader_suite"],
                "is_tied": r["is_tied"],
                "tied_methods": "; ".join(r["tied_methods"]),
                "tied_display_names": "; ".join(r["tied_display_names"]),
                "ap_m6_mean": r["ap_m6_mean"],
                "ap_m6_std": r["ap_m6_std"],
                "ap_m7_mean": r["ap_m7_mean"],
                "ap_m7_std": r["ap_m7_std"],
                "roc_auc_m7_mean": r["roc_auc_m7_mean"],
                "roc_auc_m7_std": r["roc_auc_m7_std"],
                "recall_m7_mean": r["recall_m7_mean"],
                "recall_m7_std": r["recall_m7_std"],
                "fpr_m7_mean": r["fpr_m7_mean"],
                "fpr_m7_std": r["fpr_m7_std"],
                "precision_m7_mean": r["precision_m7_mean"],
                "precision_m7_std": r["precision_m7_std"],
                "fpr_gap_age_m7_mean": r["fpr_gap_age_m7_mean"],
                "fpr_gap_age_m7_std": r["fpr_gap_age_m7_std"],
                "rank2_method": " = ".join(r["rank2_methods"]),
                "rank2_display_name": " = ".join(r["rank2_display_names"]),
                "rank2_ap_m6_mean": r["rank2_ap_m6_mean"],
                "rank2_ap_m6_std": r["rank2_ap_m6_std"],
                "gap_to_rank2_m6": r["gap_to_rank2_m6"],
                "near_rank2_within_1sd": r["near_rank2_within_1sd"],
                "oracle_best_m7_method": " = ".join(r["oracle_best_m7_methods"]),
                "oracle_best_m7_display_name": " = ".join(r["oracle_best_m7_display_names"]),
                "oracle_best_m7_ap": r["oracle_best_m7_ap"],
                "selection_regret_m7": r["selection_regret_m7"],
            }
        )
    out_df = pd.DataFrame(rows)
    if len(out_df) != len(EXPECTED_VERSIONS):
        raise ValidationError(f"leaders.csv phải có đúng {len(EXPECTED_VERSIONS)} dòng, hiện có {len(out_df)}.")
    out_df.to_csv(out_path, index=False, encoding="utf-8")


def write_dashboard_html(payload: dict[str, Any], out_path: Path) -> None:
    """Embed computed JSON payload cleanly into self-contained bi_dashboard.html."""
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if "__BI_DATA_JSON__" not in template:
        raise ValidationError(f"Template thiếu chỗ chèn dữ liệu: {TEMPLATE_PATH}")
    rendered = template.replace("__BI_DATA_JSON__", safe_json)
    out_path.write_text(rendered, encoding="utf-8")


def print_verification_report(
    leader_records: list[dict[str, Any]],
    checks_log: list[str],
    out_html: Path,
    out_csv: Path,
) -> None:
    """Print Section 8 self-check summary and verification table to stdout."""
    print("=" * 88)
    print("KIỂM TRA DỮ LIỆU & TÍNH TOÁN (MỤC 4 & MỤC 8)")
    print("=" * 88)
    for line in checks_log:
        print(f"  - {line}")

    print("\nBẢNG ĐỐI CHIẾU PHƯƠNG PHÁP ĐỨNG ĐẦU (làm tròn 4 chữ số thập phân):")
    header = f"{'PB':<4} {'Phương pháp đứng đầu tháng 6':<46} {'AP T6':>8} {'AP T7':>8}  {'Hạng 2 tháng 6 (AP)'}"
    print(header)
    print("-" * len(header) + "-" * 32)
    for r in leader_records:
        leader_str = r["leader_display_name"]
        if r["is_tied"]:
            leader_str += " = " + " = ".join(r["tied_display_names"]) + " (đồng hạng)"
        r2_str = " = ".join(r["rank2_display_names"]) + f" ({fmt_vn(r['rank2_ap_m6_mean'], 5)})"
        print(
            f"{r['version']:<4} {leader_str:<46} "
            f"{fmt_vn(r['ap_m6_mean'], 4):>8} {fmt_vn(r['ap_m7_mean'], 4):>8}  {r2_str}"
        )

    print("\nSẢN PHẨM ĐÃ XUẤT:")
    print(f"  - Dashboard HTML: {out_html}")
    print(f"  - Leaders CSV   : {out_csv}")
    print("=" * 88)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dựng dashboard BI tự chứa 4 trang (bi_dashboard.html) và leaders.csv từ data_versions/bi_metrics.csv."
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Thư mục data_versions chứa bi_metrics.csv (tự động đọc thêm eda/ ở thư mục cha nếu có).",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Thư mục xuất bi_dashboard.html và leaders.csv.",
    )
    parser.add_argument(
        "--skip-ref-check",
        action="store_true",
        help="Bỏ qua đối chiếu với validation_leaders.csv và metrics_summary.csv.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    data_dir: Path = args.data.resolve()
    out_dir: Path = args.out.resolve()

    try:
        if not data_dir.exists() or not data_dir.is_dir():
            raise ValidationError(f"Thư mục dữ liệu không tồn tại: {data_dir}")

        df, raw_checks = load_and_validate_raw(data_dir)
        scenario_map, sampling_records = build_scenario_descriptions(data_dir, EXPECTED_VERSIONS)
        eda_data = load_eda_data(data_dir)
        ranked_all, _joined, leader_records, calc_checks = aggregate_and_rank(
            df=df,
            data_dir=data_dir,
            scenario_map=scenario_map,
            skip_ref_check=args.skip_ref_check,
        )
        ops_curve, ops_info = load_ops_curve(Path(__file__).resolve().parent)
        payload, payload_checks = build_dashboard_payload(
            df, ranked_all, scenario_map, eda_data, ops_curve, ops_info
        )
        calc_checks = calc_checks + payload_checks

        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / "leaders.csv"
        out_html = out_dir / "bi_dashboard.html"

        write_leaders_csv(leader_records, out_csv)
        write_dashboard_html(payload, out_html)

        eda_note = (
            f"PASS: Đã nạp dữ liệu EDA (tháng: {len(eda_data['monthly'])}, biến thiếu: {eda_data['missing_feature_count']}/{eda_data['total_features']})."
            if eda_data["has_monthly"] or eda_data["has_missing"]
            else "INFO: Không có thư mục eda/ đi kèm (Tab 1 hiển thị bảng V1–V6 tiêu chuẩn)."
        )
        all_checks = raw_checks + calc_checks + [
            eda_note,
            f"PASS: Xuất leaders.csv ({len(leader_records)} dòng) và bi_dashboard.html ({out_html.stat().st_size:,} byte).",
        ]
        print_verification_report(leader_records, all_checks, out_html, out_csv)
        return 0
    except ValidationError as exc:
        print(f"[LỖI KIỂM TRA] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[LỖI KHÔNG MONG ĐỢI] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
