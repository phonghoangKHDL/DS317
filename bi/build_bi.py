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


def build_methods_catalog_payload(
    ranked_all: pd.DataFrame, leader_records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Assemble detailed 5-suite & 22-method catalog enriched with real CSV metrics."""
    # Track which versions each method won (including tied winners)
    won_versions_map: dict[str, list[str]] = {}
    for rec in leader_records:
        for m in [rec["leader_method"], *rec["tied_methods"]]:
            won_versions_map.setdefault(m, []).append(rec["version"])

    suites_list: list[dict[str, Any]] = []
    suite_chart_rows: list[dict[str, Any]] = []

    for s_key in SUITE_ORDER:
        sub_s = ranked_all[ranked_all["suite"] == s_key]
        if sub_s.empty:
            continue

        best_row_s = sub_s.loc[sub_s["ap_mean_m7"].idxmax()]
        mean_m7_s = float(sub_s["ap_mean_m7"].mean())
        methods_in_suite = []

        # Order methods cleanly in defined display order
        ordered_methods = [m for m in METHOD_DISPLAY_NAMES if m in set(sub_s["method"].unique())]
        for m_key in ordered_methods:
            sub_m = sub_s[sub_s["method"] == m_key]
            best_m = sub_m.loc[sub_m["ap_mean_m7"].idxmax()]
            mean_m7_m = float(sub_m["ap_mean_m7"].mean())
            meta_m = METHOD_CATALOG.get(m_key, {"role": "Cấu hình", "desc": ""})
            methods_in_suite.append(
                {
                    "method": m_key,
                    "display_name": METHOD_DISPLAY_NAMES[m_key],
                    "suite": s_key,
                    "suite_display": SUITE_DISPLAY_NAMES[s_key],
                    "role": meta_m["role"],
                    "desc": meta_m["desc"],
                    "best_ap_m7": float(best_m["ap_mean_m7"]),
                    "best_version": str(best_m["version"]),
                    "mean_ap_m7": mean_m7_m,
                    "won_versions": won_versions_map.get(m_key, []),
                }
            )

        s_meta = SUITE_META[s_key]
        suites_list.append(
            {
                "suite": s_key,
                "display_name": SUITE_DISPLAY_NAMES[s_key],
                "backbone": s_meta["backbone"],
                "tag": s_meta["tag"],
                "source": s_meta["source"],
                "summary": s_meta["summary"],
                "note": s_meta["note"],
                "method_count": len(methods_in_suite),
                "best_ap_m7": float(best_row_s["ap_mean_m7"]),
                "best_method_display": METHOD_DISPLAY_NAMES[str(best_row_s["method"])],
                "best_version": str(best_row_s["version"]),
                "mean_ap_m7": mean_m7_s,
                "is_tree_suite": s_key in {"lightgbm", "xgboost", "lsr"},
                "methods": methods_in_suite,
            }
        )
        suite_chart_rows.append(
            {
                "suite": s_key,
                "display_name": SUITE_DISPLAY_NAMES[s_key],
                "best_ap_m7": float(best_row_s["ap_mean_m7"]),
                "best_method_display": METHOD_DISPLAY_NAMES[str(best_row_s["method"])],
                "best_version": str(best_row_s["version"]),
                "mean_ap_m7": mean_m7_s,
                "is_top_tier": s_key in {"lightgbm", "xgboost", "lsr"},
            }
        )

    suite_chart_rows.sort(key=lambda x: x["best_ap_m7"])
    return {
        "suites": suites_list,
        "suite_chart": suite_chart_rows,
        "total_methods": EXPECTED_METHODS_PER_VERSION,
        "total_suites": len(suites_list),
        "total_runs": EXPECTED_TOTAL_ROWS // 2,
    }


def generate_dynamic_insights(
    leader_records: list[dict[str, Any]],
    ranked_all: pd.DataFrame,
    sampling_records: list[dict[str, Any]],
    eda_data: dict[str, Any],
    methods_data: dict[str, Any],
) -> dict[str, str]:
    """Generate friendly, plain-Vietnamese conclusions dynamically from CSV data."""
    best_leader = max(leader_records, key=lambda r: r["ap_m7_mean"])
    worst_leader = min(leader_records, key=lambda r: r["ap_m7_mean"])

    smote_group = [r for r in leader_records if r["sampling"] == "smotenc"]
    non_smote_group = [r for r in leader_records if r["sampling"] != "smotenc"]

    all_trees = all(is_tree_method(r["leader_method"]) for r in leader_records)
    tree_count = sum(1 for r in leader_records if is_tree_method(r["leader_method"]))
    n_versions = len(leader_records)

    if smote_group and non_smote_group:
        ns_min = min(r["ap_m7_mean"] for r in non_smote_group)
        ns_max = max(r["ap_m7_mean"] for r in non_smote_group)
        ns_mean = sum(r["ap_m7_mean"] for r in non_smote_group) / len(non_smote_group)
        sm_min = min(r["ap_m7_mean"] for r in smote_group)
        sm_max = max(r["ap_m7_mean"] for r in smote_group)
        drop_min = ns_mean - sm_max
        drop_max = ns_mean - sm_min

        ns_labels = (
            f"{non_smote_group[0]['version']}–{non_smote_group[-1]['version']}"
            if len(non_smote_group) > 1
            else non_smote_group[0]["version"]
        )
        sm_labels = ", ".join(r["version"] for r in smote_group)

        if (ns_max - ns_min) < 0.01 and drop_min > 0.01:
            bar_title = (
                f"{ns_labels} ngang sức ({fmt_vn(ns_min, 3)}–{fmt_vn(ns_max, 3)}); "
                f"sinh mẫu SMOTENC ({sm_labels}) làm AP tháng 7 giảm {fmt_vn(drop_min, 2)}–{fmt_vn(drop_max, 2)}"
            )
            page_summary = (
                f"{'Các mô hình cây (LightGBM, XGBoost) dẫn đầu cả ' + str(n_versions) + ' phiên bản.' if all_trees else f'Mô hình cây dẫn đầu {tree_count}/{n_versions} phiên bản.'} "
                f"Nhóm {ns_labels} cho hiệu quả tháng 7 tương đương nhau — nhỉnh nhất ở {best_leader['version']} ({best_leader['leader_display_name']}), "
                f"trong khi sinh mẫu nhân tạo SMOTENC ({sm_labels}) khiến điểm phát hiện gian lận giảm rõ rệt."
            )
        elif drop_max < -0.005:
            bar_title = (
                f"SMOTENC ({sm_labels}) cải thiện AP tháng 7 lên {fmt_vn(sm_min, 3)}–{fmt_vn(sm_max, 3)} "
                f"so với {ns_labels} ({fmt_vn(ns_min, 3)}–{fmt_vn(ns_max, 3)})"
            )
            page_summary = (
                f"{best_leader['version']} ({best_leader['leader_display_name']}) đạt AP tháng 7 cao nhất ({fmt_vn(best_leader['ap_m7_mean'], 3)}); "
                f"nhóm SMOTENC vượt trội các phiên bản còn lại."
            )
        else:
            bar_title = (
                f"AP tháng 7 các phiên bản dao động {fmt_vn(worst_leader['ap_m7_mean'], 3)}–{fmt_vn(best_leader['ap_m7_mean'], 3)}, "
                f"cao nhất ở {best_leader['version']}"
            )
            page_summary = (
                f"{best_leader['version']} ({best_leader['leader_display_name']}) đạt AP tháng 7 cao nhất ({fmt_vn(best_leader['ap_m7_mean'], 3)}), "
                f"thấp nhất ở {worst_leader['version']} ({fmt_vn(worst_leader['ap_m7_mean'], 3)})."
            )
    else:
        bar_title = (
            f"AP tháng 7 dao động {fmt_vn(worst_leader['ap_m7_mean'], 3)}–{fmt_vn(best_leader['ap_m7_mean'], 3)}, "
            f"cao nhất ở {best_leader['version']}"
        )
        page_summary = (
            f"{best_leader['version']} ({best_leader['leader_display_name']}) đạt AP tháng 7 cao nhất ({fmt_vn(best_leader['ap_m7_mean'], 3)})."
        )

    if all_trees:
        cards_title = (
            f"Cả {n_versions} phiên bản đều gọi tên mô hình cây — "
            f"{best_leader['version']} ({best_leader['leader_display_name']}) dẫn đầu tháng 7"
        )
    else:
        cards_title = (
            f"{best_leader['version']} ({best_leader['leader_display_name']}) đạt hiệu quả tháng 7 cao nhất "
            f"trong {n_versions} phiên bản"
        )

    tree_wins_all_v = True
    min_tree_advantage = float("inf")
    for v in EXPECTED_VERSIONS:
        sub_v = ranked_all[ranked_all["version"] == v]
        best_tree = float(sub_v[sub_v["method"].isin(TREE_METHODS)]["ap_mean_m7"].max())
        best_nn = float(sub_v[~sub_v["method"].isin(TREE_METHODS)]["ap_mean_m7"].max())
        adv = best_tree - best_nn
        min_tree_advantage = min(min_tree_advantage, adv)
        if adv <= 0:
            tree_wins_all_v = False

    if tree_wins_all_v:
        heatmap_title = (
            f"Nhóm mô hình cây vượt trội mạng nơ-ron (MLP) trên cả {n_versions} phiên bản "
            f"(cách biệt tối thiểu {fmt_vn(min_tree_advantage, 3)} AP tháng 7)"
        )
    else:
        heatmap_title = "Bản đồ nhiệt AP tháng 7 của 22 phương pháp trên cả 6 phiên bản"

    exact_matches = sum(1 for r in leader_records if r["matches_oracle_m7"])
    max_regret_rec = max(leader_records, key=lambda r: r["selection_regret_m7"])
    max_regret = max_regret_rec["selection_regret_m7"]
    if exact_matches == n_versions:
        regret_title = (
            f"Chọn bằng tháng 6 khớp hoàn toàn phương pháp tốt nhất tháng 7 ở cả {n_versions}/{n_versions} phiên bản"
        )
    else:
        regret_title = (
            f"Chọn bằng tháng 6 khớp tối ưu ở {exact_matches}/{n_versions} phiên bản — "
            f"nếu lệch chỉ thiệt tối đa {fmt_vn(max_regret, 3)} AP (tại {max_regret_rec['version']})"
        )

    sampling_title = "Tăng cường dữ liệu nhân nhiều lần số hồ sơ gian lận trong tập huấn luyện"
    if sampling_records:
        augmented = [r for r in sampling_records if r["fraud_added"] > 0]
        if augmented:
            max_mult = max(r["fraud_after"] / r["fraud_before"] for r in augmented if r["fraud_before"] > 0)
            min_mult = min(r["fraud_after"] / r["fraud_before"] for r in augmented if r["fraud_before"] > 0)
            aug_versions = ", ".join(r["version"] for r in augmented)
            best_is_unaug = best_leader["sampling"] == "none"
            tail = (
                "nhưng dữ liệu không tăng cường vẫn đạt điểm cao nhất"
                if best_is_unaug
                else f"với kết quả cao nhất thuộc về {best_leader['version']}"
            )
            if abs(max_mult - min_mult) > 0.5:
                sampling_title = (
                    f"{aug_versions} tăng gấp {fmt_vn(min_mult, 1)}–{fmt_vn(max_mult, 1)} lần mẫu gian lận, {tail}"
                )
            else:
                sampling_title = f"{aug_versions} tăng gấp {fmt_vn(max_mult, 1)} lần mẫu gian lận, {tail}"

    # Tab 1 (Dataset) dynamic headlines
    if eda_data["has_monthly"]:
        monthly = eda_data["monthly"]
        min_m = min(monthly, key=lambda x: x["fraud_share"])
        max_m = max(monthly, key=lambda x: x["fraud_share"])
        dataset_summary = (
            f"Bộ dữ liệu Bank Account Fraud (BAF Base) gồm {fmt_int_vn(eda_data['total_rows'])} hồ sơ mở tài khoản "
            f"trải dài {len(monthly)} tháng, trong đó gian lận chỉ chiếm {fmt_vn(eda_data['fraud_rate'] * 100, 1)}% "
            f"({fmt_int_vn(eda_data['total_fraud'])} hồ sơ) và có {eda_data['missing_feature_count']} biến chứa giá trị thiếu — "
            f"tạo tiền đề cho 6 kịch bản tiền xử lý V1–V6."
        )
        monthly_title = (
            f"Tỷ lệ gian lận tăng dần từ {fmt_vn(min_m['fraud_share'] * 100, 1)}% (tháng {min_m['month']}) "
            f"lên {fmt_vn(max_m['fraud_share'] * 100, 1)}% ở tháng {max_m['month']} — dữ liệu có dịch chuyển theo thời gian"
        )
    else:
        dataset_summary = (
            "Bộ dữ liệu Bank Account Fraud (BAF Base) mô phỏng bài toán phát hiện gian lận mở tài khoản ngân hàng "
            "với mất cân bằng lớp rất nặng (~1,1% gian lận) và được chia theo thời gian thành 6 phiên bản tiền xử lý V1–V6."
        )
        monthly_title = "Phân phối gian lận theo tháng"

    if eda_data["has_missing"]:
        heavy_missing = [x for x in eda_data["missing"] if x["missing_share"] >= 0.2]
        if heavy_missing:
            hm_min = min(x["missing_share"] for x in heavy_missing) * 100
            hm_max = max(x["missing_share"] for x in heavy_missing) * 100
            missing_title = (
                f"{len(heavy_missing)} biến đầu thiếu rất nhiều ({fmt_vn(hm_min, 1)}%–{fmt_vn(hm_max, 1)}%), "
                f"còn {eda_data['zero_missing_features']}/{eda_data['total_features']} biến đầy đủ 100%"
            )
        else:
            missing_title = f"Có {eda_data['missing_feature_count']}/{eda_data['total_features']} biến chứa giá trị thiếu"
    else:
        missing_title = "Tỷ lệ giá trị thiếu theo đặc trưng"

    # Tab 2 (Methods) dynamic headlines
    sc = methods_data["suite_chart"]
    top_suite = sc[-1] if sc else None
    low_suite = sc[0] if sc else None
    methods_summary = (
        f"Nhóm thử nghiệm công bằng {methods_data['total_methods']} cấu hình thuộc {methods_data['total_suites']} họ phương pháp "
        f"trên cả {n_versions} phiên bản dữ liệu và 3 seed (tổng cộng {methods_data['total_runs']} lượt huấn luyện) "
        f"để tìm hướng xử lý mất cân bằng hiệu quả nhất."
    )
    if top_suite and low_suite:
        suite_compare_title = (
            f"Ba họ dùng cây quyết định (đỉnh {top_suite['display_name']}: {fmt_vn(top_suite['best_ap_m7'], 3)}) "
            f"vượt rõ hai họ mạng nơ-ron (từ {fmt_vn(low_suite['best_ap_m7'], 3)})"
        )
    else:
        suite_compare_title = "Hiệu quả AP tháng 7 cao nhất của từng họ phương pháp"

    return {
        "page_summary": page_summary,
        "cards_title": cards_title,
        "bar_title": bar_title,
        "heatmap_title": heatmap_title,
        "regret_title": regret_title,
        "sampling_title": sampling_title,
        "dataset_summary": dataset_summary,
        "monthly_title": monthly_title,
        "missing_title": missing_title,
        "methods_summary": methods_summary,
        "suite_compare_title": suite_compare_title,
    }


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


def build_dashboard_payload(
    leader_records: list[dict[str, Any]],
    ranked_all: pd.DataFrame,
    sampling_records: list[dict[str, Any]],
    eda_data: dict[str, Any],
    methods_data: dict[str, Any],
    insights: dict[str, str],
) -> dict[str, Any]:
    """Assemble clean JSON payload embedded inside bi_dashboard.html."""
    rankings_by_version: dict[str, list[dict[str, Any]]] = {}
    for v in EXPECTED_VERSIONS:
        sub = ranked_all[ranked_all["version"] == v]
        rows = []
        for _, r in sub.iterrows():
            rows.append(
                {
                    "rank": int(r["rank_m6"]),
                    "is_tied": bool(r["is_tied_m6"]),
                    "method": str(r["method"]),
                    "display_name": str(r["display_name"]),
                    "suite": str(r["suite"]),
                    "suite_display": str(r["suite_display"]),
                    "ap_m6_mean": float(r["ap_mean_m6"]),
                    "ap_m6_std": float(r["ap_std_m6"]),
                    "ap_m7_mean": float(r["ap_mean_m7"]),
                    "ap_m7_std": float(r["ap_std_m7"]),
                    "roc_auc_m7_mean": float(r["roc_auc_mean_m7"]),
                    "recall_m7_mean": float(r["recall_mean_m7"]),
                    "fpr_m7_mean": float(r["fpr_mean_m7"]),
                    "precision_m7_mean": float(r["precision_mean_m7"]),
                    "fpr_gap_m7_mean": float(r["fpr_gap_mean_m7"]),
                }
            )
        rankings_by_version[v] = rows

    method_order_df = (
        ranked_all.groupby(["method", "display_name", "suite_display"], as_index=False)["ap_mean_m7"]
        .mean()
        .sort_values(by=["ap_mean_m7", "method"], ascending=[True, True])
        .reset_index(drop=True)
    )
    heatmap_methods = [
        {
            "method": str(r["method"]),
            "display_name": str(r["display_name"]),
            "suite_display": str(r["suite_display"]),
        }
        for _, r in method_order_df.iterrows()
    ]
    method_idx_map = {m["method"]: i for i, m in enumerate(heatmap_methods)}
    version_idx_map = {v: i for i, v in enumerate(EXPECTED_VERSIONS)}

    heatmap_cells = []
    for _, r in ranked_all.iterrows():
        heatmap_cells.append(
            {
                "x": version_idx_map[str(r["version"])],
                "y": method_idx_map[str(r["method"])],
                "version": str(r["version"]),
                "display_name": str(r["display_name"]),
                "suite_display": str(r["suite_display"]),
                "rank_m6": int(r["rank_m6"]),
                "ap_m7_mean": float(r["ap_mean_m7"]),
                "ap_m7_std": float(r["ap_std_m7"]),
                "ap_m6_mean": float(r["ap_mean_m6"]),
                "recall_m7_mean": float(r["recall_mean_m7"]),
                "fpr_m7_mean": float(r["fpr_mean_m7"]),
            }
        )

    best_m7_version = max(leader_records, key=lambda r: r["ap_m7_mean"])["version"]
    max_leader_m7 = max(r["ap_m7_mean"] for r in leader_records)

    return {
        "versions": EXPECTED_VERSIONS,
        "best_m7_version": best_m7_version,
        "max_leader_m7": float(max_leader_m7),
        "insights": insights,
        "eda": eda_data,
        "methods_catalog": methods_data,
        "leaders": leader_records,
        "rankings": rankings_by_version,
        "heatmap": {
            "versions": EXPECTED_VERSIONS,
            "methods": heatmap_methods,
            "cells": heatmap_cells,
            "min_ap": float(ranked_all["ap_mean_m7"].min()),
            "max_ap": float(ranked_all["ap_mean_m7"].max()),
        },
        "sampling": sampling_records,
        "default_version": EXPECTED_VERSIONS[0],
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DS317 · Dashboard BI Phát hiện gian lận ngân hàng (BAF Base)</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
  <style>
    :root {
      /* 1 meaningful banking-teal accent + warm refined neutrals */
      --accent: #0E6B6E;
      --accent-hover: #0A5255;
      --accent-soft: #EDF7F7;
      --accent-tint: #D7EEEE;
      --accent-border: #B3DADA;

      --bg: #F5F6F3;
      --surface: #FFFFFF;
      --surface-subtle: #F8F9F7;
      --border: #E5E8E4;
      --border-strong: #D0D6D1;
      --text: #182026;
      --text-secondary: #495660;
      --text-muted: #6C7882;
      --bar-muted: #A6B4BC;

      /* Strictly 3 font sizes: large, regular, caption */
      --fs-lg: 1.8125rem;   /* 29px: KPI hero numbers & page title */
      --fs-base: 0.9375rem; /* 15px: headings, method names, body, table cells */
      --fs-sm: 0.8rem;      /* 12.8px: captions, badges, hints, footnotes */

      --radius: 14px;
      --radius-sm: 10px;
      --shadow-card: 0 1px 2px rgba(24, 32, 38, 0.04), 0 6px 20px rgba(24, 32, 38, 0.035);
      --shadow-hover: 0 4px 12px rgba(14, 107, 110, 0.08), 0 10px 26px rgba(24, 32, 38, 0.06);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: 'Be Vietnam Pro', 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      font-size: var(--fs-base);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
      overflow-x: hidden;
    }

    .top-bar {
      height: 4px;
      background: var(--accent);
      width: 100%;
    }

    /* Sticky header + 3-tab navigation */
    .app-header {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 100;
    }

    .header-inner {
      max-width: 1120px;
      margin: 0 auto;
      padding: 18px 24px 0;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .header-top {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 18px;
    }

    .hero-meta {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }

    .brand-pill {
      display: inline-flex;
      align-items: center;
      font-size: var(--fs-sm);
      font-weight: 600;
      color: var(--accent);
      background: var(--accent-soft);
      border: 1px solid var(--accent-border);
      border-radius: 999px;
      padding: 3px 12px;
    }

    .context-tag {
      font-size: var(--fs-sm);
      color: var(--text-muted);
    }

    .page-title {
      font-size: var(--fs-lg);
      font-weight: 700;
      line-height: 1.25;
      color: var(--text);
      letter-spacing: -0.02em;
    }

    /* Main Tabs */
    .main-tabs {
      display: flex;
      gap: 6px;
      overflow-x: auto;
      scrollbar-width: none;
    }

    .main-tabs::-webkit-scrollbar {
      display: none;
    }

    .main-tab-btn {
      border: none;
      background: transparent;
      color: var(--text-muted);
      font-family: inherit;
      font-size: var(--fs-base);
      font-weight: 600;
      padding: 12px 18px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border-bottom: 3px solid transparent;
      white-space: nowrap;
      transition: color 0.14s ease, border-color 0.14s ease;
    }

    .main-tab-btn:hover {
      color: var(--text);
    }

    .main-tab-btn.active {
      color: var(--accent);
      border-bottom-color: var(--accent);
    }

    .tab-num {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 22px;
      height: 22px;
      border-radius: 50%;
      font-size: var(--fs-sm);
      font-weight: 700;
      background: #EFF1EE;
      color: var(--text-secondary);
    }

    .main-tab-btn.active .tab-num {
      background: var(--accent);
      color: #FFFFFF;
    }

    /* Page container & Tab panels */
    .page {
      max-width: 1120px;
      width: 100%;
      margin: 0 auto;
      padding: 32px 24px 64px;
    }

    .tab-panel {
      display: none;
      flex-direction: column;
      gap: 32px;
    }

    .tab-panel.active {
      display: flex;
    }

    .tab-panel > * {
      min-width: 0;
      max-width: 100%;
    }

    /* Shared editorial blocks */
    .summary-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: var(--radius);
      padding: 18px 22px;
      box-shadow: var(--shadow-card);
      display: flex;
      align-items: flex-start;
      gap: 14px;
    }

    .summary-icon {
      width: 34px;
      height: 34px;
      border-radius: 50%;
      background: var(--accent-soft);
      color: var(--accent);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
      margin-top: 1px;
    }

    .summary-text {
      font-size: var(--fs-base);
      font-weight: 500;
      color: var(--text);
      line-height: 1.6;
    }

    .guide-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 24px;
      margin-top: -16px;
      padding: 0 2px;
    }

    .guide-item {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: var(--fs-sm);
      color: var(--text-muted);
    }

    .guide-item svg {
      color: var(--accent);
      flex-shrink: 0;
    }

    .section {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 28px 32px;
      box-shadow: var(--shadow-card);
      display: flex;
      flex-direction: column;
      gap: 20px;
    }

    .section-bare {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    .section-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }

    .section-title {
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--text);
      line-height: 1.45;
    }

    .section-caption {
      font-size: var(--fs-sm);
      color: var(--text-muted);
      margin-top: 3px;
    }

    /* Tab 1: Dataset KPI Grid & Split Timeline */
    .kpi-grid-4 {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
    }

    .stat-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px;
      box-shadow: var(--shadow-card);
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .stat-label {
      font-size: var(--fs-sm);
      color: var(--text-muted);
      font-weight: 500;
    }

    .stat-value {
      font-size: var(--fs-lg);
      font-weight: 700;
      color: var(--accent);
      line-height: 1.15;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
    }

    .stat-sub {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
    }

    /* Temporal Split Bar */
    .split-bar {
      display: flex;
      height: 14px;
      border-radius: 999px;
      overflow: hidden;
      background: #EEF0EC;
      gap: 3px;
    }

    .split-seg-train { background: #B8C4CA; }
    .split-seg-val { background: #4C9597; }
    .split-seg-test { background: var(--accent); }

    .split-cards {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }

    .split-card {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .split-card-head {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--text);
    }

    .split-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      flex-shrink: 0;
    }

    .split-card-num {
      font-size: var(--fs-base);
      font-weight: 600;
      color: var(--accent);
      font-variant-numeric: tabular-nums;
    }

    .split-card-desc {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
    }

    /* Tab 2: Pillars & Method Catalog */
    .pillars-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 16px;
    }

    .pillar-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px;
      box-shadow: var(--shadow-card);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .pillar-icon {
      width: 34px;
      height: 34px;
      border-radius: 9px;
      background: var(--accent-soft);
      color: var(--accent);
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }

    .pillar-title {
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--text);
    }

    .pillar-desc {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
      line-height: 1.55;
    }

    .suite-filters {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .suite-filter-btn {
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text-secondary);
      font-family: inherit;
      font-size: var(--fs-sm);
      font-weight: 600;
      padding: 7px 14px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.14s ease;
    }

    .suite-filter-btn:hover {
      border-color: var(--accent);
      color: var(--accent);
    }

    .suite-filter-btn.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #FFFFFF;
    }

    .suites-list {
      display: flex;
      flex-direction: column;
      gap: 24px;
    }

    .suite-block {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 24px 28px;
      box-shadow: var(--shadow-card);
      display: flex;
      flex-direction: column;
      gap: 18px;
    }

    .suite-header {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px 20px;
      padding-bottom: 14px;
      border-bottom: 1px solid #EEF0EC;
    }

    .suite-title-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    .suite-title {
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--text);
    }

    .suite-tag {
      font-size: var(--fs-sm);
      font-weight: 600;
      color: var(--accent);
      background: var(--accent-soft);
      border: 1px solid var(--accent-border);
      border-radius: 999px;
      padding: 1px 10px;
    }

    .suite-source {
      font-size: var(--fs-sm);
      color: var(--text-muted);
      margin-top: 4px;
    }

    .suite-stat-box {
      text-align: right;
      flex-shrink: 0;
    }

    .suite-stat-num {
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--accent);
      font-variant-numeric: tabular-nums;
    }

    .suite-summary-text {
      font-size: var(--fs-base);
      color: var(--text);
      line-height: 1.6;
    }

    .suite-note {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
      background: var(--surface-subtle);
      border-left: 3px solid var(--accent-border);
      border-radius: 6px;
      padding: 9px 14px;
    }

    .methods-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }

    .method-card {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .method-card.is-winner {
      background: var(--accent-soft);
      border-color: var(--accent-border);
    }

    .method-card-top {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }

    .method-card-name {
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--text);
    }

    .role-pill {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
      background: #FFFFFF;
      border: 1px solid var(--border-strong);
      border-radius: 999px;
      padding: 1px 9px;
    }

    .win-pill {
      font-size: var(--fs-sm);
      font-weight: 600;
      color: #FFFFFF;
      background: var(--accent);
      border-radius: 999px;
      padding: 1px 9px;
    }

    .method-card-desc {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
      line-height: 1.55;
    }

    .method-card-foot {
      margin-top: auto;
      padding-top: 8px;
      border-top: 1px solid rgba(24, 32, 38, 0.06);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: var(--fs-sm);
      color: var(--text-muted);
      font-variant-numeric: tabular-nums;
    }

    .method-card-foot strong {
      color: var(--accent);
    }

    /* Next-step navigation bar */
    .tab-footer-nav {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding-top: 4px;
    }

    .nav-btn-primary {
      background: var(--accent);
      color: #FFFFFF;
      border: none;
      border-radius: 999px;
      padding: 10px 20px;
      font-family: inherit;
      font-size: var(--fs-sm);
      font-weight: 600;
      cursor: pointer;
      transition: background-color 0.14s ease;
    }

    .nav-btn-primary:hover {
      background: var(--accent-hover);
    }

    .nav-btn-ghost {
      background: var(--surface);
      color: var(--text-secondary);
      border: 1px solid var(--border-strong);
      border-radius: 999px;
      padding: 9px 18px;
      font-family: inherit;
      font-size: var(--fs-sm);
      font-weight: 600;
      cursor: pointer;
      transition: all 0.14s ease;
    }

    .nav-btn-ghost:hover {
      border-color: var(--accent);
      color: var(--accent);
      background: var(--accent-soft);
    }

    /* Tab 3: 5.1 Six Leader Cards */
    .cards-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 18px;
    }

    .leader-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 22px 18px;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 12px;
      text-align: left;
      box-shadow: var(--shadow-card);
      transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease, background-color 0.16s ease;
      min-height: 196px;
      font-family: inherit;
    }

    .leader-card:hover {
      transform: translateY(-2px);
      border-color: var(--accent-border);
      box-shadow: var(--shadow-hover);
    }

    .leader-card.active {
      border: 2px solid var(--accent);
      padding: 19px 21px 17px;
      background: var(--accent-soft);
      box-shadow: 0 4px 16px rgba(14, 107, 110, 0.10);
    }

    .card-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }

    .card-top-left {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }

    .version-pill {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: var(--fs-sm);
      font-weight: 700;
      color: var(--text);
      background: #EFF1EE;
      border-radius: 7px;
      padding: 2px 9px;
      flex-shrink: 0;
    }

    .leader-card.active .version-pill {
      background: var(--accent);
      color: #FFFFFF;
    }

    .scenario-text {
      font-size: var(--fs-sm);
      color: var(--text-muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .kpi-row {
      display: flex;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 8px;
    }

    .best-pill {
      font-size: var(--fs-sm);
      font-weight: 600;
      color: var(--accent);
      background: var(--accent-soft);
      border: 1px solid var(--accent-border);
      border-radius: 999px;
      padding: 1px 9px;
      white-space: nowrap;
      margin-left: auto;
      align-self: center;
    }

    .leader-card.active .best-pill {
      background: #FFFFFF;
    }

    .card-method-block {
      display: flex;
      flex-direction: column;
      gap: 3px;
    }

    .leader-name {
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--text);
      line-height: 1.35;
    }

    .tie-note {
      font-size: var(--fs-sm);
      color: var(--text-muted);
    }

    .card-kpi-block {
      margin-top: auto;
      padding-top: 12px;
      border-top: 1px solid #EEF0EC;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }

    .leader-card.active .card-kpi-block {
      border-top-color: var(--accent-tint);
    }

    .kpi-value {
      font-size: var(--fs-lg);
      font-weight: 700;
      color: var(--accent);
      line-height: 1.15;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
    }

    .kpi-unit {
      font-size: var(--fs-sm);
      color: var(--text-muted);
    }

    .m6-sub {
      font-size: var(--fs-sm);
      color: var(--text-muted);
      font-variant-numeric: tabular-nums;
    }

    .card-footer {
      min-height: 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }

    .warn-pill {
      display: inline-flex;
      align-items: center;
      font-size: var(--fs-sm);
      color: var(--text-secondary);
      background: #F1F3F0;
      border: 1px solid var(--border-strong);
      border-radius: 999px;
      padding: 1px 10px;
      line-height: 1.5;
    }

    .leader-card.active .warn-pill {
      background: #FFFFFF;
    }

    .card-cta {
      font-size: var(--fs-sm);
      color: var(--accent);
      font-weight: 500;
      opacity: 0;
      transition: opacity 0.15s ease;
      margin-left: auto;
    }

    .leader-card:hover .card-cta,
    .leader-card.active .card-cta {
      opacity: 1;
    }

    /* Click-to-open Detail Drawer */
    .detail-panel {
      background: var(--surface);
      border: 1px solid var(--accent-border);
      border-top: 3px solid var(--accent);
      border-radius: var(--radius);
      padding: 22px 26px;
      box-shadow: var(--shadow-card);
      display: none;
      flex-direction: column;
      gap: 16px;
    }

    .detail-panel.open {
      display: flex;
    }

    .detail-header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
    }

    .detail-title {
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--text);
    }

    .detail-close {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text-secondary);
      font-size: var(--fs-sm);
      font-weight: 500;
      padding: 4px 12px;
      cursor: pointer;
      font-family: inherit;
    }

    .detail-close:hover {
      border-color: var(--border-strong);
      color: var(--text);
    }

    .detail-metrics {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px;
    }

    .detail-item {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 4px;
    }

    .detail-label {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
      font-weight: 500;
    }

    .detail-val {
      font-size: var(--fs-base);
      font-weight: 700;
      color: var(--text);
      font-variant-numeric: tabular-nums;
    }

    .detail-hint {
      font-size: var(--fs-sm);
      color: var(--text-muted);
    }

    .detail-footnote {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
      background: var(--accent-soft);
      border-radius: var(--radius-sm);
      padding: 10px 14px;
    }

    /* Bar Chart Legend */
    .bar-legend {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 14px;
      font-size: var(--fs-sm);
      color: var(--text-muted);
    }

    .bar-legend-item {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }

    .legend-dot {
      width: 10px;
      height: 10px;
      border-radius: 3px;
      display: inline-block;
    }

    /* Chart containers */
    .chart-box { width: 100%; height: 295px; }
    .missing-box { width: 100%; height: 270px; }
    .suite-chart-box { width: 100%; height: 245px; }
    .heatmap-box { width: 100%; height: 600px; }
    .sampling-box { width: 100%; height: 295px; }

    /* Segmented Version Tabs (5.3) */
    .version-tabs {
      display: inline-flex;
      flex-wrap: wrap;
      gap: 4px;
      background: #F0F2EE;
      padding: 4px;
      border-radius: 999px;
      border: 1px solid var(--border);
    }

    .v-tab {
      border: none;
      background: transparent;
      color: var(--text-secondary);
      font-size: var(--fs-sm);
      font-weight: 600;
      padding: 6px 14px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.14s ease;
      font-family: inherit;
    }

    .v-tab:hover { color: var(--accent); }

    .v-tab.active {
      background: var(--accent);
      color: #FFFFFF;
      box-shadow: 0 1px 4px rgba(14, 107, 110, 0.25);
    }

    /* Clean 4-column tables */
    .table-wrap {
      width: 100%;
      overflow-x: auto;
    }

    table.clean-table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }

    table.clean-table th {
      font-size: var(--fs-sm);
      font-weight: 600;
      color: var(--text-muted);
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border-strong);
    }

    table.clean-table th.num,
    table.clean-table td.num {
      text-align: right;
      font-variant-numeric: tabular-nums;
    }

    table.clean-table td {
      padding: 13px 12px;
      border-bottom: 1px solid #EEF0EC;
      vertical-align: middle;
      font-size: var(--fs-base);
    }

    table.clean-table tbody tr {
      transition: background-color 0.12s ease;
    }

    table.clean-table tbody tr:hover {
      background: #F8FAF9;
    }

    table.clean-table tbody tr.rank-leader {
      background: var(--accent-soft);
    }

    table.clean-table tbody tr.rank-leader:hover {
      background: #E2F2F2;
    }

    .col-rank { width: 68px; }
    .col-method { width: 42%; }
    .col-m6 { width: 124px; }
    .col-m7 { width: auto; }

    .rank-badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 26px;
      height: 26px;
      border-radius: 50%;
      font-size: var(--fs-sm);
      font-weight: 700;
      color: var(--text-muted);
      font-variant-numeric: tabular-nums;
    }

    tr.rank-leader .rank-badge {
      background: var(--accent);
      color: #FFFFFF;
    }

    .method-cell-name {
      font-size: var(--fs-base);
      font-weight: 600;
      color: var(--text);
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
    }

    .method-cell-suite {
      font-size: var(--fs-sm);
      color: var(--text-muted);
      margin-top: 2px;
    }

    .tie-badge {
      font-size: var(--fs-sm);
      font-weight: 500;
      color: var(--accent);
      background: #FFFFFF;
      border: 1px solid var(--accent-border);
      border-radius: 999px;
      padding: 0 9px;
      line-height: 1.55;
    }

    .optimal-pill {
      display: inline-block;
      font-size: var(--fs-sm);
      font-weight: 600;
      color: var(--accent);
      background: #FFFFFF;
      border: 1px solid var(--accent-border);
      border-radius: 999px;
      padding: 2px 10px;
      white-space: nowrap;
    }

    .bar-cell {
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: 12px;
    }

    .bar-track {
      flex: 1;
      max-width: 220px;
      height: 10px;
      background: #EEF1EE;
      border-radius: 999px;
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      background: var(--bar-muted);
      border-radius: 999px;
    }

    tr.rank-leader .bar-fill { background: var(--accent); }

    .bar-num {
      min-width: 52px;
      text-align: right;
      font-variant-numeric: tabular-nums;
      font-weight: 600;
      color: var(--text);
    }

    tr.rank-leader .bar-num {
      color: var(--accent);
      font-weight: 700;
    }

    .table-actions {
      display: flex;
      justify-content: flex-start;
      padding-top: 2px;
    }

    .toggle-btn {
      background: var(--surface-subtle);
      border: 1px solid var(--border-strong);
      border-radius: 999px;
      padding: 8px 18px;
      font-size: var(--fs-sm);
      font-weight: 600;
      color: var(--text-secondary);
      cursor: pointer;
      transition: all 0.14s ease;
      font-family: inherit;
    }

    .toggle-btn:hover {
      border-color: var(--accent);
      color: var(--accent);
      background: var(--accent-soft);
    }

    /* 5.4 Collapsible Extensions */
    details.extensions {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow-card);
    }

    details.extensions > summary {
      list-style: none;
      cursor: pointer;
      padding: 20px 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      user-select: none;
    }

    details.extensions > summary::-webkit-details-marker { display: none; }

    .ext-summary-left {
      display: flex;
      align-items: center;
      gap: 14px;
    }

    .ext-icon {
      width: 36px;
      height: 36px;
      border-radius: 10px;
      background: var(--accent-soft);
      color: var(--accent);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }

    .ext-chevron {
      font-size: var(--fs-sm);
      color: var(--accent);
      font-weight: 600;
      background: var(--accent-soft);
      border: 1px solid var(--accent-border);
      border-radius: 999px;
      padding: 5px 14px;
      white-space: nowrap;
    }

    .ext-body {
      border-top: 1px solid var(--border);
      padding: 28px 32px 32px;
      display: flex;
      flex-direction: column;
      gap: 40px;
    }

    .ext-block {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .ext-divider {
      border: none;
      border-top: 1px solid var(--border);
    }

    .posthoc-note {
      font-size: var(--fs-sm);
      color: var(--text-secondary);
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-left: 3px solid var(--accent);
      border-radius: var(--radius-sm);
      padding: 11px 16px;
    }

    .page-footer {
      max-width: 1120px;
      margin: 0 auto;
      padding: 0 24px 40px;
      text-align: center;
      font-size: var(--fs-sm);
      color: var(--text-muted);
    }

    /* Floating hover tooltip */
    .hover-tip {
      position: fixed;
      z-index: 9999;
      pointer-events: none;
      background: #182026;
      color: #F8FAFC;
      border-radius: var(--radius-sm);
      padding: 14px 16px;
      min-width: 285px;
      max-width: 380px;
      box-shadow: 0 12px 32px rgba(24, 32, 38, 0.24);
      font-size: var(--fs-sm);
      line-height: 1.55;
      display: none;
    }

    .hover-tip.visible { display: block; }

    .tip-head {
      font-weight: 700;
      color: #FFFFFF;
      margin-bottom: 8px;
      padding-bottom: 7px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.14);
    }

    .tip-grid {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 4px 18px;
      font-variant-numeric: tabular-nums;
      align-items: baseline;
    }

    .tip-k { color: #CBD5E1; white-space: nowrap; }
    .tip-v { color: #FFFFFF; font-weight: 600; text-align: right; white-space: nowrap; }

    .tip-note {
      margin-top: 8px;
      padding-top: 7px;
      border-top: 1px solid rgba(255, 255, 255, 0.14);
      color: #CBD5E1;
    }

    .svg-fallback { width: 100%; height: 100%; display: block; }

    @media (max-width: 900px) {
      .kpi-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .cards-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .split-cards, .pillars-grid { grid-template-columns: 1fr; }
      .methods-grid { grid-template-columns: 1fr; }
      .section, .suite-block { padding: 22px 20px; }
      .ext-body { padding: 22px 20px; }
    }

    @media (max-width: 640px) {
      .header-inner { padding: 14px 14px 0; gap: 10px; }
      .page { padding: 22px 14px 40px; }
      .tab-panel { gap: 22px; }
      .section, .suite-block { padding: 18px 14px; }
      .summary-card { padding: 15px; }
      .ext-body { padding: 18px 14px; }
      details.extensions > summary { padding: 16px 14px; }
      .kpi-grid-4, .cards-grid { grid-template-columns: 1fr; }
      .page-title { font-size: 1.35rem; }
      .main-tabs { flex-wrap: wrap; gap: 2px; }
      .main-tab-btn { padding: 8px 10px; font-size: var(--fs-sm); gap: 6px; }
      .tab-num { width: 20px; height: 20px; }
      .card-cta { display: none; }
      table.clean-table th, table.clean-table td { padding: 10px 6px; }
      .col-rank { width: 44px; }
      .col-method { width: auto; }
      .col-m6 { width: 78px; }
      .col-m7 { width: 78px; }
      .bar-track { display: none; }
      .bar-cell { gap: 0; }
      .bar-num { min-width: 0; }
      .chart-box { height: 255px; }
      .heatmap-box { height: 540px; }
    }
  </style>
</head>
<body>
  <div class="top-bar" aria-hidden="true"></div>

  <!-- Persistent App Header + 3-Tab Navigation -->
  <header class="app-header">
    <div class="header-inner">
      <div class="header-top">
        <div>
          <div class="hero-meta">
            <span class="brand-pill">Đồ án DS317 · Nhóm 7</span>
            <span class="context-tag">Phát hiện gian lận mở tài khoản ngân hàng (BAF Base)</span>
          </div>
          <h1 class="page-title" style="margin-top: 6px;">Phương pháp nào hiệu quả nhất cho từng phiên bản dữ liệu?</h1>
        </div>
      </div>
      <nav class="main-tabs" role="tablist" aria-label="Các trang phân tích BI">
        <button type="button" class="main-tab-btn active" role="tab" data-tab="dataset" aria-selected="true" aria-controls="panel-dataset">
          <span class="tab-num">1</span>Giới thiệu dữ liệu
        </button>
        <button type="button" class="main-tab-btn" role="tab" data-tab="methods" aria-selected="false" aria-controls="panel-methods">
          <span class="tab-num">2</span>Phương pháp đã dùng
        </button>
        <button type="button" class="main-tab-btn" role="tab" data-tab="results" aria-selected="false" aria-controls="panel-results">
          <span class="tab-num">3</span>Kết quả &amp; Xếp hạng
        </button>
      </nav>
    </div>
  </header>

  <main class="page">
    <!-- ================================================================ -->
    <!-- TAB 1: GIỚI THIỆU DỮ LIỆU (DATASET OVERVIEW & V1-V6)             -->
    <!-- ================================================================ -->
    <div class="tab-panel active" id="panel-dataset" role="tabpanel">
      <div class="summary-card">
        <span class="summary-icon" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>
          </svg>
        </span>
        <p class="summary-text" id="dataset-summary"></p>
      </div>

      <!-- 4 Key Dataset Stats -->
      <div class="kpi-grid-4" id="dataset-kpi-grid"></div>

      <!-- Temporal Split Diagram -->
      <section class="section" id="split-section">
        <div>
          <h2 class="section-title">Chia dữ liệu theo dòng thời gian để đánh giá đúng thực tế ngân hàng</h2>
          <div class="section-caption">Mô hình học từ quá khứ (tháng 0–5), chọn cấu hình &amp; khóa ngưỡng ở tháng 6, rồi mới kiểm chứng khách quan trên tháng 7.</div>
        </div>
        <div class="split-bar" id="split-bar"></div>
        <div class="split-cards" id="split-cards"></div>
      </section>

      <!-- EDA Chart 1: Monthly Fraud Rate -->
      <section class="section" id="eda-monthly-section" style="display: none;">
        <div class="section-head">
          <div>
            <h2 class="section-title" id="monthly-heading"></h2>
            <div class="section-caption">Tỷ lệ hồ sơ gian lận (%) qua từng tháng · Rê chuột vào cột để xem tổng số hồ sơ và số ca gian lận.</div>
          </div>
          <div class="bar-legend">
            <span class="bar-legend-item"><span class="legend-dot" style="background:var(--bar-muted)"></span>Huấn luyện (T0–T5)</span>
            <span class="bar-legend-item"><span class="legend-dot" style="background:var(--accent)"></span>Xác thực &amp; Đánh giá (T6–T7)</span>
          </div>
        </div>
        <div class="chart-box" id="fraud-month-chart"></div>
      </section>

      <!-- EDA Chart 2: Missing Features -->
      <section class="section" id="eda-missing-section" style="display: none;">
        <div>
          <h2 class="section-title" id="missing-heading"></h2>
          <div class="section-caption" id="missing-caption"></div>
        </div>
        <div class="missing-box" id="missing-feature-chart"></div>
      </section>

      <!-- 6 Data Versions Table + Sampling Chart -->
      <section class="section">
        <div>
          <h2 class="section-title">Nhóm thiết kế 6 phiên bản dữ liệu (V1–V6) để tách riêng ảnh hưởng của ô trống và tăng cường mẫu</h2>
          <div class="section-caption">Tăng cường dữ liệu (ROS, SMOTENC) chỉ áp dụng trên tập huấn luyện tháng 0–5; tháng 6 và tháng 7 giữ nguyên 100% hồ sơ thật.</div>
        </div>
        <div class="table-wrap">
          <table class="clean-table" aria-label="Thiết kế 6 phiên bản dữ liệu V1-V6">
            <thead>
              <tr>
                <th style="width: 82px;">Phiên bản</th>
                <th style="width: 24%;">Kịch bản xử lý</th>
                <th>Vai trò so sánh trong thực nghiệm</th>
                <th class="num" style="width: 155px;">Gian lận tập train</th>
              </tr>
            </thead>
            <tbody id="versions-overview-tbody"></tbody>
          </table>
        </div>
        <div id="dataset-sampling-wrap" style="display: none; padding-top: 8px;">
          <h3 class="section-title" id="dataset-sampling-heading" style="margin-bottom: 4px;"></h3>
          <div class="section-caption" style="margin-bottom: 12px;">So sánh số hồ sơ gian lận gốc và hồ sơ gian lận được thêm mới ở từng phiên bản.</div>
          <div class="sampling-box" id="dataset-sampling-chart"></div>
        </div>
      </section>

      <div class="tab-footer-nav">
        <button type="button" class="nav-btn-ghost" data-jump="results">Đi thẳng tới Kết quả &amp; Xếp hạng →</button>
        <button type="button" class="nav-btn-primary" data-jump="methods">Tiếp theo: Xem 22 phương pháp đã dùng →</button>
      </div>
    </div>

    <!-- ================================================================ -->
    <!-- TAB 2: PHƯƠNG PHÁP ĐÃ DÙNG (5 SUITES & 22 METHODS CATALOG)       -->
    <!-- ================================================================ -->
    <div class="tab-panel" id="panel-methods" role="tabpanel">
      <div class="summary-card">
        <span class="summary-icon" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>
          </svg>
        </span>
        <p class="summary-text" id="methods-summary"></p>
      </div>

      <!-- 3 Conceptual Pillars -->
      <div class="pillars-grid">
        <div class="pillar-card">
          <span class="pillar-icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22v-7"/><path d="M9 15l3-3 3 3"/><path d="M5 10l7-7 7 7"/></svg>
          </span>
          <div class="pillar-title">1. Mô hình cây quyết định (GBDT)</div>
          <p class="pillar-desc">LightGBM và XGBoost chia nhánh trực tiếp trên dữ liệu bảng, chịu giá trị thiếu tự nhiên tốt và tích hợp nhanh trọng số lớp hoặc hàm mất mát tùy biến.</p>
        </div>
        <div class="pillar-card">
          <span class="pillar-icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8 12h8"/><path d="M12 8v8"/></svg>
          </span>
          <div class="pillar-title">2. Hàm mất mát chuyên biệt (MLP)</div>
          <p class="pillar-desc">Giữ nguyên mạng nơ-ron MLP nhưng sửa cách tính lỗi (Focal, Class-Balanced, DRW, LDAM-DRW) để tăng hình phạt khi bỏ sót ca gian lận hiếm.</p>
        </div>
        <div class="pillar-card">
          <span class="pillar-icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18"/><path d="M5 8l7-5 7 5"/><path d="M5 16l7 5 7-5"/></svg>
          </span>
          <div class="pillar-title">3. Tự học trọng số mẫu (Meta &amp; LSR)</div>
          <p class="pillar-desc">Không đặt trọng số cứng theo lớp mà tự ước lượng độ quan trọng từng hồ sơ qua meta-learning (LRE, MWN) hoặc mô hình sinh VAE + Diffusion (LSR).</p>
        </div>
      </div>

      <!-- Suite Performance Overview Chart -->
      <section class="section">
        <div>
          <h2 class="section-title" id="suite-compare-heading"></h2>
          <div class="section-caption">Điểm AP tháng 7 cao nhất đạt được trong mỗi họ phương pháp (tổng hợp trên cả 6 phiên bản) · Rê chuột để xem cấu hình đạt đỉnh.</div>
        </div>
        <div class="suite-chart-box" id="suite-compare-chart"></div>
      </section>

      <!-- Detailed 5-Suite & 22-Method Explorer -->
      <section class="section-bare">
        <div class="section-head">
          <div>
            <h2 class="section-title">Chi tiết 5 họ phương pháp và 22 cấu hình đã thực nghiệm</h2>
            <div class="section-caption">Chọn từng họ bên dưới để lọc nhanh · Các thẻ tô màu xanh là cấu hình từng đứng đầu tháng 6 ở ít nhất một phiên bản.</div>
          </div>
          <div class="suite-filters" id="suite-filters" role="tablist" aria-label="Lọc theo họ phương pháp"></div>
        </div>
        <div class="suites-list" id="suites-list"></div>
      </section>

      <!-- Fairness & Protocol Summary -->
      <section class="section">
        <div>
          <h2 class="section-title">Nguyên tắc thực nghiệm để so sánh công bằng giữa 22 cấu hình</h2>
          <div class="section-caption">Toàn bộ các phương pháp tuân thủ chung một quy trình khóa trước khi đánh giá tháng 7.</div>
        </div>
        <div class="split-cards">
          <div class="split-card">
            <div class="split-card-head">Khóa lựa chọn ở tháng 6</div>
            <div class="split-card-desc">Siêu tham số và ngưỡng cảnh báo (mục tiêu FPR ≤ 5%) đều chốt từ tháng 6. Tháng 7 chỉ dùng đo kết quả báo cáo cuối.</div>
          </div>
          <div class="split-card">
            <div class="split-card-head">Trung bình qua 3 seed cố định</div>
            <div class="split-card-desc">Mỗi cấu hình chạy đủ 3 seed (42, 317, 2026) để đo cả hiệu quả trung bình lẫn độ ổn định (± độ lệch chuẩn).</div>
          </div>
          <div class="split-card">
            <div class="split-card-head">Không rò rỉ dữ liệu tương lai</div>
            <div class="split-card-desc">Trung vị, chuẩn hóa, mã hóa one-hot và tăng cường mẫu chỉ học từ tập huấn luyện tháng 0–5; không chạm vào tháng 6–7.</div>
          </div>
        </div>
      </section>

      <div class="tab-footer-nav">
        <button type="button" class="nav-btn-ghost" data-jump="dataset">← Quay lại Giới thiệu dữ liệu</button>
        <button type="button" class="nav-btn-primary" data-jump="results">Tiếp theo: Xem Kết quả &amp; Bảng xếp hạng →</button>
      </div>
    </div>

    <!-- ================================================================ -->
    <!-- TAB 3: KẾT QUẢ & XẾP HẠNG (CORE BI SECTIONS 5.1 - 5.4)           -->
    <!-- ================================================================ -->
    <div class="tab-panel" id="panel-results" role="tabpanel">
      <div class="summary-card">
        <span class="summary-icon" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z"/>
          </svg>
        </span>
        <p class="summary-text" id="page-summary"></p>
      </div>
      <div class="guide-strip">
        <span class="guide-item">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>
          Chọn mô hình theo tháng 6, kiểm chứng độc lập trên tháng 7
        </span>
        <span class="guide-item">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>
          AP càng cao, khả năng phát hiện gian lận càng tốt
        </span>
        <span class="guide-item">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
          Rê chuột hoặc bấm thẻ để xem chi tiết
        </span>
      </div>

      <!-- 5.1 Six Leader Cards -->
      <section class="section-bare" aria-labelledby="cards-heading">
        <div>
          <h2 class="section-title" id="cards-heading"></h2>
          <div class="section-caption">Mỗi thẻ hiển thị cấu hình thắng ở tháng 6 và điểm AP đạt được ở tháng 7 · Bấm vào thẻ để mở chi tiết và xem bảng xếp hạng.</div>
        </div>
        <div class="cards-grid" id="cards-grid"></div>
        <div class="detail-panel" id="detail-panel" aria-live="polite"></div>
      </section>

      <!-- 5.2 Version Comparison Bar Chart -->
      <section class="section" aria-labelledby="bar-heading">
        <div class="section-head">
          <div>
            <h2 class="section-title" id="bar-heading"></h2>
            <div class="section-caption">Điểm AP tháng 7 của phương pháp đứng đầu tháng 6 · Bấm vào cột để xem chi tiết phiên bản.</div>
          </div>
          <div class="bar-legend" id="bar-legend"></div>
        </div>
        <div class="chart-box" id="version-bar-chart"></div>
      </section>

      <!-- 5.3 Ranking Table for One Version -->
      <section class="section" aria-labelledby="rank-heading">
        <div class="section-head">
          <div>
            <h2 class="section-title" id="rank-heading"></h2>
            <div class="section-caption" id="rank-caption"></div>
          </div>
          <div class="version-tabs" id="version-tabs" role="tablist" aria-label="Chọn phiên bản dữ liệu"></div>
        </div>
        <div class="table-wrap">
          <table class="clean-table" aria-label="Bảng xếp hạng phương pháp">
            <thead>
              <tr>
                <th class="col-rank">Hạng</th>
                <th class="col-method">Phương pháp</th>
                <th class="col-m6 num">AP tháng 6</th>
                <th class="col-m7 num">AP tháng 7</th>
              </tr>
            </thead>
            <tbody id="rank-tbody"></tbody>
          </table>
        </div>
        <div class="table-actions">
          <button type="button" class="toggle-btn" id="toggle-all-btn"></button>
        </div>
      </section>

      <!-- 5.4 Optional Extensions (Collapsed by default) -->
      <details class="extensions" id="extensions-details">
        <summary>
          <div class="ext-summary-left">
            <span class="ext-icon" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>
              </svg>
            </span>
            <div>
              <div class="section-title">Khám phá sâu hơn · Phân tích mở rộng</div>
              <div class="section-caption" id="ext-summary-caption">Bản đồ nhiệt 22 phương pháp × 6 phiên bản, kiểm chứng mức thiệt chọn tháng 6 và quy mô dữ liệu tăng cường.</div>
            </div>
          </div>
          <span class="ext-chevron" id="ext-chevron">Mở xem ▾</span>
        </summary>
        <div class="ext-body">
          <!-- 5.4.1 Heatmap -->
          <div class="ext-block">
            <div>
              <h3 class="section-title" id="heatmap-heading"></h3>
              <div class="section-caption">Điểm AP tháng 7 trung bình qua 3 seed của toàn bộ 22 phương pháp · Màu càng đậm điểm càng cao · Rê chuột vào từng ô để xem chi tiết.</div>
            </div>
            <div class="heatmap-box" id="heatmap-chart"></div>
          </div>

          <hr class="ext-divider" />

          <!-- 5.4.2 Regret Analysis -->
          <div class="ext-block">
            <div>
              <h3 class="section-title" id="regret-heading"></h3>
              <div class="section-caption">So sánh điểm tháng 7 của cấu hình đã chọn theo tháng 6 với cấu hình đạt điểm tháng 7 cao nhất trong 22 phương pháp.</div>
            </div>
            <div class="posthoc-note">
              <strong>Lưu ý phương pháp luận:</strong> Đây chỉ là bước kiểm chứng hậu kiểm sau cùng để xem việc chọn bằng tháng 6 có ổn định không — tuyệt đối không dùng AP tháng 7 để chọn mô hình.
            </div>
            <div class="table-wrap">
              <table class="clean-table" aria-label="Mức thiệt do chọn bằng tháng 6">
                <thead>
                  <tr>
                    <th style="width: 90px;">Phiên bản</th>
                    <th>Chọn theo tháng 6</th>
                    <th>Cao nhất tháng 7 (hậu kiểm)</th>
                    <th class="num" style="width: 140px;">Chênh với tối ưu</th>
                  </tr>
                </thead>
                <tbody id="regret-tbody"></tbody>
              </table>
            </div>
          </div>

          <!-- 5.4.3 Sampling Targets -->
          <div class="ext-block" id="sampling-block" style="display: none;">
            <hr class="ext-divider" style="margin-bottom: 24px;" />
            <div>
              <h3 class="section-title" id="sampling-heading"></h3>
              <div class="section-caption">Số hồ sơ gian lận gốc và hồ sơ gian lận được thêm vào tập huấn luyện (tháng 0–5) ở từng phiên bản.</div>
            </div>
            <div class="sampling-box" id="sampling-chart"></div>
          </div>
        </div>
      </details>

      <div class="tab-footer-nav">
        <button type="button" class="nav-btn-ghost" data-jump="methods">← Xem lại chi tiết 22 phương pháp</button>
        <button type="button" class="nav-btn-ghost" data-jump="dataset">Về trang Giới thiệu dữ liệu</button>
      </div>
    </div>
  </main>

  <footer class="page-footer">
    Dữ liệu Bank Account Fraud (BAF Base, 1.000.000 hồ sơ) · Trung bình 3 seed (42, 317, 2026) · Ngưỡng cảnh báo khóa ở tháng 6 (mục tiêu FPR ≤ 5%).
  </footer>

  <div class="hover-tip" id="hover-tip" role="tooltip"></div>

  <script id="bi-data" type="application/json">__BI_DATA_JSON__</script>
  <script>
    (function () {
      const DATA = JSON.parse(document.getElementById("bi-data").textContent);
      const FONT_STACK = "'Be Vietnam Pro', 'Segoe UI', system-ui, sans-serif";
      const ACCENT = "#0E6B6E";
      const ACCENT_HOVER = "#0A5255";
      const BAR_MUTED = "#A6B4BC";
      const DROP_THRESHOLD = 0.015;

      function fmtAP(val) {
        return Number(val).toFixed(3).replace(".", ",");
      }

      function fmtPct(val, decimals = 1) {
        return (Number(val) * 100).toFixed(decimals).replace(".", ",") + "%";
      }

      function fmtGapPP(val) {
        const pp = Number(val) * 100;
        const sign = pp > 0 ? "+" : "";
        return sign + pp.toFixed(1).replace(".", ",") + " điểm %";
      }

      function fmtInt(val) {
        return Math.round(Number(val))
          .toString()
          .replace(/\\B(?=(\\d{3})+(?!\\d))/g, ".");
      }

      function escapeHtml(str) {
        return String(str)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
      }

      // App State
      let activeTab = "dataset";
      let selectedSuiteFilter = "all";
      let selectedVersion = DATA.default_version;
      let detailOpenVersion = null;
      let showAllMethods = false;

      // Lazy ECharts instances
      let fraudMonthChart = null;
      let missingFeatureChart = null;
      let datasetSamplingChart = null;
      let suiteCompareChart = null;
      let barChart = null;
      let heatmapChart = null;
      let samplingChart = null;

      // Floating tooltip
      const tipEl = document.getElementById("hover-tip");
      function showTip(htmlContent, clientX, clientY) {
        tipEl.innerHTML = htmlContent;
        tipEl.classList.add("visible");
        moveTip(clientX, clientY);
      }

      function moveTip(clientX, clientY) {
        const pad = 16;
        const rect = tipEl.getBoundingClientRect();
        let left = clientX + pad;
        let top = clientY + pad;
        if (left + rect.width > window.innerWidth - 12) {
          left = Math.max(12, clientX - rect.width - pad);
        }
        if (top + rect.height > window.innerHeight - 12) {
          top = Math.max(12, clientY - rect.height - pad);
        }
        tipEl.style.left = left + "px";
        tipEl.style.top = top + "px";
      }

      function hideTip() {
        tipEl.classList.remove("visible");
      }

      // ================================================================
      // TAB SWITCHING + LAZY ECHARTS RESIZE
      // ================================================================
      function switchTab(tabName, scrollTop = true) {
        if (!["dataset", "methods", "results"].includes(tabName)) tabName = "dataset";
        activeTab = tabName;
        hideTip();

        document.querySelectorAll(".main-tab-btn").forEach((btn) => {
          const isAct = btn.dataset.tab === tabName;
          btn.classList.toggle("active", isAct);
          btn.setAttribute("aria-selected", isAct ? "true" : "false");
        });

        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === "panel-" + tabName);
        });

        if (window.location.hash !== "#" + tabName) {
          history.replaceState(null, "", "#" + tabName);
        }

        requestAnimationFrame(() => {
          if (tabName === "dataset") {
            renderDatasetCharts();
          } else if (tabName === "methods") {
            renderSuiteCompareChart();
          } else if (tabName === "results") {
            renderBarChart();
            const extDetails = document.getElementById("extensions-details");
            if (extDetails.open) {
              renderHeatmap();
              renderRegretTable();
              renderSamplingChart();
            }
          }
          if (scrollTop) {
            window.scrollTo({ top: 0, behavior: "smooth" });
          }
        });
      }

      document.querySelectorAll(".main-tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.dataset.tab, true));
      });

      document.querySelectorAll("[data-jump]").forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.dataset.jump, true));
      });

      // ================================================================
      // TAB 1: DATASET OVERVIEW
      // ================================================================
      function renderDatasetTabStatic() {
        document.getElementById("dataset-summary").textContent = DATA.insights.dataset_summary;
        const eda = DATA.eda;

        // 4 Stat Cards
        const kpiGrid = document.getElementById("dataset-kpi-grid");
        const kpis = [];
        if (eda.has_monthly) {
          const ratioOneTo = eda.total_fraud > 0 ? Math.round((eda.total_rows - eda.total_fraud) / eda.total_fraud) : 0;
          kpis.push({
            label: "Tổng số hồ sơ",
            val: fmtInt(eda.total_rows),
            sub: `${eda.monthly.length} tháng (tháng 0 đến tháng 7)`,
          });
          kpis.push({
            label: "Tỷ lệ gian lận",
            val: fmtPct(eda.fraud_rate, 1),
            sub: `${fmtInt(eda.total_fraud)} ca · tỷ lệ ~1:${ratioOneTo}`,
          });
        } else {
          kpis.push({ label: "Phiên bản dữ liệu", val: `${DATA.versions.length}`, sub: "Tổ hợp xử lý thiếu & tăng cường" });
          kpis.push({ label: "Phương pháp thử", val: `${DATA.methods_catalog.total_methods}`, sub: `${DATA.methods_catalog.total_suites} họ phương pháp` });
        }

        if (eda.has_missing) {
          kpis.push({
            label: "Đặc trưng đầu vào",
            val: `${eda.total_features} biến`,
            sub: `${eda.missing_feature_count} biến thiếu · ${eda.zero_missing_features} biến đủ 100%`,
          });
        } else {
          kpis.push({ label: "Số seed đánh giá", val: "3 seed", sub: "Seed 42, 317 và 2026" });
        }

        kpis.push({
          label: "Phiên bản thử nghiệm",
          val: `${DATA.versions.length} bản`,
          sub: `${DATA.versions[0]}–${DATA.versions[DATA.versions.length - 1]} · ${DATA.methods_catalog.total_methods} cấu hình/bản`,
        });

        kpiGrid.innerHTML = kpis
          .map(
            (k) => `
          <div class="stat-card">
            <span class="stat-label">${escapeHtml(k.label)}</span>
            <span class="stat-value">${escapeHtml(k.val)}</span>
            <span class="stat-sub">${escapeHtml(k.sub)}</span>
          </div>`
          )
          .join("");

        // Temporal Split Visualization
        const splitBar = document.getElementById("split-bar");
        const splitCards = document.getElementById("split-cards");
        if (eda.has_monthly && eda.total_rows > 0) {
          const pTrain = (eda.train_rows / eda.total_rows) * 100;
          const pVal = (eda.val_rows / eda.total_rows) * 100;
          const pTest = (eda.test_rows / eda.total_rows) * 100;
          const metaRows = eda.partitions && eda.partitions.meta ? eda.partitions.meta.rows : 0;
          const coreTrain = eda.partitions && eda.partitions.train ? eda.partitions.train.rows : eda.train_rows;
          const valFraud = eda.monthly.find((m) => m.month === 6);
          const testFraud = eda.monthly.find((m) => m.month === 7);

          splitBar.innerHTML = `
            <div class="split-seg-train" style="width:${pTrain.toFixed(2)}%" title="Huấn luyện: ${fmtPct(eda.train_rows / eda.total_rows, 1)}"></div>
            <div class="split-seg-val" style="width:${pVal.toFixed(2)}%" title="Xác thực: ${fmtPct(eda.val_rows / eda.total_rows, 1)}"></div>
            <div class="split-seg-test" style="width:${pTest.toFixed(2)}%" title="Đánh giá: ${fmtPct(eda.test_rows / eda.total_rows, 1)}"></div>
          `;
          splitCards.innerHTML = `
            <div class="split-card">
              <div class="split-card-head"><span class="split-dot" style="background:#B8C4CA"></span>Tháng 0–5 · Huấn luyện</div>
              <div class="split-card-num">${fmtInt(eda.train_rows)} hồ sơ (${fmtPct(eda.train_rows / eda.total_rows, 1)})</div>
              <div class="split-card-desc">${metaRows > 0 ? `Tập học chính ${fmtInt(coreTrain)} hồ sơ; tách riêng ${fmtInt(metaRows)} hồ sơ tháng 5 làm tập tham chiếu meta.` : "Dùng để huấn luyện mô hình và thực hiện tăng cường dữ liệu."}</div>
            </div>
            <div class="split-card">
              <div class="split-card-head"><span class="split-dot" style="background:#4C9597"></span>Tháng 6 · Xác thực (chọn)</div>
              <div class="split-card-num">${fmtInt(eda.val_rows)} hồ sơ (${fmtPct(eda.val_rows / eda.total_rows, 1)})</div>
              <div class="split-card-desc">${valFraud ? `Tỷ lệ gian lận ${fmtPct(valFraud.fraud_share, 1)} (${fmtInt(valFraud.fraud)} ca). ` : ""}Dùng để xếp hạng AP và khóa ngưỡng cảnh báo (FPR ≤ 5%).</div>
            </div>
            <div class="split-card">
              <div class="split-card-head"><span class="split-dot" style="background:${ACCENT}"></span>Tháng 7 · Đánh giá cuối</div>
              <div class="split-card-num">${fmtInt(eda.test_rows)} hồ sơ (${fmtPct(eda.test_rows / eda.total_rows, 1)})</div>
              <div class="split-card-desc">${testFraud ? `Tỷ lệ gian lận ${fmtPct(testFraud.fraud_share, 1)} (${fmtInt(testFraud.fraud)} ca). ` : ""}Chỉ dùng báo cáo kết quả của phương pháp đã chọn ở tháng 6.</div>
            </div>
          `;
        } else {
          document.getElementById("split-section").style.display = "none";
        }

        // 6 Data Versions Table
        const vTbody = document.getElementById("versions-overview-tbody");
        const samplingByV = {};
        (DATA.sampling || []).forEach((s) => { samplingByV[s.version] = s; });

        vTbody.innerHTML = DATA.leaders
          .map((rec) => {
            const s = samplingByV[rec.version];
            const fraudCell = s
              ? `<strong>${fmtInt(s.fraud_after)}</strong><div class="method-cell-suite">${s.fraud_added > 0 ? `+${fmtInt(s.fraud_added)} thêm mới` : "Giữ nguyên gốc"}</div>`
              : "—";
            return `
              <tr>
                <td><span class="version-pill">${escapeHtml(rec.version)}</span></td>
                <td>
                  <div class="method-cell-name">${escapeHtml(rec.missing_vi || rec.scenario)}</div>
                  <div class="method-cell-suite">${escapeHtml(rec.sampling_vi || "")}</div>
                </td>
                <td><span style="font-size: var(--fs-sm); color: var(--text-secondary);">${escapeHtml(rec.purpose || rec.scenario)}</span></td>
                <td class="num">${fraudCell}</td>
              </tr>
            `;
          })
          .join("");

        document.getElementById("monthly-heading").textContent = DATA.insights.monthly_title;
        document.getElementById("missing-heading").textContent = DATA.insights.missing_title;
        document.getElementById("dataset-sampling-heading").textContent = DATA.insights.sampling_title;
        if (eda.has_missing) {
          document.getElementById("missing-caption").textContent =
            `Hiển thị ${eda.missing_feature_count} biến có dữ liệu thiếu (trên tổng số ${eda.total_features} biến; ${eda.zero_missing_features} biến còn lại thiếu 0%).`;
        }
      }

      function renderDatasetCharts() {
        const eda = DATA.eda;

        // Chart 1: Monthly fraud share
        const monthlySection = document.getElementById("eda-monthly-section");
        if (eda.has_monthly) {
          monthlySection.style.display = "flex";
          const container = document.getElementById("fraud-month-chart");
          if (typeof echarts !== "undefined") {
            if (!fraudMonthChart) fraudMonthChart = echarts.init(container);
            const maxShare = Math.max(...eda.monthly.map((m) => m.fraud_share)) * 100;
            const yMax = Math.ceil((maxShare + 0.2) * 5) / 5;
            fraudMonthChart.setOption({
              animationDuration: 350,
              textStyle: { fontFamily: FONT_STACK },
              grid: { left: 48, right: 18, top: 30, bottom: 32 },
              tooltip: {
                trigger: "axis",
                axisPointer: { type: "none" },
                backgroundColor: "#182026",
                borderWidth: 0,
                padding: [10, 14],
                textStyle: { color: "#F8FAFC", fontSize: 12.5, fontFamily: FONT_STACK },
                formatter: (params) => {
                  const m = eda.monthly[params[0].dataIndex];
                  return [
                    `<b>${escapeHtml(m.label)}</b> · ${escapeHtml(m.role)}`,
                    `<span style="color:#CBD5E1">Tỷ lệ gian lận:</span> <b>${fmtPct(m.fraud_share, 2)}</b>`,
                    `<span style="color:#CBD5E1">Hồ sơ gian lận:</span> ${fmtInt(m.fraud)}`,
                    `<span style="color:#CBD5E1">Hồ sơ hợp lệ:</span> ${fmtInt(m.legit)}`,
                    `<span style="color:#CBD5E1">Tổng hồ sơ:</span> ${fmtInt(m.rows)}`,
                  ].join("<br/>");
                },
              },
              xAxis: {
                type: "category",
                data: eda.monthly.map((m) => `T${m.month}`),
                axisLine: { lineStyle: { color: "#D0D6D1" } },
                axisTick: { show: false },
                axisLabel: { color: "#182026", fontWeight: 600, fontSize: 12.5, rotate: 0 },
              },
              yAxis: {
                type: "value",
                min: 0,
                max: yMax,
                axisLine: { show: false },
                axisTick: { show: false },
                splitLine: { lineStyle: { color: "#EEF0EC" } },
                axisLabel: { color: "#6C7882", fontSize: 12, formatter: (v) => v.toFixed(1).replace(".", ",") + "%" },
              },
              series: [
                {
                  type: "bar",
                  barMaxWidth: 46,
                  data: eda.monthly.map((m) => ({
                    value: Number((m.fraud_share * 100).toFixed(4)),
                    itemStyle: {
                      color: m.is_eval ? ACCENT : BAR_MUTED,
                      borderRadius: [6, 6, 0, 0],
                    },
                  })),
                  label: {
                    show: true,
                    position: "top",
                    distance: 6,
                    color: "#182026",
                    fontSize: 12,
                    fontWeight: 600,
                    formatter: (p) => Number(p.value).toFixed(1).replace(".", ",") + "%",
                  },
                },
              ],
            });
            fraudMonthChart.resize();
          }
        }

        // Chart 2: Missing features horizontal bar
        const missingSection = document.getElementById("eda-missing-section");
        if (eda.has_missing) {
          missingSection.style.display = "flex";
          const container = document.getElementById("missing-feature-chart");
          if (typeof echarts !== "undefined") {
            if (!missingFeatureChart) missingFeatureChart = echarts.init(container);
            const ordered = [...eda.missing].reverse();
            const isNarrow = container.clientWidth < 540;
            missingFeatureChart.setOption({
              animationDuration: 350,
              textStyle: { fontFamily: FONT_STACK },
              grid: { left: isNarrow ? 148 : 245, right: isNarrow ? 50 : 56, top: 10, bottom: 26 },
              tooltip: {
                trigger: "axis",
                axisPointer: { type: "none" },
                backgroundColor: "#182026",
                borderWidth: 0,
                padding: [10, 14],
                textStyle: { color: "#F8FAFC", fontSize: 12.5, fontFamily: FONT_STACK },
                formatter: (params) => {
                  const f = ordered[params[0].dataIndex];
                  const shareStr = f.missing_share > 0 && f.missing_share < 0.0005 ? "<0,1%" : fmtPct(f.missing_share, 1);
                  return [
                    `<b>${escapeHtml(f.label)}</b>`,
                    `<span style="color:#CBD5E1">Tên cột gốc:</span> ${escapeHtml(f.feature)}`,
                    `<span style="color:#CBD5E1">Số hồ sơ thiếu:</span> <b>${fmtInt(f.missing_rows)}</b>`,
                    `<span style="color:#CBD5E1">Tỷ lệ thiếu:</span> <b>${shareStr}</b>`,
                  ].join("<br/>");
                },
              },
              xAxis: {
                type: "value",
                min: 0,
                max: 100,
                interval: isNarrow ? 50 : 20,
                axisLine: { show: false },
                axisTick: { show: false },
                splitLine: { lineStyle: { color: "#EEF0EC" } },
                axisLabel: { color: "#6C7882", fontSize: 12, formatter: (v) => v + "%" },
              },
              yAxis: {
                type: "category",
                data: ordered.map((f) => f.label),
                axisLine: { lineStyle: { color: "#D0D6D1" } },
                axisTick: { show: false },
                axisLabel: { color: "#182026", fontSize: isNarrow ? 11.5 : 12.5, margin: 10 },
              },
              series: [
                {
                  type: "bar",
                  barMaxWidth: 24,
                  data: ordered.map((f) => ({
                    value: Number((f.missing_share * 100).toFixed(3)),
                    itemStyle: {
                      color: f.missing_share >= 0.2 ? ACCENT : BAR_MUTED,
                      borderRadius: [0, 6, 6, 0],
                    },
                  })),
                  label: {
                    show: true,
                    position: "right",
                    distance: 8,
                    color: "#182026",
                    fontSize: isNarrow ? 11.5 : 12.5,
                    fontWeight: 600,
                    formatter: (p) => {
                      const v = Number(p.value);
                      return v > 0 && v < 0.05 ? "<0,1%" : v.toFixed(1).replace(".", ",") + "%";
                    },
                  },
                },
              ],
            });
            missingFeatureChart.resize();
          }
        }

        // Chart 3: Sampling Targets stacked bar inside Tab 1
        const sampWrap = document.getElementById("dataset-sampling-wrap");
        if (DATA.sampling && DATA.sampling.length > 0) {
          sampWrap.style.display = "block";
          const container = document.getElementById("dataset-sampling-chart");
          if (typeof echarts !== "undefined") {
            if (!datasetSamplingChart) datasetSamplingChart = echarts.init(container);
            configureSamplingChartOption(datasetSamplingChart);
            datasetSamplingChart.resize();
          }
        }
      }

      function configureSamplingChartOption(chartInstance) {
        const maxAfter = Math.max(...DATA.sampling.map((s) => s.fraud_after));
        const yMaxSampling = Math.ceil((maxAfter * 1.24) / 10000) * 10000;
        chartInstance.setOption({
          animationDuration: 300,
          textStyle: { fontFamily: FONT_STACK },
          grid: { left: 68, right: 20, top: 56, bottom: 32 },
          legend: {
            top: 4,
            left: 68,
            textStyle: { color: "#495660", fontSize: 12.5 },
            itemWidth: 12,
            itemHeight: 12,
            itemGap: 18,
          },
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "none" },
            backgroundColor: "#182026",
            borderWidth: 0,
            padding: [10, 14],
            textStyle: { color: "#F8FAFC", fontSize: 12.5, fontFamily: FONT_STACK },
            formatter: (params) => {
              const s = DATA.sampling[params[0].dataIndex];
              return [
                `<b>${escapeHtml(s.version)}</b> · ${escapeHtml(s.scenario)}`,
                `<span style="color:#CBD5E1">Gian lận gốc:</span> ${fmtInt(s.fraud_before)}`,
                `<span style="color:#CBD5E1">Gian lận thêm mới:</span> +${fmtInt(s.fraud_added)}`,
                `<span style="color:#CBD5E1">Tổng gian lận sau xử lý:</span> <b>${fmtInt(s.fraud_after)}</b>`,
                `<span style="color:#CBD5E1">Hồ sơ hợp lệ:</span> ${fmtInt(s.legit)}`,
                `<span style="color:#CBD5E1">Tỷ lệ gian lận / hợp lệ:</span> ${fmtPct(s.actual_target_ratio, 1)}`,
                `<span style="color:#CBD5E1">Nguồn số liệu:</span> ${escapeHtml(s.count_source_vi)}`,
              ].join("<br/>");
            },
          },
          xAxis: {
            type: "category",
            data: DATA.sampling.map((s) => s.version),
            axisLine: { lineStyle: { color: "#D0D6D1" } },
            axisTick: { show: false },
            axisLabel: { color: "#182026", fontWeight: 600, fontSize: 13, rotate: 0 },
          },
          yAxis: {
            type: "value",
            min: 0,
            max: yMaxSampling,
            axisLine: { show: false },
            axisTick: { show: false },
            splitLine: { lineStyle: { color: "#EEF0EC" } },
            axisLabel: { color: "#6C7882", fontSize: 12, formatter: (v) => fmtInt(v) },
          },
          series: [
            {
              name: "Gian lận gốc",
              type: "bar",
              stack: "fraud",
              barMaxWidth: 54,
              itemStyle: { color: BAR_MUTED },
              data: DATA.sampling.map((s) => s.fraud_before),
            },
            {
              name: "Gian lận thêm mới",
              type: "bar",
              stack: "fraud",
              barMaxWidth: 54,
              itemStyle: { color: ACCENT, borderRadius: [5, 5, 0, 0] },
              data: DATA.sampling.map((s) => s.fraud_added),
              label: {
                show: true,
                position: "top",
                distance: 6,
                color: "#182026",
                fontSize: 12.5,
                fontWeight: 600,
                formatter: (p) => fmtInt(DATA.sampling[p.dataIndex].fraud_after),
              },
            },
          ],
        });
      }

      // ================================================================
      // TAB 2: METHODS CATALOG
      // ================================================================
      function renderMethodsTabStatic() {
        document.getElementById("methods-summary").textContent = DATA.insights.methods_summary;
        document.getElementById("suite-compare-heading").textContent = DATA.insights.suite_compare_title;
        renderSuiteFilters();
        renderSuitesCatalog();
      }

      function renderSuiteFilters() {
        const wrap = document.getElementById("suite-filters");
        const cat = DATA.methods_catalog;
        const buttons = [{ key: "all", label: `Tất cả (${cat.total_methods})` }].concat(
          cat.suites.map((s) => ({ key: s.suite, label: `${s.display_name} (${s.method_count})` }))
        );

        wrap.innerHTML = "";
        buttons.forEach((b) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "suite-filter-btn" + (selectedSuiteFilter === b.key ? " active" : "");
          btn.textContent = b.label;
          btn.addEventListener("click", () => {
            selectedSuiteFilter = b.key;
            renderSuiteFilters();
            renderSuitesCatalog();
          });
          wrap.appendChild(btn);
        });
      }

      function renderSuitesCatalog() {
        const listEl = document.getElementById("suites-list");
        const suites = DATA.methods_catalog.suites.filter(
          (s) => selectedSuiteFilter === "all" || s.suite === selectedSuiteFilter
        );

        listEl.innerHTML = suites
          .map((s) => {
            const cardsHtml = s.methods
              .map((m) => {
                const won = m.won_versions && m.won_versions.length > 0;
                const badgeHtml = won
                  ? `<span class="win-pill">★ Đứng đầu ${escapeHtml(m.won_versions.join(", "))}</span>`
                  : `<span class="role-pill">${escapeHtml(m.role)}</span>`;
                return `
                  <div class="method-card${won ? " is-winner" : ""}">
                    <div class="method-card-top">
                      <span class="method-card-name">${escapeHtml(m.display_name)}</span>
                      ${badgeHtml}
                    </div>
                    <p class="method-card-desc">${escapeHtml(m.desc)}</p>
                    <div class="method-card-foot">
                      <span>AP T7 cao nhất: <strong>${fmtAP(m.best_ap_m7)}</strong> (${escapeHtml(m.best_version)})</span>
                      <span>TB 6 phiên bản: ${fmtAP(m.mean_ap_m7)}</span>
                    </div>
                  </div>
                `;
              })
              .join("");

            return `
              <article class="suite-block">
                <div class="suite-header">
                  <div>
                    <div class="suite-title-row">
                      <h3 class="suite-title">Họ ${escapeHtml(s.display_name)} (${s.method_count} cấu hình)</h3>
                      <span class="suite-tag">${escapeHtml(s.backbone)}</span>
                    </div>
                    <div class="suite-source">Nguồn tham chiếu: ${escapeHtml(s.source)}</div>
                  </div>
                  <div class="suite-stat-box">
                    <div class="suite-stat-num">Đỉnh AP T7: ${fmtAP(s.best_ap_m7)}</div>
                    <div class="section-caption">${escapeHtml(s.best_method_display)} · ${escapeHtml(s.best_version)}</div>
                  </div>
                </div>
                <p class="suite-summary-text">${escapeHtml(s.summary)}</p>
                <div class="suite-note">${escapeHtml(s.note)}</div>
                <div class="methods-grid">${cardsHtml}</div>
              </article>
            `;
          })
          .join("");
      }

      function renderSuiteCompareChart() {
        const container = document.getElementById("suite-compare-chart");
        if (typeof echarts === "undefined") return;
        if (!suiteCompareChart) suiteCompareChart = echarts.init(container);

        const rows = DATA.methods_catalog.suite_chart;
        const maxVal = Math.max(...rows.map((r) => r.best_ap_m7));
        const xMax = Math.ceil((maxVal + 0.03) * 20) / 20;

        suiteCompareChart.setOption({
          animationDuration: 350,
          textStyle: { fontFamily: FONT_STACK },
          grid: { left: 132, right: 64, top: 10, bottom: 26 },
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "none" },
            backgroundColor: "#182026",
            borderWidth: 0,
            padding: [10, 14],
            textStyle: { color: "#F8FAFC", fontSize: 12.5, fontFamily: FONT_STACK },
            formatter: (params) => {
              const s = rows[params[0].dataIndex];
              return [
                `<b>Họ ${escapeHtml(s.display_name)}</b>`,
                `<span style="color:#CBD5E1">AP tháng 7 cao nhất:</span> <b>${fmtAP(s.best_ap_m7)}</b>`,
                `<span style="color:#CBD5E1">Cấu hình đạt đỉnh:</span> ${escapeHtml(s.best_method_display)} (${escapeHtml(s.best_version)})`,
                `<span style="color:#CBD5E1">AP T7 trung bình toàn họ:</span> ${fmtAP(s.mean_ap_m7)}`,
              ].join("<br/>");
            },
          },
          xAxis: {
            type: "value",
            min: 0,
            max: xMax,
            interval: 0.05,
            axisLine: { show: false },
            axisTick: { show: false },
            splitLine: { lineStyle: { color: "#EEF0EC" } },
            axisLabel: { color: "#6C7882", fontSize: 12, formatter: (v) => v.toFixed(2).replace(".", ",") },
          },
          yAxis: {
            type: "category",
            data: rows.map((r) => r.display_name),
            axisLine: { lineStyle: { color: "#D0D6D1" } },
            axisTick: { show: false },
            axisLabel: { color: "#182026", fontWeight: 600, fontSize: 13, margin: 12 },
          },
          series: [
            {
              type: "bar",
              barMaxWidth: 26,
              data: rows.map((r) => ({
                value: r.best_ap_m7,
                itemStyle: {
                  color: r.is_top_tier ? ACCENT : BAR_MUTED,
                  borderRadius: [0, 6, 6, 0],
                },
              })),
              label: {
                show: true,
                position: "right",
                distance: 8,
                color: "#182026",
                fontSize: 13,
                fontWeight: 700,
                formatter: (p) => fmtAP(p.value),
              },
            },
          ],
        });
        suiteCompareChart.resize();
      }

      // ================================================================
      // TAB 3: CORE RESULTS (5.1, 5.2, 5.3, 5.4)
      // ================================================================
      function leaderTooltipHtml(rec) {
        const tieText = rec.is_tied
          ? `<div class="tip-note">Đồng hạng: ${escapeHtml(rec.tied_display_names.join(", "))} (nhánh LSR chọn trùng đúng mô hình LightGBM gốc).</div>`
          : "";
        const r2Names = rec.rank2_display_names.join(" = ");
        return `
          <div class="tip-head">${escapeHtml(rec.version)} · ${escapeHtml(rec.leader_display_name)}</div>
          <div class="tip-grid">
            <span class="tip-k">AP tháng 7</span><span class="tip-v">${fmtAP(rec.ap_m7_mean)} ± ${fmtAP(rec.ap_m7_std)}</span>
            <span class="tip-k">AP tháng 6</span><span class="tip-v">${fmtAP(rec.ap_m6_mean)} ± ${fmtAP(rec.ap_m6_std)}</span>
            <span class="tip-k">Bắt đúng gian lận (Recall)</span><span class="tip-v">${fmtPct(rec.recall_m7_mean, 1)}</span>
            <span class="tip-k">Cảnh báo nhầm (FPR ≤ 5%)</span><span class="tip-v">${fmtPct(rec.fpr_m7_mean, 1)}</span>
            <span class="tip-k">Độ trúng cảnh báo</span><span class="tip-v">${fmtPct(rec.precision_m7_mean, 1)}</span>
            <span class="tip-k">Chênh nhầm theo tuổi</span><span class="tip-v">${fmtGapPP(rec.fpr_gap_age_m7_mean)}</span>
          </div>
          <div class="tip-note"><b>Hạng 2 tháng 6:</b> ${escapeHtml(r2Names)} (${fmtAP(rec.rank2_ap_m6_mean)})</div>
          ${tieText}
        `;
      }

      function rowTooltipHtml(row, version) {
        return `
          <div class="tip-head">${escapeHtml(version)} · ${escapeHtml(row.display_name)}</div>
          <div class="tip-grid">
            <span class="tip-k">Họ phương pháp</span><span class="tip-v">${escapeHtml(row.suite_display)}</span>
            <span class="tip-k">AP tháng 6</span><span class="tip-v">${fmtAP(row.ap_m6_mean)} ± ${fmtAP(row.ap_m6_std)}</span>
            <span class="tip-k">AP tháng 7</span><span class="tip-v">${fmtAP(row.ap_m7_mean)} ± ${fmtAP(row.ap_m7_std)}</span>
            <span class="tip-k">ROC-AUC tháng 7</span><span class="tip-v">${fmtAP(row.roc_auc_m7_mean)}</span>
            <span class="tip-k">Bắt đúng gian lận (Recall)</span><span class="tip-v">${fmtPct(row.recall_m7_mean, 1)}</span>
            <span class="tip-k">Cảnh báo nhầm (FPR)</span><span class="tip-v">${fmtPct(row.fpr_m7_mean, 1)}</span>
            <span class="tip-k">Độ trúng cảnh báo</span><span class="tip-v">${fmtPct(row.precision_m7_mean, 1)}</span>
            <span class="tip-k">Chênh nhầm theo tuổi</span><span class="tip-v">${fmtGapPP(row.fpr_gap_m7_mean)}</span>
          </div>
        `;
      }

      function renderResultsTabStatic() {
        document.getElementById("page-summary").textContent = DATA.insights.page_summary;
        document.getElementById("cards-heading").textContent = DATA.insights.cards_title;
        document.getElementById("bar-heading").textContent = DATA.insights.bar_title;
        document.getElementById("heatmap-heading").textContent = DATA.insights.heatmap_title;
        document.getElementById("regret-heading").textContent = DATA.insights.regret_title;
        document.getElementById("sampling-heading").textContent = DATA.insights.sampling_title;
        renderCards();
        renderVersionTabs();
        renderRankingTable();
        if (!DATA.sampling || DATA.sampling.length === 0) {
          document.getElementById("ext-summary-caption").textContent =
            "Bản đồ nhiệt 22 phương pháp × 6 phiên bản và kiểm chứng mức thiệt chọn bằng tháng 6.";
        }
      }

      function renderCards() {
        const grid = document.getElementById("cards-grid");
        grid.innerHTML = "";

        DATA.leaders.forEach((rec) => {
          const card = document.createElement("button");
          card.type = "button";
          card.className = "leader-card" + (rec.version === selectedVersion ? " active" : "");
          card.dataset.version = rec.version;

          const isBest = rec.version === DATA.best_m7_version;
          const bestHtml = isBest ? `<span class="best-pill">★ Cao nhất</span>` : "";

          const tieHtml = rec.is_tied
            ? `<div class="tie-note">đồng hạng với ${escapeHtml(rec.tied_display_names.join(", "))}</div>`
            : "";

          const warnHtml = rec.near_rank2_within_1sd
            ? `<span class="warn-pill">≈ ngang hạng 2</span>`
            : "<span></span>";

          card.innerHTML = `
            <div class="card-top">
              <div class="card-top-left">
                <span class="version-pill">${escapeHtml(rec.version)}</span>
                <span class="scenario-text" title="${escapeHtml(rec.scenario)}">${escapeHtml(rec.scenario)}</span>
              </div>
            </div>
            <div class="card-method-block">
              <div class="leader-name">${escapeHtml(rec.leader_display_name)}</div>
              ${tieHtml}
            </div>
            <div class="card-kpi-block">
              <div class="kpi-row">
                <span class="kpi-value">${fmtAP(rec.ap_m7_mean)}</span>
                <span class="kpi-unit">AP tháng 7</span>
                ${bestHtml}
              </div>
              <div class="m6-sub">chọn nhờ AP tháng 6 = ${fmtAP(rec.ap_m6_mean)}</div>
            </div>
            <div class="card-footer">
              ${warnHtml}
              <span class="card-cta">${detailOpenVersion === rec.version ? "Đang mở" : "Chi tiết →"}</span>
            </div>
          `;

          card.addEventListener("mouseenter", (e) => showTip(leaderTooltipHtml(rec), e.clientX, e.clientY));
          card.addEventListener("mousemove", (e) => moveTip(e.clientX, e.clientY));
          card.addEventListener("mouseleave", hideTip);
          card.addEventListener("click", () => selectVersion(rec.version, true));

          grid.appendChild(card);
        });
      }

      function renderDetailPanel() {
        const panel = document.getElementById("detail-panel");
        if (!detailOpenVersion) {
          panel.classList.remove("open");
          panel.innerHTML = "";
          return;
        }
        const rec = DATA.leaders.find((r) => r.version === detailOpenVersion);
        if (!rec) return;

        const tieNote = rec.is_tied
          ? ` · Đồng hạng với ${escapeHtml(rec.tied_display_names.join(", "))}`
          : "";
        const r2Names = rec.rank2_display_names.join(" = ");
        const proximityText = rec.near_rank2_within_1sd
          ? `Trên tháng 6, cấu hình này dẫn sát nút hạng 2 (${escapeHtml(r2Names)}, AP = ${fmtAP(rec.rank2_ap_m6_mean)}) với khoảng cách nhỏ hơn biến động giữa 3 lần chạy.`
          : `Trên tháng 6, cấu hình này vượt rõ ràng hạng 2 (${escapeHtml(r2Names)}, AP = ${fmtAP(rec.rank2_ap_m6_mean)}) lớn hơn biên độ biến động giữa 3 lần chạy.`;
        const lsrNote = rec.is_tied
          ? " Lý do đồng hạng: nhánh LSR chọn trùng đúng mô hình LightGBM gốc nên cho số liệu giống hệt."
          : "";

        panel.innerHTML = `
          <div class="detail-header">
            <div>
              <div class="detail-title">Chi tiết ${escapeHtml(rec.version)} · ${escapeHtml(rec.leader_display_name)}${tieNote}</div>
              <div class="section-caption">${escapeHtml(rec.scenario)} · Chỉ số tháng 7 tại ngưỡng cảnh báo khóa từ tháng 6 (trung bình qua 3 seed)</div>
            </div>
            <button type="button" class="detail-close" id="close-detail-btn">Đóng ✕</button>
          </div>
          <div class="detail-metrics">
            <div class="detail-item">
              <span class="detail-label">AP tháng 7</span>
              <span class="detail-val">${fmtAP(rec.ap_m7_mean)} ± ${fmtAP(rec.ap_m7_std)}</span>
              <span class="detail-hint">Độ đo chính</span>
            </div>
            <div class="detail-item">
              <span class="detail-label">AP tháng 6</span>
              <span class="detail-val">${fmtAP(rec.ap_m6_mean)} ± ${fmtAP(rec.ap_m6_std)}</span>
              <span class="detail-hint">Dùng để chọn</span>
            </div>
            <div class="detail-item">
              <span class="detail-label">Bắt đúng gian lận</span>
              <span class="detail-val">${fmtPct(rec.recall_m7_mean, 1)}</span>
              <span class="detail-hint">Recall tháng 7</span>
            </div>
            <div class="detail-item">
              <span class="detail-label">Cảnh báo nhầm</span>
              <span class="detail-val">${fmtPct(rec.fpr_m7_mean, 1)}</span>
              <span class="detail-hint">FPR ≤ 5%</span>
            </div>
            <div class="detail-item">
              <span class="detail-label">Độ trúng cảnh báo</span>
              <span class="detail-val">${fmtPct(rec.precision_m7_mean, 1)}</span>
              <span class="detail-hint">Precision tháng 7</span>
            </div>
            <div class="detail-item">
              <span class="detail-label">Chênh theo tuổi</span>
              <span class="detail-val">${fmtGapPP(rec.fpr_gap_age_m7_mean)}</span>
              <span class="detail-hint">Nhóm ≥50 vs &lt;50</span>
            </div>
          </div>
          <div class="detail-footnote">${proximityText}${lsrNote}</div>
        `;
        panel.classList.add("open");
        document.getElementById("close-detail-btn").addEventListener("click", () => {
          detailOpenVersion = null;
          renderDetailPanel();
          renderCards();
        });
      }

      function isTopCluster(ap) {
        return DATA.max_leader_m7 - ap < DROP_THRESHOLD;
      }

      function renderBarLegend() {
        const hasDrop = DATA.leaders.some((r) => !isTopCluster(r.ap_m7_mean));
        const el = document.getElementById("bar-legend");
        if (!hasDrop) {
          el.innerHTML = "";
          return;
        }
        el.innerHTML = `
          <span class="bar-legend-item"><span class="legend-dot" style="background:${ACCENT}"></span>Nhóm hiệu quả cao</span>
          <span class="bar-legend-item"><span class="legend-dot" style="background:${BAR_MUTED}"></span>Giảm rõ rệt</span>
        `;
      }

      function renderBarChart() {
        renderBarLegend();
        const container = document.getElementById("version-bar-chart");
        const maxVal = Math.max(...DATA.leaders.map((r) => r.ap_m7_mean));
        const yMax = Math.ceil((maxVal + 0.025) * 20) / 20;

        if (typeof echarts === "undefined") {
          renderBarChartSvgFallback(container, yMax);
          return;
        }

        if (!barChart) {
          barChart = echarts.init(container);
          barChart.on("click", (params) => {
            const rec = DATA.leaders[params.dataIndex];
            if (rec) selectVersion(rec.version, true);
          });
        }

        const isNarrow = container.clientWidth < 500;
        barChart.setOption({
          animationDuration: 350,
          textStyle: { fontFamily: FONT_STACK },
          grid: { left: isNarrow ? 38 : 48, right: isNarrow ? 10 : 20, top: 32, bottom: 32 },
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "none" },
            backgroundColor: "#182026",
            borderWidth: 0,
            padding: [10, 14],
            textStyle: { color: "#F8FAFC", fontSize: 12.5, fontFamily: FONT_STACK },
            formatter: (params) => {
              const rec = DATA.leaders[params[0].dataIndex];
              const tieStr = rec.is_tied
                ? `<br/><span style="color:#CBD5E1">Đồng hạng: ${escapeHtml(rec.tied_display_names.join(", "))}</span>`
                : "";
              return [
                `<b>${escapeHtml(rec.version)}</b> · ${escapeHtml(rec.scenario)}`,
                `${escapeHtml(rec.leader_display_name)}${tieStr}`,
                `<span style="color:#CBD5E1">AP tháng 7:</span> <b>${fmtAP(rec.ap_m7_mean)} ± ${fmtAP(rec.ap_m7_std)}</b>`,
                `<span style="color:#CBD5E1">AP tháng 6:</span> ${fmtAP(rec.ap_m6_mean)} ± ${fmtAP(rec.ap_m6_std)}`,
                `<span style="color:#CBD5E1">Bắt gian lận / Báo nhầm:</span> ${fmtPct(rec.recall_m7_mean, 1)} / ${fmtPct(rec.fpr_m7_mean, 1)}`,
              ].join("<br/>");
            },
          },
          xAxis: {
            type: "category",
            data: DATA.leaders.map((r) => r.version),
            axisLine: { lineStyle: { color: "#D0D6D1" } },
            axisTick: { show: false },
            axisLabel: { color: "#182026", fontSize: 13, fontWeight: 600, margin: 12, rotate: 0 },
          },
          yAxis: {
            type: "value",
            min: 0,
            max: yMax,
            interval: 0.05,
            axisLine: { show: false },
            axisTick: { show: false },
            splitLine: { lineStyle: { color: "#EEF0EC" } },
            axisLabel: { color: "#6C7882", fontSize: 12, formatter: (v) => v.toFixed(2).replace(".", ",") },
          },
          series: [
            {
              type: "bar",
              barMaxWidth: isNarrow ? 34 : 58,
              data: DATA.leaders.map((r) => {
                const high = isTopCluster(r.ap_m7_mean);
                return {
                  value: r.ap_m7_mean,
                  itemStyle: { color: high ? ACCENT : BAR_MUTED, borderRadius: [7, 7, 0, 0] },
                  label: { color: high ? "#182026" : "#495660" },
                };
              }),
              label: {
                show: true,
                position: "top",
                distance: 8,
                fontSize: isNarrow ? 11.5 : 13,
                fontWeight: 700,
                formatter: (p) => fmtAP(p.value),
              },
              emphasis: { itemStyle: { color: ACCENT_HOVER } },
            },
          ],
        });
        barChart.resize();
      }

      function renderBarChartSvgFallback(container, yMax) {
        const w = 960, h = 280;
        const padL = 52, padR = 20, padT = 34, padB = 34;
        const plotW = w - padL - padR, plotH = h - padT - padB;
        const step = plotW / DATA.leaders.length;
        const barW = Math.min(58, step * 0.48);

        let ticksHtml = "";
        for (let v = 0; v <= yMax + 1e-9; v += 0.05) {
          const y = padT + plotH - (v / yMax) * plotH;
          ticksHtml += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#EEF0EC" />`;
          ticksHtml += `<text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-size="12" fill="#6C7882">${v.toFixed(2).replace(".", ",")}</text>`;
        }

        let barsHtml = "";
        DATA.leaders.forEach((rec, i) => {
          const cx = padL + step * (i + 0.5);
          const bh = (rec.ap_m7_mean / yMax) * plotH;
          const by = padT + plotH - bh;
          const fill = isTopCluster(rec.ap_m7_mean) ? ACCENT : BAR_MUTED;
          barsHtml += `
            <rect x="${cx - barW / 2}" y="${by}" width="${barW}" height="${bh}" rx="7" fill="${fill}" style="cursor:pointer" data-v="${rec.version}" />
            <text x="${cx}" y="${by - 8}" text-anchor="middle" font-size="13" font-weight="700" fill="#182026">${fmtAP(rec.ap_m7_mean)}</text>
            <text x="${cx}" y="${h - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#182026">${rec.version}</text>
          `;
        });

        container.innerHTML = `<svg class="svg-fallback" viewBox="0 0 ${w} ${h}" role="img" aria-label="Biểu đồ AP tháng 7 theo phiên bản">${ticksHtml}<line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#D0D6D1" />${barsHtml}</svg>`;
        container.querySelectorAll("rect[data-v]").forEach((el) => {
          el.addEventListener("click", () => selectVersion(el.dataset.v, true));
        });
      }

      function renderVersionTabs() {
        const tabs = document.getElementById("version-tabs");
        tabs.innerHTML = "";
        DATA.versions.forEach((v) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.role = "tab";
          btn.className = "v-tab" + (v === selectedVersion ? " active" : "");
          btn.setAttribute("aria-selected", v === selectedVersion ? "true" : "false");
          btn.textContent = v;
          btn.addEventListener("click", () => selectVersion(v, false));
          tabs.appendChild(btn);
        });
      }

      function renderRankingTable() {
        const rec = DATA.leaders.find((r) => r.version === selectedVersion);
        const rows = DATA.rankings[selectedVersion] || [];
        const visibleRows = showAllMethods ? rows : rows.slice(0, 5);
        const maxM7 = Math.max(...rows.map((r) => r.ap_m7_mean), 0.001);

        const tieDesc = rec.is_tied ? ` (đồng hạng ${rec.tied_display_names.join(", ")})` : "";
        const marginDesc = rec.near_rank2_within_1sd ? "dẫn đầu sát nút hạng 2" : "bỏ xa hạng 2";

        document.getElementById("rank-heading").textContent =
          `${rec.version}: ${rec.leader_display_name}${tieDesc} ${marginDesc}`;
        document.getElementById("rank-caption").textContent =
          `${rec.scenario} · Xếp theo AP tháng 6 từ cao xuống thấp · Rê chuột lên từng dòng xem tỷ lệ bắt gian lận và cảnh báo nhầm.`;

        const tbody = document.getElementById("rank-tbody");
        tbody.innerHTML = "";

        visibleRows.forEach((row) => {
          const tr = document.createElement("tr");
          if (row.rank === 1) tr.className = "rank-leader";

          const barPct = Math.max(4, Math.min(100, (row.ap_m7_mean / maxM7) * 100));
          const tieBadge = row.is_tied ? `<span class="tie-badge">đồng hạng</span>` : "";

          tr.innerHTML = `
            <td class="col-rank"><span class="rank-badge">${row.rank}</span></td>
            <td class="col-method">
              <div class="method-cell-name">${escapeHtml(row.display_name)}${tieBadge}</div>
              <div class="method-cell-suite">${escapeHtml(row.suite_display)}</div>
            </td>
            <td class="col-m6 num">${fmtAP(row.ap_m6_mean)}</td>
            <td class="col-m7 num">
              <div class="bar-cell">
                <div class="bar-track" aria-hidden="true">
                  <div class="bar-fill" style="width: ${barPct.toFixed(1)}%"></div>
                </div>
                <span class="bar-num">${fmtAP(row.ap_m7_mean)}</span>
              </div>
            </td>
          `;

          tr.addEventListener("mouseenter", (e) => showTip(rowTooltipHtml(row, selectedVersion), e.clientX, e.clientY));
          tr.addEventListener("mousemove", (e) => moveTip(e.clientX, e.clientY));
          tr.addEventListener("mouseleave", hideTip);

          tbody.appendChild(tr);
        });

        const toggleBtn = document.getElementById("toggle-all-btn");
        toggleBtn.textContent = showAllMethods
          ? "Thu gọn về top 5 ▴"
          : `Xem đủ ${rows.length} phương pháp ▾`;
      }

      document.getElementById("toggle-all-btn").addEventListener("click", () => {
        showAllMethods = !showAllMethods;
        renderRankingTable();
      });

      function renderHeatmap() {
        const container = document.getElementById("heatmap-chart");
        if (typeof echarts === "undefined") {
          container.innerHTML = '<div class="section-caption">Cần kết nối CDN ECharts để hiển thị bản đồ nhiệt tương tác.</div>';
          return;
        }
        if (!heatmapChart) heatmapChart = echarts.init(container);

        const cellLookup = {};
        const seriesData = DATA.heatmap.cells.map((c) => {
          cellLookup[`${c.x}_${c.y}`] = c;
          return [c.x, c.y, c.ap_m7_mean];
        });

        const isNarrow = container.clientWidth < 560;
        heatmapChart.setOption({
          animationDuration: 300,
          textStyle: { fontFamily: FONT_STACK },
          grid: { left: isNarrow ? 148 : 215, right: isNarrow ? 10 : 24, top: 14, bottom: 68 },
          tooltip: {
            position: "top",
            backgroundColor: "#182026",
            borderWidth: 0,
            padding: [10, 14],
            textStyle: { color: "#F8FAFC", fontSize: 12.5, fontFamily: FONT_STACK },
            formatter: (params) => {
              const c = cellLookup[`${params.value[0]}_${params.value[1]}`];
              if (!c) return "";
              return [
                `<b>${escapeHtml(c.version)} · ${escapeHtml(c.display_name)}</b>`,
                `<span style="color:#CBD5E1">Họ:</span> ${escapeHtml(c.suite_display)} · Hạng ${c.rank_m6} tháng 6`,
                `<span style="color:#CBD5E1">AP tháng 7:</span> <b>${fmtAP(c.ap_m7_mean)} ± ${fmtAP(c.ap_m7_std)}</b>`,
                `<span style="color:#CBD5E1">AP tháng 6:</span> ${fmtAP(c.ap_m6_mean)}`,
                `<span style="color:#CBD5E1">Bắt gian lận / Báo nhầm:</span> ${fmtPct(c.recall_m7_mean, 1)} / ${fmtPct(c.fpr_m7_mean, 1)}`,
              ].join("<br/>");
            },
          },
          xAxis: {
            type: "category",
            data: DATA.heatmap.versions,
            axisLine: { show: false },
            axisTick: { show: false },
            axisLabel: { color: "#182026", fontWeight: 600, fontSize: 12.5, rotate: 0 },
          },
          yAxis: {
            type: "category",
            data: DATA.heatmap.methods.map((m) => m.display_name),
            axisLine: { show: false },
            axisTick: { show: false },
            axisLabel: { color: "#495660", fontSize: 12, margin: 10 },
          },
          visualMap: {
            min: DATA.heatmap.min_ap,
            max: DATA.heatmap.max_ap,
            calculable: false,
            orient: "horizontal",
            left: "center",
            bottom: 8,
            itemWidth: 12,
            itemHeight: 168,
            text: ["Cao (" + fmtAP(DATA.heatmap.max_ap) + ")", "Thấp (" + fmtAP(DATA.heatmap.min_ap) + ")"],
            textStyle: { color: "#495660", fontSize: 12 },
            inRange: { color: ["#F0F3F2", "#CBE4E4", "#7BB8BA", "#378B8E", ACCENT] },
          },
          series: [
            {
              type: "heatmap",
              data: seriesData,
              label: { show: false },
              itemStyle: { borderColor: "#FFFFFF", borderWidth: 2, borderRadius: 4 },
              emphasis: { itemStyle: { borderColor: "#182026", borderWidth: 1.5 } },
            },
          ],
        });
        heatmapChart.resize();
      }

      function renderRegretTable() {
        const tbody = document.getElementById("regret-tbody");
        tbody.innerHTML = "";
        DATA.leaders.forEach((rec) => {
          const tr = document.createElement("tr");
          if (rec.matches_oracle_m7) tr.className = "rank-leader";
          const chosenLabel = rec.is_tied
            ? `${rec.leader_display_name} (= ${rec.tied_display_names.join(", ")})`
            : rec.leader_display_name;
          const oracleLabel = rec.oracle_best_m7_display_names.join(" = ");
          const regretCell = rec.matches_oracle_m7
            ? `<span class="optimal-pill">Khớp tối ưu</span>`
            : `<strong>−${fmtAP(rec.selection_regret_m7)}</strong>`;

          tr.innerHTML = `
            <td><span class="version-pill">${escapeHtml(rec.version)}</span></td>
            <td>
              <div class="method-cell-name">${escapeHtml(chosenLabel)}</div>
              <div class="method-cell-suite">AP tháng 7 = ${fmtAP(rec.ap_m7_mean)}</div>
            </td>
            <td>
              <div class="method-cell-name">${escapeHtml(oracleLabel)}</div>
              <div class="method-cell-suite">AP tháng 7 = ${fmtAP(rec.oracle_best_m7_ap)}</div>
            </td>
            <td class="num">${regretCell}</td>
          `;
          tbody.appendChild(tr);
        });
      }

      function renderSamplingChart() {
        const block = document.getElementById("sampling-block");
        if (!DATA.sampling || DATA.sampling.length === 0) {
          block.style.display = "none";
          return;
        }
        block.style.display = "flex";
        const container = document.getElementById("sampling-chart");
        if (typeof echarts === "undefined") return;
        if (!samplingChart) samplingChart = echarts.init(container);
        configureSamplingChartOption(samplingChart);
        samplingChart.resize();
      }

      function selectVersion(version, openDetail) {
        selectedVersion = version;
        if (openDetail) {
          detailOpenVersion = detailOpenVersion === version ? null : version;
        }
        renderCards();
        renderDetailPanel();
        if (activeTab === "results") renderBarChart();
        renderVersionTabs();
        renderRankingTable();
      }

      const extDetails = document.getElementById("extensions-details");
      const extChevron = document.getElementById("ext-chevron");
      extDetails.addEventListener("toggle", () => {
        extChevron.textContent = extDetails.open ? "Thu gọn ▴" : "Mở xem ▾";
        if (extDetails.open && activeTab === "results") {
          requestAnimationFrame(() => {
            renderHeatmap();
            renderRegretTable();
            renderSamplingChart();
          });
        }
      });

      window.addEventListener("resize", () => {
        if (activeTab === "dataset") {
          if (fraudMonthChart) fraudMonthChart.resize();
          if (missingFeatureChart) missingFeatureChart.resize();
          if (datasetSamplingChart) datasetSamplingChart.resize();
        } else if (activeTab === "methods") {
          if (suiteCompareChart) suiteCompareChart.resize();
        } else if (activeTab === "results") {
          if (barChart) barChart.resize();
          if (extDetails.open) {
            if (heatmapChart) heatmapChart.resize();
            if (samplingChart) samplingChart.resize();
          }
        }
      });

      // Boot all 3 tabs' static content, then activate requested hash or default Tab 1 ("dataset")
      renderDatasetTabStatic();
      renderMethodsTabStatic();
      renderResultsTabStatic();

      const hashTab = window.location.hash.replace("#", "").trim();
      switchTab(["dataset", "methods", "results"].includes(hashTab) ? hashTab : "dataset", false);
    })();
  </script>
</body>
</html>
"""


def write_dashboard_html(payload: dict[str, Any], out_path: Path) -> None:
    """Embed computed JSON payload cleanly into self-contained bi_dashboard.html."""
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    rendered = HTML_TEMPLATE.replace("__BI_DATA_JSON__", safe_json)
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
        description="Dựng dashboard BI tự chứa 3 tab (bi_dashboard.html) và leaders.csv từ data_versions/bi_metrics.csv."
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
        methods_data = build_methods_catalog_payload(ranked_all, leader_records)
        insights = generate_dynamic_insights(leader_records, ranked_all, sampling_records, eda_data, methods_data)
        payload = build_dashboard_payload(
            leader_records, ranked_all, sampling_records, eda_data, methods_data, insights
        )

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
