"""Export aggregate BAF report tables and figures from audited local evidence."""

from argparse import ArgumentParser
import hashlib
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from baf_ccrw_e import ROOT, baf, reporting
from baf_variants_notebooks import BI_COLUMNS, BI_KEYS
from data_versions import BASE_SHA256, VERSIONS


def setup_output(root):
    for name in ("eda", "data_versions", "ccrw_e"):
        (root / name).mkdir(parents=True, exist_ok=True)


def save_plot(fig, output):
    fig.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def eda(frame, output):
    month = frame.groupby("month").fraud_bool.agg(rows="size", fraud="sum").reset_index()
    month["legit"] = month["rows"] - month["fraud"]
    month["fraud_share"] = month["fraud"] / month["rows"]
    columns = baf.clean_features(frame)
    missing = columns.isna().sum().rename("missing_rows").sort_values(ascending=False).rename_axis("feature").reset_index()
    missing["missing_share"] = missing["missing_rows"] / len(frame)
    reporting.write_csv(month, output / "class_by_month.csv")
    reporting.write_csv(missing, output / "missing_by_feature.csv")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", gridspec_kw={"width_ratios": [0.9, 1.3]})
    ax.bar(month["month"], month.fraud_share * 100, color=["#197d78"] * 6 + ["#bb7428", "#7953a1"])
    ax.set(xlabel="Tháng", ylabel="Tỷ lệ gian lận (%)", title="Gian lận theo tháng", xticks=month["month"])
    top = missing[missing.missing_rows.gt(0)].head(8).iloc[::-1]
    bx.barh(top.feature, top.missing_share * 100, color="#197d78")
    bx.set(xlabel="Tỷ lệ thiếu (%)", title="Biến có giá trị thiếu sau làm sạch")
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
    save_plot(fig, output / "base_overview.png")


def validation_leaders(summary, output):
    keys = ["version", "suite", "method"]
    validation = summary.loc[summary.month.eq(6)].copy()
    best = validation.groupby("version").ap_mean.transform("max")
    leaders = validation.loc[best.sub(validation.ap_mean).le(1e-12), keys + ["ap_mean"]]
    test = summary.loc[summary.month.eq(7), keys + ["ap_mean"]]
    leaders = leaders.merge(test, on=keys, validate="one_to_one", suffixes=("_month_6", "_month_7"))
    leaders = leaders.sort_values(keys)
    reporting.write_csv(leaders, output / "validation_leaders.csv")

    shown = leaders.drop_duplicates("version")
    labels = [f"{row.version}\n{row.method}" for row in shown.itertuples()]
    x = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    ax.bar(x - 0.18, shown.ap_mean_month_6, 0.36, label="Tháng 6", color="#197d78")
    ax.bar(x + 0.18, shown.ap_mean_month_7, 0.36, label="Tháng 7", color="#7953a1")
    ax.set(title="AP của cấu hình đứng đầu tháng 6 theo phiên bản",
           ylabel="AP trung bình qua 3 seed", xticks=x, xticklabels=labels)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save_plot(fig, output / "validation_leaders.png")


def versions_report(full, output):
    frames, splits, coverage, sources = [], [], [], []
    expected = None
    for version in VERSIONS:
        file = full / version / f"{version}_bi_metrics.csv"
        counts = full / version / "prepared/data_summary.csv"
        if counts.is_file():
            summary = pd.read_csv(counts)
            if set(summary["version"]) != {version}:
                raise ValueError(f"Unexpected version in {counts}")
            splits.append(summary)
            sources.append(counts)
        if not file.is_file():
            coverage.append({"version": version, "rows_month_6": 0, "rows_month_7": 0, "status": "missing_handoff"})
            continue
        frame = pd.read_csv(file)
        if (
            list(frame.columns) != BI_COLUMNS or frame.empty or frame.duplicated(BI_KEYS).any()
            or set(frame.version) != {version} or set(frame["mode"]) != {"full"}
            or set(frame.base_sha256) != {BASE_SHA256} or not frame.ap.between(0, 1).all()
            or not frame.month.eq(frame.split.map({"validation": 6, "test": 7})).all()
        ):
            raise ValueError(f"Invalid full handoff: {file}")
        keys = set(zip(frame.suite, frame.method))
        if (
            frame.groupby(["month", "suite", "method"]).seed.agg(set).map(lambda seeds: seeds != {42, 317, 2026}).any()
            or len(keys) != 22 or "ldam" in set(frame.method) or "ldam_drw" not in set(frame.method)
            or (expected is not None and keys != expected)
            or frame.groupby("month").size().to_dict() != {6: 66, 7: 66}
        ):
            raise ValueError(f"Incomplete or unexpected methods or seeds: {file}")
        candidate = ["suite", "method", "seed", "candidate"]
        if set(frame.loc[frame.month.eq(6), candidate].itertuples(index=False, name=None)) != set(
            frame.loc[frame.month.eq(7), candidate].itertuples(index=False, name=None)
        ):
            raise ValueError(f"Month 7 candidate differs from month 6: {file}")
        expected = keys
        frames.append(frame)
        sources.append(file)
        coverage.append({"version": version, "rows_month_6": 66, "rows_month_7": 66, "status": "verified"})
    if not frames:
        raise ValueError("No complete, verified handoff CSVs found")
    combined = pd.concat(frames, ignore_index=True)
    if combined.protocol_sha256.nunique(dropna=False) != 1 or not combined.groupby("split").partition_sha256.nunique(dropna=False).eq(1).all():
        raise ValueError("Handoffs disagree on protocol or holdout rows")
    metrics = ["ap", "roc_auc", "recall_frozen_threshold", "fpr_frozen_threshold", "fpr_gap_older_minus_younger"]
    group = combined.groupby(["version", "suite", "method", "month", "split"])
    summary = group[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary["n_seeds"] = group.seed.nunique()
    summary = summary.reset_index()
    reporting.write_csv(pd.DataFrame(coverage), output / "coverage.csv")
    reporting.write_csv(combined.sort_values(BI_KEYS), output / "bi_metrics.csv")
    reporting.write_csv(summary.sort_values(["version", "month", "ap_mean"], ascending=[True, True, False]), output / "metrics_summary.csv")
    validation_leaders(summary, output)
    if splits:
        partitions = pd.concat(splits, ignore_index=True)
        reporting.write_csv(partitions, output / "partition_counts.csv")
        v1_train = partitions.loc[partitions.version.eq("V1") & partitions.partition.eq("train")]
        if len(v1_train) == 1:
            core = v1_train.iloc[0]
            train_counts = partitions.loc[partitions.partition.eq("train")].set_index("version")
            targets = []
            for version, plan in VERSIONS.items():
                target = int(core.positive) if plan.ratio is None else max(int(core.positive), ceil(core.negative * plan.ratio))
                measured = version in train_counts.index
                if measured and (train_counts.loc[version, "positive"] != target
                                 or train_counts.loc[version, "negative"] != core.negative):
                    raise ValueError(f"Measured counts miss sampling target: {version}")
                targets.append({
                    "version": version, "missing": plan.missing, "sampling": plan.sampling,
                    "legit": int(core.negative), "fraud_before": int(core.positive), "fraud_after": target,
                    "fraud_added": target - int(core.positive), "actual_target_ratio": target / core.negative,
                    "count_source": "measured" if measured else "derived_from_sampling_rule",
                })
            reporting.write_csv(pd.DataFrame(targets), output / "train_sampling_targets.csv")
    return sources


def error_analysis(frame, pilot, output):
    frozen = reporting.read_json(pilot / "FROZEN.json")
    run = pilot / "evaluation"
    evaluation = reporting.read_json(run / "EVALUATION.json")
    if (
        evaluation["data_sha256"] != BASE_SHA256 or evaluation["dataset"] != "BAF_Base"
        or evaluation["frozen_sha256"] != baf.sha256(pilot / "FROZEN.json")
        or frozen["validation_runs_sha256"] != baf.sha256(pilot / "validation_runs.csv")
        or any(baf.sha256(run / name) != digest for name, digest in evaluation["artifacts"].items())
    ):
        raise ValueError("Pilot or evaluation evidence changed")
    models = {(m["method"], m["seed"]): float(m["threshold"]) for m in frozen["models"]}
    records = pd.read_csv(run / "test_runs.csv")
    if records.duplicated(["method", "seed"]).any() or set(zip(records.method, records.seed)) != set(models):
        raise ValueError("Unexpected pilot score coverage")
    test = frame.loc[frame.month.eq(7)]
    y = test.fraud_bool.to_numpy() == 1
    older = test.customer_age.to_numpy() >= 50
    missing = baf.clean_features(test).isna().any(axis=1).to_numpy()
    digest = hashlib.sha256(test.index.to_numpy(dtype="<i8").tobytes())
    for name in ("fraud_bool", "month", "customer_age"):
        digest.update(test[name].to_numpy(dtype="<i8").tobytes())
    if digest.hexdigest() != evaluation["test_partition_sha256"]:
        raise ValueError("Raw test rows changed")
    groups = {
        "overall": np.ones(len(y), dtype=bool), "under_50": ~older, "50_or_older": older,
        "any_missing": missing, "no_missing": ~missing,
    }

    slices, paired = [], []
    with np.load(run / "test_scores.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["row_index"], test.index.to_numpy())
        np.testing.assert_array_equal(saved["y"], y)
        for row in records.itertuples():
            key = (row.method, row.seed)
            scores = saved[f"{row.method}_s{row.seed}"]
            if not np.isclose(average_precision_score(y, scores), row.ap, rtol=1e-12):
                raise ValueError(f"AP disagrees with saved predictions: {key}")
            alarm = scores >= models[key]
            for name, mask in groups.items():
                positive, negative = y & mask, ~y & mask
                tp, fp, fn, tn = [(a & b).sum() for a, b in (
                    (positive, alarm), (negative, alarm), (positive, ~alarm), (negative, ~alarm),
                )]
                slices.append({
                    "method": row.method, "seed": row.seed, "group": name, "rows": mask.sum(),
                    "positive": positive.sum(), "negative": negative.sum(),
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "recall": tp / (tp + fn), "fpr": fp / (fp + tn),
                    "precision": tp / (tp + fp) if tp + fp else np.nan,
                })
            if row.method == "ccrw_e":
                cw = saved[f"cw_s{row.seed}"] >= models[("cw", row.seed)]
                for name, mask in groups.items():
                    lost, gained = cw & ~alarm & mask, alarm & ~cw & mask
                    paired.append({
                        "seed": row.seed, "group": name, "cw_only_fraud": (lost & y).sum(),
                        "ccrw_e_only_fraud": (gained & y).sum(), "cw_only_legit": (lost & ~y).sum(),
                        "ccrw_e_only_legit": (gained & ~y).sum(),
                    })
    slice_table, pair_table = pd.DataFrame(slices), pd.DataFrame(paired)
    reporting.write_csv(slice_table, output / "error_slices_by_seed.csv")
    reporting.write_csv(pair_table, output / "alert_disagreements_by_seed.csv")
    return slice_table, pair_table


def ccrw_e_report(frame, pilot, rolling, output):
    slices, _ = error_analysis(frame, pilot, output)
    sources = {
        "pilot_month_6.csv": pilot / "validation_runs.csv",
        "pilot_month_7.csv": pilot / "evaluation/test_runs.csv",
        "rolling_validation.csv": rolling / "validation_ranking.csv",
        "rolling_next_month.csv": rolling / "next_month_summary.csv",
    }
    lock = reporting.read_json(rolling / "TUNING_LOCK.json")
    if lock["dataset"] != "BAF_Base" or lock["validation_sha256"] != baf.sha256(rolling / "validation_runs.csv"):
        raise ValueError("Rolling validation inputs changed")
    for name, source in sources.items():
        (output / name).write_bytes(source.read_bytes())

    focus = slices.loc[slices.method.isin(["cw", "ccrw_e"])]
    order = ["overall", "under_50", "50_or_older", "any_missing", "no_missing"]
    labels = ["Tất cả", "<50 tuổi", "≥50 tuổi", "Có ô thiếu", "Không ô thiếu"]
    means = focus.groupby(["group", "method"])[["recall", "fpr"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, metric, title in zip(axes, ["recall", "fpr"], ["Tỷ lệ phát hiện gian lận", "Tỷ lệ cảnh báo sai"]):
        for offset, method, color in [(-0.18, "cw", "#197d78"), (0.18, "ccrw_e", "#bb7428")]:
            values = means.xs(method, level="method").reindex(order)[metric] * 100
            ax.bar(np.arange(len(order)) + offset, values, 0.36, label=method.upper().replace("_", "-"), color=color)
        ax.set(title=title, ylabel="Trung bình 3 seed (%)", xticks=range(len(order)), xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=20)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    save_plot(fig, output / "error_slices.png")
    return [*sources.values(), pilot / "FROZEN.json", pilot / "evaluation/EVALUATION.json",
            pilot / "evaluation/test_scores.npz", rolling / "TUNING_LOCK.json"]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True, help="CCRW-E V1 fit directory")
    parser.add_argument("--rolling", type=Path, required=True, help="D1–D3 tuning directory")
    parser.add_argument("--full", type=Path, default=ROOT / "results/data_versions_team/full")
    parser.add_argument("--output", type=Path, default=ROOT / "results/report")
    args = parser.parse_args()
    data = ROOT / "data/raw/Base.csv"
    if baf.sha256(data) != BASE_SHA256:
        raise ValueError("Expected audited BAF Base.csv")
    frame = baf.load_data(data)
    setup_output(args.output)
    eda(frame, args.output / "eda")
    sources = versions_report(args.full, args.output / "data_versions")
    sources += ccrw_e_report(frame, args.pilot, args.rolling, args.output / "ccrw_e")
    reporting.save_json(args.output / "SOURCE_MANIFEST.json", {
        "dataset": "BAF_Base", "base_sha256": BASE_SHA256,
        "sources": {
            path.resolve().relative_to(ROOT).as_posix(): baf.sha256(path) for path in sources
        },
    })
    print(f"Report artifacts: {args.output.resolve()}")


if __name__ == "__main__":
    main()
