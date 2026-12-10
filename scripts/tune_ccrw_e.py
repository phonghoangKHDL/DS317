"""Compare CCRW-E weighting choices on the D1–D3 development windows."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from baf_ccrw_e import ROOT, baf, ccrw_e, reporting, synthetic_data, train_model
from data_versions import BASE_SHA256, Preprocessing


WINDOWS = {"D1": 2, "D2": 3, "D3": 4}
# Each variant retains the same class mass. Cross the two changes to see
# whether their effects depend on one another.
CANDIDATES = {
    "cw": (None, (1.0, 1.0)),
    "k1_both": (1, (0.70, 0.85)),
    "k2_both": (2, (0.70, 0.85)),
    "k1_fraud_only": (1, (1.0, 0.85)),
    "k2_fraud_only": (2, (1.0, 0.85)),
}
Q = 0.10


def core_training(frame, last, count, seed):
    train = frame.loc[frame.month <= last]
    rng = np.random.default_rng(seed)
    reference = []
    for label in (0, 1):
        eligible = train.index[(train.month == last) & (train.fraud_bool == label)]
        reference.extend(rng.choice(eligible.to_numpy(), count, replace=False))
    return train.drop(index=reference)


def fit_window(frame, output, window, last, config, threads, smoke):
    folder = output / window
    folder.mkdir()
    split = config["split"]
    count = 4 if smoke else split["reference_per_class"]
    core = core_training(frame, last, count, split["reference_seed"])
    valid = frame.loc[frame.month == last + 1]
    labels, truth = core.fraud_bool.to_numpy(), valid.fraud_bool.to_numpy()
    clean = baf.clean_features(core)
    pre = Preprocessing(clean, use_median=False, use_lsr=False)
    train = ccrw_e.feature_matrix(pre, clean)
    validation = ccrw_e.feature_matrix(pre, baf.clean_features(valid))
    joblib.dump(vars(pre), folder / "preprocessor.joblib", compress=3)
    domain, ratios = {}, {None: np.ones(len(core))}
    for k in (1, 2):
        result = ccrw_e.relevance_ratios(
            clean, labels, core.month.to_numpy(), {**config["domain_classifier"], "k_recent": k}
        )
        ratios[k] = result[0]
        domain[k] = {"folds": result[-2], "classes": result[-1]}
    del clean
    reporting.save_json(folder / "domain_diagnostics.json", domain)
    print(f"{window}: OOF ready ({len(core):,} training rows)", flush=True)

    model_config = dict(config["lightgbm"])
    if smoke:
        model_config.update(n_estimators=30, early_stopping_rounds=5, min_child_samples=10)
    records = []
    val_scores = {"row_index": valid.index.to_numpy(), "y": truth}
    cap = config["selection"]["max_validation_fpr"]
    for name, (k, floors) in CANDIDATES.items():
        weights, details = ccrw_e.sample_weights(labels, ratios[k], Q, floors)
        for seed in config["selection"]["report_seeds"]:
            model, scores = train_model(train, labels, validation, truth, weights, seed, model_config, threads)
            cutoff = baf.select_threshold(truth, scores, cap)
            stem = f"{name}_s{seed}"
            model_file = folder / f"{stem}.txt"
            model.booster_.save_model(str(model_file), num_iteration=model.best_iteration_)
            val_scores[stem] = scores
            records.append({
                "window": window, "month": last + 1, "split": "validation", "candidate": name,
                "seed": seed, "q": Q, "k_recent": k, "rho_0": floors[0], "rho_1": floors[1],
                "ess_0": details[0]["ess_fraction"], "ess_1": details[1]["ess_fraction"],
                "gamma_0": details[0]["gamma"], "gamma_1": details[1]["gamma"],
                "model": model_file.name, "model_sha256": baf.sha256(model_file),
                "rounds": model.best_iteration_,
                "threshold": cutoff if np.isfinite(cutoff) else "inf",
                **reporting.metrics(truth, scores, valid.customer_age.to_numpy(), cutoff, cap),
            })
        print(f"{window}: {name} fit complete", flush=True)
    np.savez_compressed(folder / "validation_scores.npz", **val_scores)
    return records


def score_next_month(frame, output, validation, lock, cap, threads):
    records = []
    for window, last in WINDOWS.items():
        folder = output / window
        prepared = folder / "preprocessor.joblib"
        if baf.sha256(prepared) != lock["preprocessors"][window]:
            raise ValueError(f"{window}: preprocessor changed after selection")
        pre = Preprocessing.__new__(Preprocessing)
        vars(pre).update(joblib.load(prepared))
        test = frame.loc[frame.month == last + 2]
        matrix = ccrw_e.feature_matrix(pre, baf.clean_features(test))
        labels, ages = test.fraud_bool.to_numpy(), test.customer_age.to_numpy()
        next_scores = {"row_index": test.index.to_numpy(), "y": labels, "customer_age": ages}
        for row in validation:
            if row["window"] != window or row["candidate"] not in {"cw", lock["candidate"]}:
                continue
            model_file = folder / row["model"]
            if baf.sha256(model_file) != row["model_sha256"]:
                raise ValueError(f"Frozen model changed: {model_file}")
            model = lgb.Booster(model_file=str(model_file))
            scores = model.predict(matrix, num_iteration=row["rounds"], num_threads=threads)
            next_scores[model_file.stem] = scores
            records.append({
                "window": window, "month": last + 2, "split": "rolling_development",
                "candidate": row["candidate"], "seed": row["seed"], "threshold": row["threshold"],
                **reporting.metrics(labels, scores, ages, float(row["threshold"]), cap),
            })
        np.savez_compressed(folder / "next_month_scores.npz", **next_scores)
    return pd.DataFrame(records)


def tune(output, config_path, smoke, threads):
    config = reporting.read_json(config_path)
    data = ROOT / config["data_path"]
    if smoke:
        data = output / "synthetic_base.csv"
        synthetic_data(data)
    data_hash = baf.sha256(data)
    if not smoke and data_hash != BASE_SHA256:
        raise ValueError("Tuning requires the audited BAF Base.csv")
    frame = baf.load_data(data, expected_rows=None if smoke else 1_000_000)
    frame = frame.loc[frame.month <= 6].copy()
    plan = {
        "dataset": "SYNTHETIC" if smoke else "BAF_Base", "data_sha256": data_hash,
        "train_end_by_window": WINDOWS, "candidates": CANDIDATES, "q": Q,
        "config": config, "threads": threads,
        "effective_model_overrides": (
            {"n_estimators": 30, "early_stopping_rounds": 5, "min_child_samples": 10} if smoke else {}
        ),
        "effective_reference_per_class": 4 if smoke else config["split"]["reference_per_class"],
        "source": {path: baf.sha256(ROOT / path) for path in (
            "scripts/tune_ccrw_e.py", "scripts/baf_ccrw_e.py", "src/ccrw_e.py",
            "src/baf.py", "supplement/data_versions.py", "supplement/reporting.py",
        )},
        "environment": reporting.environment(),
    }
    reporting.save_json(output / "TUNING_PLAN.json", plan)
    validation = []
    for window, last in WINDOWS.items():
        rows = fit_window(frame, output, window, last, config, threads, smoke)
        validation.extend(rows)
        reporting.write_csv(pd.DataFrame(rows), output / window / "validation_runs.csv")
    table = pd.DataFrame(validation)
    reporting.write_csv(table, output / "validation_runs.csv")
    window_means = table.groupby(["candidate", "window"])["ap"].mean().unstack()
    window_means["mean_ap"] = window_means.mean(axis=1)
    window_means["delta_vs_cw"] = window_means["mean_ap"] - window_means.loc["cw", "mean_ap"]
    window_means = window_means.sort_values(["mean_ap", "candidate"], ascending=[False, True])
    reporting.write_csv(window_means.reset_index(), output / "validation_ranking.csv")
    winner = window_means.drop(index="cw").index[0]
    lock = {
        "dataset": plan["dataset"], "candidate": winner,
        "selected_by": "Highest mean validation AP across D1–D3 and 3 seeds among the four CCRW-E candidates",
        "plan_sha256": baf.sha256(output / "TUNING_PLAN.json"),
        "validation_sha256": baf.sha256(output / "validation_runs.csv"),
        "preprocessors": {window: baf.sha256(output / window / "preprocessor.joblib") for window in WINDOWS},
        "models": [r for r in validation if r["candidate"] in {"cw", winner}],
    }
    reporting.save_json(output / "TUNING_LOCK.json", lock)
    next_rows = score_next_month(
        frame, output, validation, lock, config["selection"]["max_validation_fpr"], threads,
    )
    reporting.write_csv(next_rows, output / "next_month_runs.csv")
    measures = ["ap", "recall_frozen_threshold", "fpr_frozen_threshold", "fpr_gap_older_minus_younger"]
    means = next_rows.groupby(["window", "candidate"])[measures].mean()
    reporting.write_csv(means.reset_index(), output / "next_month_summary.csv")
    print(window_means.to_string())
    print(means.to_string())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    config = ROOT / "notebooks/data_versions/ccrw_e_v1_config.json"
    output = baf.new_directory(ROOT / "results/ccrw_e/rolling", "smoke" if args.smoke else "tune")
    output.mkdir(parents=True)
    print(f"Output: {output}", flush=True)
    tune(output, config, args.smoke, args.threads)


if __name__ == "__main__":
    main()
