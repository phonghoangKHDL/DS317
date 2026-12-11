"""Fit and freeze the CCRW-E V1 pilot using only months 0–6."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "supplement")]

import baf
import ccrw_e
from data_versions import BASE_SHA256, Preprocessing, partitions
import reporting


def synthetic_data(path):
    rng = np.random.default_rng(317)
    n = 256 * 8
    month = np.repeat(np.arange(8), 256)
    label = np.tile(np.arange(256) % 8 == 0, 8).astype(int)
    table = {column: rng.normal(size=n) for column in sorted(baf.BASE_COLUMNS)}
    for column in baf.CATEGORICAL_COLUMNS:
        table[column] = rng.choice(["A", "B", "C"], n)
    table.update(
        month=month, fraud_bool=label, customer_age=rng.choice([30, 50, 70], n),
        income=rng.normal(size=n) + label + 2 * (month == 5) * (2 * label - 1),
    )
    table["prev_address_months_count"][::9] = -1
    pd.DataFrame(table).to_csv(path, index=False)


def train_model(train, labels, validation, truth, weights, seed, config, threads):
    params = dict(config)
    patience = params.pop("early_stopping_rounds")
    model = lgb.LGBMClassifier(
        **params, n_jobs=threads, random_state=seed, verbosity=-1,
        metric="None", deterministic=True, force_col_wise=True,
    )

    def metric(y, scores):
        return "unweighted_AP", average_precision_score(y, scores), True

    model.fit(
        train, labels, sample_weight=weights, eval_set=[(validation, truth)],
        eval_metric=metric,
        callbacks=[lgb.early_stopping(patience, first_metric_only=True, verbose=False)],
    )
    return model, model.booster_.predict(validation, num_threads=threads)


def select_candidate(candidates, tolerance):
    best_ap = max(candidate["ap"] for candidate in candidates)
    eligible = [candidate for candidate in candidates if best_ap - candidate["ap"] <= tolerance]
    return max(eligible, key=lambda candidate: (candidate["min_ess_fraction"], -candidate["candidate"]))


def fit(output, config, smoke, threads):
    split = config["split"]
    domain = config["domain_classifier"]
    selection = config["selection"]
    if (
        config["version"] != "V1"
        or split["train_months"] != list(range(6))
        or (split["validation_month"], split["development_test_month"], split["reference_seed"]) != (6, 7, 317)
        or (domain["type"], domain["penalty"], domain["class_weight"]) != ("logistic_regression", "l2", None)
        or not 0 < domain["k_recent"] < len(split["train_months"])
        or not 0 < domain["ratio_floor"] <= 1 <= domain["ratio_cap"]
        or (selection["metric"], selection["ess_tie_metric"]) != ("average_precision", "min_class_ess_fraction")
    ):
        raise ValueError("Unsupported pilot configuration")

    data = ROOT / config["data_path"]
    reference_count = split["reference_per_class"]
    model_config = dict(config["lightgbm"])
    seeds = selection["report_seeds"]
    selection_seed = selection["selection_seed"]
    if len(seeds) != len(set(seeds)) or selection_seed not in seeds:
        raise ValueError("Report seeds must be unique and include the selection seed")
    if smoke:
        data = output / "synthetic_base.csv"
        synthetic_data(data)
        reference_count = 4
        model_config.update(n_estimators=30, early_stopping_rounds=5, min_child_samples=10)

    data_hash = baf.sha256(data)
    if not smoke and data_hash != BASE_SHA256:
        raise ValueError("Fit requires the audited BAF Base.csv")
    plan = {
        "dataset": "SYNTHETIC" if smoke else "BAF_Base",
        "data_sha256": data_hash, "config": config,
        "effective_lightgbm": model_config, "effective_reference_per_class": reference_count,
        "effective_seeds": seeds, "threads": threads, "environment": reporting.environment(),
        "source": {
            path: baf.sha256(ROOT / path) for path in (
                "src/baf.py", "src/ccrw_e.py", "supplement/data_versions.py",
                "supplement/reporting.py", "scripts/baf_ccrw_e.py",
            )
        },
    }

    parts = partitions(data, SimpleNamespace(mode="synthetic" if smoke else "full", meta_per_class=reference_count))
    train_rows, validation_rows = parts["train"], parts["validation"]
    plan["partition_rows"] = {name: len(parts[name]) for name in ("train", "meta", "validation")}
    plan["partition_sha256"] = {}
    for name in plan["partition_rows"]:
        part = parts[name]
        digest = hashlib.sha256(part.index.to_numpy(dtype="<i8").tobytes())
        for column in ("fraud_bool", "month", "customer_age"):
            digest.update(part[column].to_numpy(dtype="<i8").tobytes())
        plan["partition_sha256"][name] = digest.hexdigest()
    del parts
    reporting.save_json(output / "FIT_PLAN.json", plan)
    labels = train_rows.fraud_bool.to_numpy()
    truth = validation_rows.fraud_bool.to_numpy()
    clean_train = baf.clean_features(train_rows)
    clean_val = baf.clean_features(validation_rows)
    ratios, probabilities, priors, folds, counts, diagnostics = ccrw_e.relevance_ratios(
        clean_train, labels, train_rows.month.to_numpy(), domain
    )
    np.savez_compressed(
        output / "domain_oof.npz", row_index=train_rows.index.to_numpy(), ratios=ratios,
        probability=probabilities, prior=priors, fold=folds,
    )
    reporting.save_json(output / "domain_diagnostics.json", {"folds": counts, "classes": diagnostics})
    preprocessor = Preprocessing(clean_train, use_median=False, use_lsr=False)
    train = ccrw_e.feature_matrix(preprocessor, clean_train)
    validation = ccrw_e.feature_matrix(preprocessor, clean_val)
    joblib.dump(vars(preprocessor), output / "preprocessor.joblib", compress=3)
    del clean_train, clean_val

    def run(weights, seed):
        return train_model(train, labels, validation, truth, weights, seed, model_config, threads)

    prevalence = float(labels.mean())
    ones = np.ones(len(labels))
    tolerance = selection["ap_tie_tolerance"]
    u_fit = run(ones, selection_seed)

    def result(method, index, q, floors, fitted, weights, details, reused=None):
        return {
            "method": method, "candidate": index, "q": q, "rho_0": floors[0], "rho_1": floors[1],
            "ap": average_precision_score(truth, fitted[1]),
            "min_ess_fraction": min(row["ess_fraction"] for row in details),
            "weights": weights, "weight_details": details, "fit": fitted, "reused": reused,
        }

    cw_candidates = []
    for index, value in enumerate(selection["cw_q"]):
        q = prevalence if value == "train_prevalence" else float(value)
        weights, details = ccrw_e.sample_weights(labels, ones, q, (1, 1))
        reuse = q == prevalence
        fitted = u_fit if reuse else run(weights, selection_seed)
        cw_candidates.append(result("cw", index, q, (1, 1), fitted, weights, details, "u" if reuse else None))
    cw = select_candidate(cw_candidates, tolerance)

    ccrw_candidates = []
    for index, floors in enumerate(selection["ccrw_e_ess_floors"]):
        weights, details = ccrw_e.sample_weights(labels, ratios, cw["q"], floors)
        reuse = all(floor == 1 for floor in floors)
        fitted = cw["fit"] if reuse else run(weights, selection_seed)
        ccrw_candidates.append(result("ccrw_e", index, cw["q"], floors, fitted, weights, details, "cw" if reuse else None))
    selected = select_candidate(ccrw_candidates, tolerance)
    u = result("u", 0, prevalence, (1, 1), u_fit, ones, [{"ess_fraction": 1}, {"ess_fraction": 1}])

    def metadata(candidate):
        return {key: value for key, value in candidate.items() if key not in {"fit", "weights", "weight_details"}}

    reporting.write_csv(pd.DataFrame([metadata(c) for c in [u, *cw_candidates, *ccrw_candidates]]), output / "validation_candidates.csv")
    if smoke:
        _, unweighted = run(None, selection_seed)
        np.testing.assert_array_equal(u_fit[1], unweighted)
        for candidate in cw_candidates + ccrw_candidates:
            if candidate["reused"] == "u":
                np.testing.assert_allclose(candidate["weights"], ones, rtol=0, atol=1e-14)
            if candidate["reused"] == "cw":
                np.testing.assert_array_equal(candidate["weights"], cw["weights"])
        reporting.save_json(output / "smoke_checks.json", {
            "dataset": "SYNTHETIC", "unit_weights_equal_unweighted_predictions": True,
            "weights_finite_positive_and_normalized": True, "class_mass_and_ess_floors": True,
        })

    # Keep diagnostics for all ESS candidates. The selected candidate can equal CW.
    ages = train_rows.customer_age.to_numpy()
    weight_report = []
    for candidate in [*cw_candidates, *ccrw_candidates]:
        for details in candidate["weight_details"]:
            group = labels == details["class"]
            class_weights = candidate["weights"][group]
            older = ages[group] >= 50
            weight_report.append({
                "method": candidate["method"], "candidate": candidate["candidate"], **details,
                "weight_sum": class_weights.sum(), "older_weight_share": class_weights[older].sum() / class_weights.sum(),
                "older_n": older.sum(), "class_n": group.sum(),
                **dict(zip(("weight_min", "weight_p01", "weight_median", "weight_p99", "weight_max"),
                           np.quantile(class_weights, [0, 0.01, 0.5, 0.99, 1]))),
            })
    reporting.write_csv(pd.DataFrame(weight_report), output / "weight_diagnostics.csv")

    cap = selection["max_validation_fpr"]
    validation_age = validation_rows.customer_age.to_numpy()
    records = []
    fitted_by_seed = {}
    for candidate in (u, cw, selected):
        for seed in seeds:
            if seed == selection_seed:
                fitted = candidate["fit"]
            elif candidate["reused"] is not None:
                fitted = fitted_by_seed[(candidate["reused"], seed)]
            else:
                fitted = run(candidate["weights"], seed)
            fitted_by_seed[(candidate["method"], seed)] = fitted
            model, scores = fitted
            threshold = baf.select_threshold(truth, scores, cap)
            metrics = reporting.metrics(truth, scores, validation_age, threshold, cap)
            name = f"{candidate['method']}_s{seed}"
            model_file = output / f"{name}.txt"
            model.booster_.save_model(str(model_file), num_iteration=model.best_iteration_)
            np.save(output / f"{name}_validation.npy", scores)
            records.append({
                **metadata(candidate), "selection_ap": candidate["ap"], "seed": seed,
                "split": "validation", "month": split["validation_month"],
                "model": model_file.name, "model_sha256": baf.sha256(model_file),
                "best_iteration": model.best_iteration_, "threshold": threshold if np.isfinite(threshold) else "inf",
                **metrics,
            })
    reporting.write_csv(pd.DataFrame(records), output / "validation_runs.csv")
    reporting.save_json(output / "FROZEN.json", {
        "dataset": plan["dataset"], "fit_plan_sha256": baf.sha256(output / "FIT_PLAN.json"),
        "validation_runs_sha256": baf.sha256(output / "validation_runs.csv"),
        "validation_candidates_sha256": baf.sha256(output / "validation_candidates.csv"),
        "preprocessor_sha256": baf.sha256(output / "preprocessor.joblib"),
        "selected": [metadata(c) for c in (u, cw, selected)],
        "models": [
            {key: row[key] for key in ("method", "seed", "model", "model_sha256", "best_iteration", "threshold")}
            for row in records
        ],
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "fit"))
    parser.add_argument("--config", type=Path, default=ROOT / "notebooks/data_versions/ccrw_e_v1_config.json")
    parser.add_argument("--output", type=Path, help="Parent directory for a new run")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    config = reporting.read_json(args.config)
    output = baf.new_directory(args.output or ROOT / config["output_dir"], args.stage)
    output.mkdir(parents=True)
    print(f"{args.stage.upper()} output: {output}", flush=True)
    fit(output, config, args.stage == "smoke", args.threads)
    print(f"FROZEN: {output / 'FROZEN.json'}", flush=True)


if __name__ == "__main__":
    main()
