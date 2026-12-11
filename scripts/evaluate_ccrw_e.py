"""Score BAF V1 month 7 using a frozen CCRW-E month-6 pilot."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "supplement")]

import baf
from ccrw_e import feature_matrix
from data_versions import BASE_SHA256, Preprocessing
import reporting


def verified(path, expected):
    if baf.sha256(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def evaluate(run):
    output = run / "evaluation"
    if output.exists():
        raise FileExistsError(f"Evaluation already exists: {output}")
    frozen_path = run / "FROZEN.json"
    frozen_hash = baf.sha256(frozen_path)
    frozen = reporting.read_json(frozen_path)
    if frozen["dataset"] != "BAF_Base":
        raise ValueError("Evaluate requires a frozen fit on BAF Base")
    for filename, key in {
        "FIT_PLAN.json": "fit_plan_sha256",
        "validation_candidates.csv": "validation_candidates_sha256",
        "validation_runs.csv": "validation_runs_sha256",
        "preprocessor.joblib": "preprocessor_sha256",
    }.items():
        verified(run / filename, frozen[key])
    plan = reporting.read_json(run / "FIT_PLAN.json")
    config = plan["config"]
    if (
        plan["dataset"] != frozen["dataset"]
        or plan["data_sha256"] != BASE_SHA256
        or config["version"] != "V1"
        or config["split"]["development_test_month"] != 7
    ):
        raise ValueError("Expected the V1 BAF Base protocol with development test month 7")
    for filename, expected in plan["source"].items():
        verified(ROOT / filename, expected)
    data_path = verified(ROOT / config["data_path"], plan["data_sha256"])

    selected = {entry["method"]: entry for entry in frozen["selected"]}
    expected_models = {
        (method, seed) for method in ("u", "cw", "ccrw_e") for seed in plan["effective_seeds"]
    }
    model_keys = {(entry["method"], entry["seed"]) for entry in frozen["models"]}
    if model_keys != expected_models or len(frozen["models"]) != len(expected_models):
        raise ValueError("Unexpected or duplicate frozen models")
    for entry in frozen["models"]:
        filename = f"{entry['method']}_s{entry['seed']}.txt"
        if entry["model"] != filename:
            raise ValueError(f"Unexpected frozen model filename: {entry['model']}")
        verified(run / filename, entry["model_sha256"])

    frame = baf.load_data(data_path)
    test = frame.loc[frame["month"] == 7]
    del frame
    row_ids = test.index.to_numpy(dtype="<i8")
    labels = test.fraud_bool.to_numpy(dtype="<i8")
    ages = test.customer_age.to_numpy(dtype="<i8")
    digest = hashlib.sha256(row_ids.tobytes())
    for values in (labels, test.month.to_numpy(dtype="<i8"), ages):
        digest.update(values.tobytes())
    preprocessor = Preprocessing.__new__(Preprocessing)
    vars(preprocessor).update(joblib.load(run / "preprocessor.joblib"))
    matrix = feature_matrix(preprocessor, baf.clean_features(test))

    predictions = {"row_index": row_ids, "y": labels, "customer_age": ages}
    records = []
    for entry in frozen["models"]:
        method, seed = entry["method"], entry["seed"]
        booster = lgb.Booster(model_file=str(run / entry["model"]))
        if booster.current_iteration() != entry["best_iteration"]:
            raise ValueError(f"Unexpected number of trees: {entry['model']}")
        scores = booster.predict(matrix, num_iteration=entry["best_iteration"], num_threads=plan["threads"])
        predictions[f"{method}_s{seed}"] = scores
        records.append({
            **selected[method], **entry, "selection_ap": selected[method]["ap"],
            "version": "V1", "month": 7, "split": "development_test",
            **reporting.metrics(labels, scores, ages, float(entry["threshold"]), config["selection"]["max_validation_fpr"]),
        })
    runs = pd.DataFrame(records)
    columns = ["ap", "recall_frozen_threshold", "fpr_frozen_threshold", "fpr_gap_older_minus_younger"]
    summary = runs.groupby("method")[columns].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    by_seed = runs.pivot(index="seed", columns="method", values=columns)
    deltas = by_seed.xs("ccrw_e", level="method", axis=1) - by_seed.xs("cw", level="method", axis=1)
    deltas = deltas.add_suffix("_ccrw_e_minus_cw").reset_index()

    # Publish all outputs together so a failed evaluation can be retried.
    with TemporaryDirectory(prefix=".evaluation-", dir=run) as temporary:
        staging = Path(temporary).resolve() / "evaluation"
        if not staging.is_relative_to(run) or output.resolve().parent != run:
            raise ValueError("Evaluation paths must stay inside the frozen run")
        staging.mkdir()
        reporting.write_csv(runs, staging / "test_runs.csv")
        reporting.write_csv(summary.reset_index(), staging / "test_summary.csv")
        reporting.write_csv(deltas, staging / "test_deltas_by_seed.csv")
        np.savez_compressed(staging / "test_scores.npz", **predictions)
        verified(frozen_path, frozen_hash)
        reporting.save_json(staging / "EVALUATION.json", {
            "dataset": "BAF_Base", "version": "V1", "month": 7, "split": "development_test",
            "data_sha256": plan["data_sha256"], "frozen_sha256": frozen_hash,
            "test_rows": len(test), "test_partition_sha256": digest.hexdigest(),
            "evaluator_sha256": baf.sha256(__file__), "environment": reporting.environment(),
            "artifacts": {path.name: baf.sha256(path) for path in sorted(staging.iterdir())},
        })
        staging.rename(output)
    print(summary.to_string())
    print(f"Evaluation: {output}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Pilot output directory containing FROZEN.json")
    args = parser.parse_args()
    evaluate(args.run.resolve())


if __name__ == "__main__":
    main()
