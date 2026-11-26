"""Prepare, fit, and evaluate data variants using the existing BAF research trainers."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import importlib.metadata
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "supplement")]

from filelock import FileLock
import numpy as np
import pandas as pd

import baf
from data_versions import BASE_SHA256, VERSIONS, audit_partitions, partitions, prepare_cache, real_rows
import reporting

SUITES = ("lightgbm", "losses", "meta", "xgboost", "lsr")
ALIASES = {
    "lightgbm": {"lsr_lgbm_none": "lgbm_none", "lsr_lgbm_balanced": "lgbm_balanced"},
    "meta": {"ce": "ce_batch256"},
}


def options():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "evaluate"))
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/Base.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument("--suites", nargs="+", choices=(*SUITES, "all"), default=["lightgbm"])
    parser.add_argument("--mode", choices=("full", "pilot", "synthetic"), default="pilot")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--method", help="Run just one method in the selected suite.")
    parser.add_argument("--prepared", type=Path, help="Reuse a prepared single-version run directory.")
    args = parser.parse_args()
    if args.threads < 1 or len(set(args.versions)) != len(args.versions):
        parser.error("Use positive threads and unique version names.")
    if len(set(args.suites)) != len(args.suites) or ("all" in args.suites and len(args.suites) > 1):
        parser.error("Use unique suites or 'all' by itself.")
    args.suites = list(SUITES if args.suites == ["all"] else args.suites)
    args.data, args.output = args.data.resolve(), args.output.resolve()
    if args.method and (args.stage == "prepare" or len(args.suites) != 1 or len(args.versions) != 1):
        parser.error("--method requires fit/evaluate, one suite and one version.")
    if args.prepared:
        args.prepared = args.prepared.resolve()
        if args.stage == "prepare" or len(args.versions) != 1 or args.prepared == args.output:
            parser.error("--prepared requires fit/evaluate, one version and a separate output.")
    return args


def environment(names):
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def preparation(args):
    if not args.data.is_file():
        raise FileNotFoundError(f"Missing {args.data}. Place BAF Base.csv at data/raw/Base.csv or pass --data.")
    digest = baf.sha256(args.data)
    if args.mode != "synthetic" and digest != BASE_SHA256:
        raise ValueError("Expected the audited BAF Base.csv; use synthetic mode only for smoke tests.")
    if args.mode == "synthetic" and digest == BASE_SHA256:
        raise ValueError("Use pilot or full for BAF Base.csv.")
    split = {"mode": args.mode, "meta_per_class": 128, "pilot_train": 30_000, "pilot_eval": 12_000}
    if args.mode != "full":
        split["meta_per_class"] = 4 if args.mode == "synthetic" else 8
    identity = {
        "base_sha256": digest,
        "split": split,
        "suites": args.suites,
        "versions": [asdict(VERSIONS[name]) for name in args.versions],
        "source": {
            name: baf.sha256(ROOT / name)
            for name in ("src/baf.py", "supplement/data_versions.py")
        },
        "packages": environment(("numpy", "pandas", "scikit-learn", "imbalanced-learn", "joblib")),
    }
    if any(VERSIONS[name].sampling == "smotenc" for name in args.versions):
        if identity["packages"]["imbalanced-learn"] is None:
            raise RuntimeError("Install requirements.txt to prepare V5 or V6.")
    config = SimpleNamespace(**split)
    immutable_json(args.output / "DATA_PLAN.json", identity)
    parts = partitions(args.data, config)
    reference = {name: real_rows(frame) for name, frame in parts.items()}
    summary = []
    caches = {}
    audit = {}
    for variant in identity["versions"]:
        name = variant["name"]
        caches[name] = prepare_cache(args.output, VERSIONS[name], parts, config, identity, args.suites)
        audit[name] = audit_partitions(caches[name], VERSIONS[name], reference)
        for partition, counts in audit[name].items():
            summary.append({"version": name, "partition": partition, **counts})
        print(f"DATA_READY {name} {audit[name]['train']}", flush=True)
    reporting.write_csv(pd.DataFrame(summary), args.output / "data_summary.csv")
    reporting.save_json(args.output / "partition_audit.json", {
        "mode": args.mode,
        "dataset_label": "SYNTHETIC" if args.mode == "synthetic" else "BAF_Base",
        "versions": audit,
    })
    return config, caches


def immutable_json(path, value):
    if path.exists():
        if reporting.read_json(path) != value:
            raise ValueError(f"Plan changed. Use a new output directory: {path.parent}")
        return
    reporting.save_json(path, value)


def reuse_prepared(args):
    """Validate and reuse feature arrays, with no access to the raw CSV."""
    version = args.versions[0]
    source = args.prepared
    cache = source / "data" / version
    if not (cache / "COMPLETE.json").is_file():
        raise FileNotFoundError(f"Chạy {version}/01_prepare_data.ipynb trước: {cache}")
    plan = reporting.read_json(source / "DATA_PLAN.json")
    if (
        plan["split"]["mode"] != args.mode
        or plan["versions"] != [asdict(VERSIONS[version])]
        or not set(args.suites) <= set(plan["suites"])
        or (plan["base_sha256"] == BASE_SHA256) != (args.mode != "synthetic")
    ):
        raise ValueError(f"Prepared data does not match the requested version, mode or suites: {source}")
    if any(baf.sha256(ROOT / name) != digest for name, digest in plan["source"].items()):
        raise ValueError(f"Prepared data source changed. Prepare again in a new run directory: {source}")
    if reporting.read_json(cache / "metadata.json")["identity"] != plan:
        raise ValueError(f"Prepared cache identity changed: {cache}")
    immutable_json(args.output / "DATA_PLAN.json", plan)
    return SimpleNamespace(**plan["split"]), {version: cache}


def research_config(gru, args, split):
    config = gru.ResearchConfig(
        **vars(split),
        threads=args.threads,
        device=args.device,
    )
    if args.mode == "full":
        return config.validate()
    # Short budgets check the workflow before committing full compute.
    budget = {
        "epochs": 5, "tree_rounds": 80, "vae_epochs": 3, "diffusion_epochs": 3,
        "score_noise_repeats": 2, "score_steps": 3, "diffusion_width": 64,
    }
    if args.mode == "synthetic":
        budget.update(seeds=(42,), epochs=1, tree_rounds=5, vae_epochs=1, diffusion_epochs=1)
    return replace(config, **budget).validate()


def study_for(gru, cache, suite, config, output, device):
    study = SimpleNamespace(
        project=ROOT, cache=cache, output=output, config=config, suite=suite, device=device,
        data=reporting.read_json(cache / "metadata.json"),
        train_rows=gru.research_rows(cache, "train"),
        validation_rows=gru.research_rows(cache, "validation"),
        meta_rows=gru.research_rows(cache, "meta"),
    )
    study.counts = np.bincount(study.train_rows["y"], minlength=2)

    def feature(partition, name="dense"):
        if name == "latent":
            return np.load(output / "auxiliary" / f"{partition}_latent.npy", mmap_mode="r")
        if name == "dense" and suite in ("lightgbm", "xgboost", "lsr") and (cache / partition / "tree.npy").is_file():
            name = "tree"
        return gru.research_array(cache, partition, name)

    study.feature = feature
    return study


def recipes_for(gru, study):
    suite = study.suite
    config = study.config
    if suite == "lightgbm":
        leaves = [15] if config.mode == "synthetic" else [15, 31, 63]
        recipes = [
            {"method": f"lsr_lgbm_{method}", "family": "lsr_lgbm", "feature": "dense",
             "candidate": i, "leaves": value}
            for method in ("none", "balanced") for i, value in enumerate(leaves)
        ]
    else:
        recipes = gru.research_recipes(suite, config, study.counts)
    if suite == "losses":
        recipes = [recipe for recipe in recipes if recipe["method"] != "ldam"]
    if suite == "meta":
        rates = config.learning_rates[:1] if config.mode == "synthetic" else config.learning_rates
        recipes.extend({
            "method": "ce", "family": "nn", "feature": "dense", "normed": False,
            "candidate": i, "lr": float(rate),
        } for i, rate in enumerate(rates))
    selected = getattr(study, "method", None)
    if selected:
        aliases = ALIASES.get(suite, {})
        recipes = [r for r in recipes if aliases.get(r["method"], r["method"]) == selected]
        if not recipes:
            raise ValueError(f"Unknown method {selected!r} in {suite!r}")
    return recipes


def record_path(study, row):
    return study.output / "fits" / row["name"] / "COMPLETE.json"


def fit(gru, jobs, config, output):
    validation = []
    frozen = []
    for version, suite, study in jobs:
        if suite == "lsr":
            study.output.mkdir(parents=True, exist_ok=True)
            gru.research_fit_lsr_auxiliary(study)
        candidates = {}
        for recipe in recipes_for(gru, study):
            record = gru.ResearchStudy.fit(study, recipe, config.seeds[0])
            candidates.setdefault(recipe["method"], []).append(record)
        for method, records in candidates.items():
            best = max(records, key=lambda row: (row["metrics"]["ap"], -row["recipe"]["candidate"]))
            method_label = ALIASES.get(suite, {}).get(method, method)
            for seed in config.seeds:
                record = best if seed == config.seeds[0] else gru.ResearchStudy.fit(study, best["recipe"], seed)
                path = record_path(study, record)
                frozen.append({
                    "version": version, "suite": suite, "method": method_label,
                    "record": path.relative_to(output).as_posix(), "sha256": baf.sha256(path),
                })
                validation.append({
                    "version": version, "suite": suite, "method": method_label, "seed": seed,
                    "candidate": best["recipe"]["candidate"], **record["metrics"], **record["fairness"],
                    "seconds": record["fit_seconds"],
                })
    table = pd.DataFrame(validation)
    reporting.write_csv(table, output / "validation_runs.csv")
    summary = summarize(table, ["ap"]).sort_values(
        ["ap_mean", "version", "suite", "method"], ascending=[False, True, True, True]
    )
    reporting.write_csv(summary, output / "validation_ranking.csv")
    reporting.save_json(output / "FROZEN.json", {
        "selected_by": "Unweighted month-6 AP, candidate selected at first seed; final ranking averages seeds.",
        "run_plan_sha256": baf.sha256(output / "FIT_PLAN.json"),
        "validation_runs_sha256": baf.sha256(output / "validation_runs.csv"),
        "validation_ranking_sha256": baf.sha256(output / "validation_ranking.csv"),
        "best": summary.iloc[0][["version", "suite", "method"]].to_dict(),
        "runs": frozen,
    })
    print(summary.head(10).to_string(index=False))


def summarize(table, fields):
    grouped = table.groupby(["version", "suite", "method"], sort=True)[fields].agg(["mean", "std"])
    grouped.columns = ["_".join(column) for column in grouped.columns]
    return grouped.reset_index()


def evaluate(gru, jobs, output):
    plan = reporting.read_json(output / "FROZEN.json")
    for name, field in [
        ("FIT_PLAN.json", "run_plan_sha256"),
        ("validation_runs.csv", "validation_runs_sha256"),
        ("validation_ranking.csv", "validation_ranking_sha256"),
    ]:
        if baf.sha256(output / name) != plan[field]:
            raise ValueError(f"Frozen artifact changed: {name}")
    studies = {(version, suite): study for version, suite, study in jobs}
    expected = {
        (version, suite, ALIASES.get(suite, {}).get(recipe["method"], recipe["method"]), int(seed))
        for version, suite, study in jobs
        for recipe in recipes_for(gru, study)
        for seed in study.config.seeds
    }
    selected_records = {}
    for selection in plan["runs"]:
        version, suite = selection["version"], selection["suite"]
        study = studies[(version, suite)]
        path = (output / selection["record"]).resolve()
        if path.name != "COMPLETE.json" or path.parent.parent != study.output / "fits":
            raise ValueError(f"Frozen fit outside its suite: {path}")
        if baf.sha256(path) != selection["sha256"]:
            raise ValueError(f"Frozen model record changed: {path}")
        row = reporting.read_json(path)
        method = ALIASES.get(suite, {}).get(row["recipe"]["method"], row["recipe"]["method"])
        key = (version, suite, method, row["seed"])
        if key in selected_records or key not in expected or method != selection["method"] or record_path(study, row) != path:
            raise ValueError(f"Unexpected frozen model: {path}")
        for name, digest in row["hashes"].items():
            if baf.sha256(path.parent / name) != digest:
                raise ValueError(f"Frozen fit changed: {path.parent / name}")
        selected_records[key] = row
    if set(selected_records) != expected:
        raise ValueError("FROZEN.json does not cover all requested method/seed combinations")

    evaluation = output / "evaluation"
    scores_dir = evaluation / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    table = []
    for (version, suite, method, seed), row in selected_records.items():
        study = studies[(version, suite)]
        test = gru.research_rows(study.cache, "test")
        score = gru.research_predict_record(study, row, "test")
        filename = f"{version}_{suite}_{method}_s{seed}.npz"
        np.savez_compressed(scores_dir / filename, row_index=test["row_index"], y=test["y"], score=score)
        threshold = gru.research_threshold(row)
        metrics = reporting.metrics(test["y"], score, test["customer_age"], threshold, study.config.max_fpr)
        table.append({
            "version": version, "suite": suite, "method": method, "seed": seed,
            "candidate": row["recipe"]["candidate"], "threshold": threshold, **metrics,
        })
    runs = pd.DataFrame(table)
    reporting.write_csv(runs, evaluation / "test_runs.csv")
    summary = summarize(runs, [
        "ap", "roc_auc", "recall_at_fpr5_curve", "recall_frozen_threshold",
        "fpr_frozen_threshold", "older_fpr", "younger_fpr", "alert_rate_frozen_threshold",
    ])
    order = pd.read_csv(output / "validation_ranking.csv")[["version", "suite", "method"]]
    summary = order.merge(summary, on=list(order.columns), validate="one_to_one")
    reporting.write_csv(summary, evaluation / "test_summary.csv")
    print(summary.head(10).to_string(index=False))


def entry(args):
    if args.stage == "evaluate" and not (args.output / "FROZEN.json").is_file():
        raise FileNotFoundError("Finish the fit stage in this output directory before evaluating.")
    split, caches = reuse_prepared(args) if args.prepared else preparation(args)
    if args.stage == "prepare":
        return

    import torch
    import gru

    config = research_config(gru, args, split)
    device = gru.research_device(config)
    torch.set_num_threads(config.threads)
    tags = {"xgboost": "imxgb", "lsr": "lsr"}
    source_lock = reporting.read_json(ROOT / "docs/research_sources.json")
    author_hashes = {}
    if args.stage == "fit" and any(suite in tags for suite in args.suites):
        gru.research_sources(ROOT)
    for suite in args.suites:
        tag = tags.get(suite)
        if tag is None:
            continue
        for name, digest in source_lock[tag]["files"].items():
            path = ROOT / "external/research_sources" / tag / name
            if not path.exists() or baf.sha256(path) != digest:
                raise ValueError(f"Missing or changed pinned code: {path}. Restore the source used for fit.")
        author_hashes[tag] = source_lock[tag]["commit"]
    for cache in caches.values():
        gru.research_verify_cache(cache)
    run_plan = {
        "data_plan_sha256": baf.sha256(args.output / "DATA_PLAN.json"),
        "caches": {name: baf.sha256(cache / "COMPLETE.json") for name, cache in caches.items()},
        "source": {"runner": baf.sha256(__file__), "gru": baf.sha256(ROOT / "src/gru.py"),
                   "reporting": baf.sha256(ROOT / "supplement/reporting.py")},
        "author_commits": author_hashes,
        "author_lock_sha256": baf.sha256(ROOT / "docs/research_sources.json"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "environment": gru.research_versions(),
        "config": asdict(config),
    }
    if args.method:
        run_plan["method"] = args.method
    # Convert tuples the same way as the JSON writer before identity comparisons.
    immutable_json(args.output / "FIT_PLAN.json", json.loads(json.dumps(run_plan)))
    jobs = [
        (name, suite, study_for(
            gru, cache, suite, replace(config, batch_size=config.meta_batch_size) if suite == "meta" else config,
            args.output / "models" / name / suite, device,
        ))
        for name, cache in caches.items() for suite in args.suites
    ]
    for _, _, study in jobs:
        study.method = args.method
        recipes_for(gru, study)
    if args.stage == "fit":
        fit(gru, jobs, config, args.output)
    else:
        evaluate(gru, jobs, args.output)


if __name__ == "__main__":
    arguments = options()
    arguments.output.mkdir(parents=True, exist_ok=True)
    with FileLock(arguments.output / ".lock", timeout=0):
        entry(arguments)
