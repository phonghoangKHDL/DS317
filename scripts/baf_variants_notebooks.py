"""Shared notebook entry points for the six BAF data versions."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import baf_variants as runner
import pandas as pd
from filelock import FileLock


BI_FIELDS = [
    "ap", "roc_auc", "recall_at_fpr5_curve", "recall_frozen_threshold",
    "fpr_frozen_threshold", "precision_frozen_threshold", "alert_rate_frozen_threshold",
    "older_fpr", "younger_fpr", "older_tpr", "younger_tpr",
    "older_n", "younger_n", "fpr_gap_older_minus_younger", "fpr_ratio_min_max",
]
BI_KEYS = ["version", "suite", "method", "split", "seed"]
BI_COLUMNS = BI_KEYS + [
    "month", "candidate", "mode", "base_sha256", "partition_sha256", "protocol_sha256",
    *BI_FIELDS,
]


def experiment(root):
    """Load the common settings, optionally from a separate test config."""
    root = Path(root).resolve()
    config_path = os.environ.get("BAF_DATA_VERSIONS_CONFIG")
    path = Path(config_path) if config_path else root / "notebooks/data_versions/config.json"
    if not path.is_absolute():
        path = root / path
    return Experiment(root, runner.reporting.read_json(path))


class Experiment:
    def __init__(self, root, config):
        self.root = root
        self.data = (root / config["base_csv"]).resolve()
        self.mode = config["mode"]
        self.suites = list(runner.SUITES) if config["suites"] == ["all"] else config["suites"]
        self.device = config["device"]
        self.threads = config["threads"]
        if self.mode not in ("full", "pilot", "synthetic"):
            raise ValueError(f"Chế độ không hợp lệ trong config.json: {self.mode}")
        if not self.suites or len(set(self.suites)) != len(self.suites) or not set(self.suites) <= set(runner.SUITES):
            raise ValueError("suites phải chứa các nhóm hợp lệ hoặc chỉ có 'all'.")
        self.output = (root / config["output_root"] / self.mode).resolve()

    def run_dir(self, version):
        if version not in runner.VERSIONS:
            raise ValueError(f"Phiên bản không hợp lệ: {version}")
        return self.output / version

    def _run(self, stage, version, *, output=None, suites=None, extra=()):
        output = output if output is not None else self.run_dir(version)
        command = [
            sys.executable, "-B", "-u", str(self.root / "scripts/baf_variants.py"), stage,
            "--data", str(self.data), "--mode", self.mode, "--versions", version,
            "--suites", *(suites or self.suites), "--device", self.device, "--threads", str(self.threads),
            "--output", str(output), *extra,
        ]
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        with subprocess.Popen(
            command, cwd=self.root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        ) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            finally:
                if process.poll() is None:
                    process.terminate()

    def prepared_dir(self, version):
        return self.run_dir(version) / "prepared"

    def prepare_input(self, version):
        """V1 inspects the source file. Other versions build a reusable cache."""
        if version == "V1":
            if not self.data.is_file():
                raise FileNotFoundError(f"Đặt Base.csv theo config.json: {self.data}")
            if (runner.baf.sha256(self.data) == runner.BASE_SHA256) != (self.mode != "synthetic"):
                raise ValueError("Base.csv không khớp chế độ hoặc SHA-256 của BAF.")
            frame = runner.baf.load_data(self.data, expected_rows=None if self.mode == "synthetic" else 1_000_000)
            return self.data, pd.DataFrame.from_dict({
                name: {"hồ sơ": len(part), "hợp lệ": int((part.fraud_bool == 0).sum()),
                       "gian lận": int((part.fraud_bool == 1).sum()), "tháng": tuple(part.month.unique())}
                for name, part in runner.baf.temporal_parts(frame).items()
            }, orient="index")
        prepared = self.prepared_dir(version)
        self._run("prepare", version, output=prepared)
        return prepared / "data" / version, self._input_stats(prepared)

    def _input_stats(self, output):
        stats = pd.read_csv(output / "data_summary.csv").set_index("partition")
        return pd.DataFrame({
            "legit_before": stats["negative"],
            "fraud_before": stats["positive"] - stats["rows_added"],
            "legit_after": stats["negative"],
            "fraud_after": stats["positive"],
            "fraud_added": stats["rows_added"],
            "fraud_to_legit_after": stats["minority_majority_ratio"],
        })

    def method_dir(self, version, method):
        if not method.isidentifier():
            raise ValueError(f"Mã phương pháp không hợp lệ: {method}")
        return self.run_dir(version) / "methods" / method

    def run_method(self, stage, version, suite, method):
        if suite not in self.suites:
            print(f"Bỏ qua {method}. Nhóm {suite} chưa bật trong config.json.")
            return None
        prepared = self.prepared_dir(version)
        marker = prepared / "data" / version / "COMPLETE.json"
        if stage == "fit" and version == "V1" and not marker.is_file():
            self._run("prepare", version, output=prepared)
        if not marker.is_file():
            notebook = self.root / "notebooks" / "data_versions" / version / "01_prepare_data.ipynb"
            raise FileNotFoundError(f"Chạy {notebook} trước.")
        output = self.method_dir(version, method)
        method_args = () if (suite, method) == ("lsr", "lsr") else ("--method", method)
        self._run(stage, version, output=output, suites=[suite],
                  extra=("--prepared", str(prepared), *method_args))
        with FileLock(output / ".lock", timeout=0):
            self._export_method(version, method, include_test=stage == "evaluate")
            filename = "validation_ranking.csv" if stage == "fit" else "evaluation/test_summary.csv"
            return pd.read_csv(output / filename)

    def _export_method(self, version, method, *, include_test):
        output = self.method_dir(version, method)
        frozen = runner.reporting.read_json(output / "FROZEN.json")
        if runner.baf.sha256(output / "validation_runs.csv") != frozen["validation_runs_sha256"]:
            raise ValueError(f"{version}/{method}: bảng tháng 6 đã thay đổi.")
        data = runner.reporting.read_json(output / "DATA_PLAN.json")
        fit = runner.reporting.read_json(output / "FIT_PLAN.json")
        # Hardware and thread count are recorded per run. The BI table groups
        # the same experimental protocol across different team computers.
        protocol = {
            "source": fit["source"],
            "author_lock_sha256": fit["author_lock_sha256"],
            "config": {key: value for key, value in fit["config"].items() if key not in {"device", "threads"}},
            "data_source": data["source"],
            "suites": data["suites"],
        }
        protocol_sha = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        audit_file = self.prepared_dir(version) / "partition_audit.json"
        audit = runner.reporting.read_json(audit_file)["versions"][version]
        frames = []
        for split, month, path in [
            ("validation", 6, output / "validation_runs.csv"),
            ("test", 7, output / "evaluation/test_runs.csv"),
        ]:
            if split == "test" and not include_test:
                continue
            frame = pd.read_csv(path).assign(
                split=split, month=month, mode=self.mode, base_sha256=data["base_sha256"],
                partition_sha256=audit[split]["row_identity_sha256"], protocol_sha256=protocol_sha,
            )
            frames.append(frame.reindex(columns=BI_COLUMNS))
        for label, rows in pd.concat(frames, ignore_index=True).groupby("method"):
            destination = output / f"{version}_{label}.csv"
            # A repeat of Run All retains an earlier, explicitly evaluated export.
            if not include_test and destination.exists():
                previous = pd.read_csv(destination)
                rows = pd.concat([rows, previous[previous["split"] == "test"]], ignore_index=True)
            runner.reporting.write_csv(rows, destination)
            print("BI export", destination)

    def collect_bi(self):
        """Combine local and teammate CSVs without importing models or row data."""
        paths = sorted(
            path
            for version in runner.VERSIONS
            for path in self.run_dir(version).glob(f"methods/*/{version}_*.csv")
        )
        paths += [
            path for version in runner.VERSIONS
            if (path := self.run_dir(version) / f"{version}_bi_metrics.csv").is_file()
        ]
        paths += sorted(
            path for path in (self.output / "bi_inbox").glob("*.csv")
            if path.name.split("_", 1)[0] in runner.VERSIONS
        )
        if not paths:
            raise FileNotFoundError(
                "Chạy các notebook 02–18 trong notebooks/reproduction/methods/ "
                f"hoặc đặt CSV bàn giao vào {self.output / 'bi_inbox'}."
            )
        frames = []
        for path in paths:
            frame = pd.read_csv(path)
            if list(frame.columns) != BI_COLUMNS or frame.empty:
                raise ValueError(f"CSV sai schema hoặc trống: {path}")
            if set(frame["mode"]) != {self.mode} or not set(frame["version"]) <= set(runner.VERSIONS):
                raise ValueError(f"CSV khác chế độ hoặc phiên bản: {path}")
            if not set(frame["suite"]) <= set(self.suites) or "ldam" in set(frame["method"]):
                raise ValueError(f"CSV ngoài phạm vi phương pháp hiện tại: {path}")
            if frame["month"].ne(frame["split"].map({"validation": 6, "test": 7})).any():
                raise ValueError(f"CSV có phân vùng không hợp lệ: {path}")
            if not frame["ap"].between(0, 1).all():
                raise ValueError(f"AP không hợp lệ: {path}")
            frames.append(frame)
        combined = pd.concat(frames, ignore_index=True).drop_duplicates()
        if combined.duplicated(BI_KEYS).any():
            raise ValueError("Có CSV chứa hai kết quả khác nhau cho cùng phiên bản, phương pháp, tập và seed.")
        if combined["base_sha256"].nunique(dropna=False) != 1:
            raise ValueError("Các CSV không dùng cùng dữ liệu nguồn.")
        if (combined.groupby("split")["partition_sha256"].nunique(dropna=False) != 1).any():
            raise ValueError("Các CSV không dùng cùng phân vùng xác thực hoặc đánh giá.")
        if combined["protocol_sha256"].nunique(dropna=False) != 1:
            raise ValueError("Các CSV không dùng cùng protocol huấn luyện.")
        validation = combined[combined["split"] == "validation"]
        tested = combined[combined["split"] == "test"]
        keys = ["version", "suite", "method", "seed", "candidate"]
        matched = tested.merge(validation[keys], how="left", on=keys, indicator=True)
        if not matched["_merge"].eq("both").all():
            raise ValueError("Có kết quả tháng 7 thiếu cấu hình khóa từ tháng 6.")
        ranking = validation.groupby(["version", "suite", "method"], as_index=False).agg(
            ap_mean=("ap", "mean"), ap_std=("ap", "std"), n_seeds=("seed", "nunique"),
        ).sort_values(["ap_mean", "version", "suite", "method"], ascending=[False, True, True, True])
        self.output.mkdir(parents=True, exist_ok=True)
        runner.reporting.write_csv(combined.sort_values(BI_KEYS), self.output / "bi_metrics.csv")
        runner.reporting.write_csv(ranking, self.output / "validation_ranking_all.csv")
        return ranking

    def prepare(self, version):
        """Legacy batch notebook entry point."""
        self._run("prepare", version)
        return self._input_stats(self.run_dir(version))

    def fit(self, version):
        output = self.run_dir(version)
        if not (output / "data" / version / "COMPLETE.json").is_file():
            raise FileNotFoundError(
                f"Chạy bước prepare của scripts/baf_variants.py cho {version} với --output \"{output}\" trước."
            )
        self._run("fit", version)
        ranking, _, _, _ = self._frozen_validation(version)
        return ranking

    def evaluate(self, version):
        self._run("evaluate", version)
        return pd.read_csv(self.run_dir(version) / "evaluation/test_summary.csv")

    def _frozen_validation(self, version):
        output = self.run_dir(version)
        if not (output / "FROZEN.json").is_file():
            notebook = self.root / "notebooks" / "data_versions" / "legacy_batch" / version / "02_run_sota.ipynb"
            raise FileNotFoundError(f"Thiếu FROZEN.json của lượt chạy batch {version}: {notebook}")
        with FileLock(output / ".lock", timeout=0):
            frozen = runner.reporting.read_json(output / "FROZEN.json")
            for name, field in (
                ("FIT_PLAN.json", "run_plan_sha256"),
                ("validation_ranking.csv", "validation_ranking_sha256"),
            ):
                if runner.baf.sha256(output / name) != frozen[field]:
                    raise ValueError(f"{version}: tệp đã khóa bị thay đổi: {name}")
            fit = runner.reporting.read_json(output / "FIT_PLAN.json")
            data_path = output / "DATA_PLAN.json"
            data = runner.reporting.read_json(data_path)
            if runner.baf.sha256(data_path) != fit["data_plan_sha256"]:
                raise ValueError(f"{version}: kế hoạch dữ liệu khác lúc fit.")
            ranking = pd.read_csv(output / "validation_ranking.csv")
            if (
                [item["name"] for item in data["versions"]] != [version]
                or data["split"]["mode"] != self.mode
                or data["suites"] != self.suites
                or fit["config"]["threads"] != self.threads
                or fit["config"]["device"] != self.device
                or set(ranking["version"]) != {version}
            ):
                raise ValueError(f"{version}: kết quả không khớp cấu hình chung.")
            audit = runner.reporting.read_json(output / "partition_audit.json")["versions"][version]
        return ranking, data, fit, audit

    def compare(self):
        rankings = []
        reference = None
        for version in runner.VERSIONS:
            ranking, data, fit, audit = self._frozen_validation(version)
            protocol = (
                {k: v for k, v in data.items() if k != "versions"},
                {k: v for k, v in fit.items() if k not in ("data_plan_sha256", "caches")},
                {part: audit[part] for part in ("validation", "test", "meta")},
                set(ranking[["suite", "method"]].itertuples(index=False, name=None)),
            )
            if reference is None:
                reference = protocol
            elif protocol != reference:
                raise ValueError(f"{version}: kết quả khác protocol, môi trường, phân vùng hoặc nhóm phương pháp.")
            rankings.append(ranking)
        combined = pd.concat(rankings, ignore_index=True).sort_values(
            ["ap_mean", "version", "suite", "method"], ascending=[False, True, True, True],
        )
        runner.reporting.write_csv(combined, self.output / "validation_ranking_all.csv")
        return combined
