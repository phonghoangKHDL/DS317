"""Train-only preprocessing and resampling for the BAF version experiment."""

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import shutil
import tempfile

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer, StandardScaler

import baf
import reporting


@dataclass(frozen=True)
class DataVersion:
    name: str
    missing: str
    sampling: str = "none"
    ratio: float | None = None


VERSIONS = {
    version.name: version
    for version in (
        DataVersion("V1", "raw"),
        DataVersion("V2", "median"),
        DataVersion("V3", "raw", "ros", 0.10),
        DataVersion("V4", "median", "ros", 0.10),
        DataVersion("V5", "median", "smotenc", 0.10),
        DataVersion("V6", "median", "smotenc", 0.05),
    )
}

BASE_SHA256 = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"


def partitions(path, config):
    frame = baf.load_data(path, expected_rows=None if config.mode == "synthetic" else 1_000_000)
    parts = baf.temporal_parts(frame)
    if config.mode == "pilot":
        from sklearn.model_selection import train_test_split

        for name, part in parts.items():
            limit = config.pilot_train if name == "train" else config.pilot_eval
            if len(part) > limit:
                ids, _ = train_test_split(
                    part.index,
                    train_size=limit,
                    random_state=42,
                    stratify=part["month"] * 2 + part["fraud_bool"],
                )
                parts[name] = part.loc[sorted(ids)].copy()
    train = parts["train"]
    rng = np.random.default_rng(317)
    meta_ids = []
    for label in (0, 1):
        ids = train.index[(train["month"] == 5) & (train["fraud_bool"] == label)]
        if len(ids) <= config.meta_per_class:
            raise ValueError(f"Too few month-5 rows for the reference set, class {label}")
        meta_ids.extend(rng.choice(ids, config.meta_per_class, replace=False))
    parts["meta"] = train.loc[sorted(meta_ids)].copy()
    parts["train"] = train.drop(index=meta_ids)
    return parts


def real_rows(part):
    return {
        "row_index": part.index.to_numpy(dtype=np.int64),
        "y": part["fraud_bool"].to_numpy(dtype=np.int64),
        "month": part["month"].to_numpy(dtype=np.int64),
        "customer_age": part["customer_age"].to_numpy(dtype=np.int64),
        "is_resampled": np.zeros(len(part), dtype=bool),
        "is_synthetic": np.zeros(len(part), dtype=bool),
    }


class Preprocessing:
    """Use the historical feature encodings with explicit missing-value adapters."""

    def __init__(self, frame, use_median, use_lsr):
        self.categorical = [name for name in baf.CATEGORICAL_COLUMNS if name in frame]
        self.numeric = [name for name in frame if name not in self.categorical]
        self.imputer = (
            SimpleImputer(strategy="median", keep_empty_features=True).fit(frame[self.numeric])
            if use_median else None
        )
        train_numeric = self.numeric_array(frame)
        self.scaler = StandardScaler().fit(train_numeric)
        self.quantile = None
        if use_lsr:
            self.quantile = QuantileTransformer(
                n_quantiles=min(1000, len(frame)),
                subsample=min(100_000, len(frame)),
                output_distribution="normal",
                random_state=42,
            ).fit(train_numeric)
        self.categories = {
            name: sorted(frame[name].fillna("__MISSING__").astype(str).unique())
            for name in self.categorical
        }
        self.maps = {
            name: {value: i + 1 for i, value in enumerate(values)}
            for name, values in self.categories.items()
        }
        self.cardinalities = [len(self.categories[name]) + 1 for name in self.categorical]

    def numeric_array(self, frame):
        values = frame[self.numeric]
        if self.imputer is not None:
            return self.imputer.transform(values).astype(np.float32, copy=False)
        return values.to_numpy(dtype=np.float32)

    def encode(self, frame):
        cat = np.column_stack([
            frame[name].fillna("__MISSING__").astype(str)
            .map(self.maps[name]).fillna(0).to_numpy(dtype=np.int64)
            for name in self.categorical
        ])
        return self.numeric_array(frame), cat

    def save_arrays(self, folder, numeric, cat, needs_tree, needs_dense):
        if needs_tree or needs_dense:
            scaled = self.scaler.transform(numeric).astype(np.float32, copy=False)
            n_num = scaled.shape[1]
            tree_matrix = np.column_stack([
                scaled,
                *[np.eye(size, dtype=np.float32)[cat[:, i]]
                  for i, size in enumerate(self.cardinalities)],
            ])
            if needs_tree and self.imputer is None:
                np.save(folder / "tree.npy", tree_matrix)
            if needs_dense or self.imputer is not None:
                if self.imputer is None:
                    # The finite placeholder is an input code for a missing cell.
                    np.nan_to_num(tree_matrix[:, :n_num], copy=False, nan=-8.0)
                np.save(folder / "dense.npy", tree_matrix)
        if self.quantile is not None:
            quantiles = self.quantile.transform(numeric).astype(np.float32, copy=False)
            # Normal quantiles of observed values have magnitude below 6.
            np.save(folder / "lsr_num.npy", np.nan_to_num(quantiles, copy=False, nan=-6.0))
            np.save(folder / "lsr_cat.npy", cat)


def resample(version, preprocessing, numeric, cat, rows, seed):
    if version.sampling == "none":
        return numeric, cat, rows
    labels = rows["y"]
    positives = np.flatnonzero(labels == 1)
    n_negative = int((labels == 0).sum())
    count = max(0, int(np.ceil(n_negative * version.ratio)) - len(positives))
    if count == 0:
        return numeric, cat, rows
    if version.sampling == "ros":
        rng = np.random.default_rng(seed)
        duplicate = rng.choice(positives, count, replace=True)
        index = np.r_[np.arange(len(labels)), duplicate]
        sampled = {key: values[index] for key, values in rows.items()}
        sampled["is_resampled"][len(labels):] = True
        return numeric[index], cat[index], sampled

    from imblearn.over_sampling import SMOTENC

    if len(positives) < 2:
        raise ValueError("SMOTENC requires at least two fraud rows in the core training set")
    if not np.isfinite(numeric).all():
        raise ValueError("SMOTENC requires the median-imputed data branch")
    width = numeric.shape[1]
    age_column = preprocessing.numeric.index("customer_age")
    integer_columns = np.equal(numeric, np.rint(numeric)).all(axis=0)
    binary_columns = np.flatnonzero(((numeric == 0) | (numeric == 1)).all(axis=0))
    categorical_columns = sorted({age_column, *binary_columns, *range(width, width + cat.shape[1])})
    scaled = preprocessing.scaler.transform(numeric).astype(np.float32)
    sampler = SMOTENC(
        categorical_features=categorical_columns,
        sampling_strategy={1: len(positives) + count},
        k_neighbors=min(5, len(positives) - 1),
        random_state=seed,
    )
    matrix = np.column_stack([scaled, cat.astype(np.float32)])
    augmented, augmented_labels = sampler.fit_resample(matrix, labels)
    if not np.array_equal(augmented_labels[:len(labels)], labels):
        raise ValueError("Unexpected SMOTENC row ordering")
    if len(augmented_labels) != len(labels) + count or not (augmented_labels[len(labels):] == 1).all():
        raise ValueError("Unexpected SMOTENC class counts")
    generated = augmented[len(labels):]
    generated_num = preprocessing.scaler.inverse_transform(generated[:, :width])
    generated_num[:, integer_columns] = np.rint(generated_num[:, integer_columns])
    generated_num[:, age_column] = np.rint(generated_num[:, age_column])
    generated_cat = np.rint(generated[:, width:]).astype(np.int64)
    if not ((generated_cat >= 1) & (generated_cat < preprocessing.cardinalities)).all():
        raise ValueError("SMOTENC produced an invalid category")
    generated_rows = {
        "row_index": -np.arange(1, count + 1, dtype=np.int64),
        "y": np.ones(count, dtype=np.int64),
        "month": np.full(count, -1, dtype=np.int64),
        "customer_age": generated_num[:, age_column].astype(np.int64),
        "is_resampled": np.ones(count, dtype=bool),
        "is_synthetic": np.ones(count, dtype=bool),
    }
    return (
        np.concatenate([numeric, generated_num]),
        np.concatenate([cat, generated_cat]),
        {key: np.concatenate([value, generated_rows[key]]) for key, value in rows.items()},
    )


def class_counts(rows):
    labels = rows["y"]
    negative, positive = np.bincount(labels, minlength=2)
    if not (negative and positive):
        raise ValueError("Each partition must contain both classes")
    return {
        "rows": len(labels),
        "positive": int(positive),
        "negative": int(negative),
        "minority_majority_ratio": float(positive / negative),
        "rows_added": int(rows["is_resampled"].sum()),
        "synthetic_rows": int(rows["is_synthetic"].sum()),
    }


def audit_partitions(cache, version, reference):
    """Check the actual cached rows against the shared, unaugmented time split."""
    metadata = reporting.read_json(cache / "metadata.json")
    checks = {}
    for partition, original in reference.items():
        with np.load(cache / partition / "rows.npz", allow_pickle=False) as archive:
            rows = {key: archive[key] for key in archive.files}
        counts = class_counts(rows)
        if counts != metadata["counts"][partition]:
            raise ValueError(f"{cache.name}/{partition}: saved counts do not match rows")
        size = len(original["y"])
        for key, values in original.items():
            actual = rows[key][:size] if partition == "train" else rows[key]
            if not np.array_equal(actual, values):
                raise ValueError(f"{cache.name}/{partition}: different original {key}")
        if partition == "train":
            actual = rows["y"][size:]
            original_counts = class_counts(original)
            negative = original_counts["negative"]
            positive = original_counts["positive"]
            target = positive if version.ratio is None else max(positive, int(np.ceil(negative * version.ratio)))
            if len(actual) != target - positive or not np.all(actual == 1) or not rows["is_resampled"][size:].all():
                raise ValueError(f"{cache.name}: train augmentation missed target d")
            added_ids = rows["row_index"][size:]
            if version.sampling == "smotenc":
                if (not rows["is_synthetic"][size:].all() or not np.all(added_ids < 0)
                        or not np.all(rows["month"][size:] == -1) or len(np.unique(added_ids)) != len(added_ids)):
                    raise ValueError(f"{cache.name}: invalid synthetic row identities")
            else:
                fraud = original["y"] == 1
                if rows["is_synthetic"].any() or not np.isin(added_ids, original["row_index"][fraud]).all():
                    raise ValueError(f"{cache.name}: ROS source outside real training fraud rows")
        digest = hashlib.sha256()
        for key in ("row_index", "y", "month", "customer_age"):
            digest.update(rows[key].astype("<i8", copy=False).tobytes())
        checks[partition] = {**counts, "row_identity_sha256": digest.hexdigest()}
    return checks


def prepare_cache(root, version, parts, config, identity, suites):
    cache = root / "data" / version.name
    if (cache / "COMPLETE.json").is_file():
        metadata = reporting.read_json(cache / "metadata.json")
        if metadata["identity"] != identity:
            raise ValueError(f"Incompatible data cache: {cache}")
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=version.name + "-", dir=cache.parent))
    try:
        train = baf.clean_features(parts["train"])
        features = Preprocessing(train, version.missing == "median", "lsr" in suites)
        needs_tree = bool({"lightgbm", "xgboost", "lsr"} & set(suites))
        needs_dense = bool({"losses", "meta"} & set(suites))
        metadata = {
            "identity": identity,
            "version": asdict(version),
            "mode": config.mode,
            "dataset_label": "SYNTHETIC" if config.mode == "synthetic" else "BAF_Base",
            "numeric": features.numeric,
            "categorical": features.categorical,
            "cardinalities": features.cardinalities,
            "counts": {},
        }
        for name, part in parts.items():
            folder = temp / name
            folder.mkdir()
            rows = real_rows(part)
            numeric, cat = features.encode(train if name == "train" else baf.clean_features(part))
            if name == "train":
                numeric, cat, rows = resample(version, features, numeric, cat, rows, seed=42)
            features.save_arrays(folder, numeric, cat, needs_tree, needs_dense)
            np.savez_compressed(folder / "rows.npz", **rows)
            metadata["counts"][name] = class_counts(rows)
        joblib.dump(vars(features), temp / "preprocessors.joblib", compress=3)
        reporting.save_json(temp / "metadata.json", metadata)
        reporting.save_json(temp / "COMPLETE.json", {
            file.relative_to(temp).as_posix(): baf.sha256(file)
            for file in temp.rglob("*") if file.is_file()
        })
        temp.rename(cache)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return cache
