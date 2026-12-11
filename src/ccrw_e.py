"""Class-conditional relevance ratios and ESS-constrained training weights."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from data_versions import Preprocessing


def feature_matrix(preprocessor, frame):
    numeric, categories = preprocessor.encode(frame)
    columns = [preprocessor.scaler.transform(numeric).astype(np.float32, copy=False)]
    for index, size in enumerate(preprocessor.cardinalities):
        columns.append(np.eye(size, dtype=np.float32)[categories[:, index]])
    return np.column_stack(columns)


def relevance_ratios(features, labels, months, config):
    """Fit preprocessing and the domain model inside each class-specific fold."""
    recent = (months > months.max() - config["k_recent"]).astype(int)
    probabilities = np.full(len(labels), np.nan)
    priors = np.full(len(labels), np.nan)
    fold_ids = np.full(len(labels), -1, dtype=int)
    diagnostics = []
    splitter = StratifiedKFold(
        n_splits=config["folds"], shuffle=True, random_state=config["fold_seed"]
    )
    for label in (0, 1):
        ids = np.flatnonzero(labels == label)
        domain = recent[ids]
        if np.bincount(domain, minlength=2).min() < config["folds"]:
            raise ValueError(f"Too few rows per domain for OOF in class {label}")
        for fold, (fit, holdout) in enumerate(splitter.split(ids, domain)):
            train = features.iloc[ids[fit]]
            preprocessor = Preprocessing(train, use_median=True, use_lsr=False)
            # lbfgs with the default L2 regularization works across the repo's sklearn range.
            model = LogisticRegression(
                C=config["C"], class_weight=config["class_weight"], max_iter=config["max_iter"]
            )
            train_domain = domain[fit]
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                try:
                    model.fit(feature_matrix(preprocessor, train), train_domain)
                except ConvergenceWarning as error:
                    raise ValueError(f"Domain logistic did not converge in class {label}, fold {fold}") from error
            held_rows = ids[holdout]
            probabilities[held_rows] = model.predict_proba(
                feature_matrix(preprocessor, features.iloc[held_rows])
            )[:, 1]
            priors[held_rows] = train_domain.mean()
            fold_ids[held_rows] = fold
            diagnostics.append({
                "class": label, "fold": fold,
                "fit_old": len(fit) - train_domain.sum(), "fit_recent": train_domain.sum(),
                "holdout_old": len(holdout) - domain[holdout].sum(),
                "holdout_recent": domain[holdout].sum(), "fit_prior": train_domain.mean(),
            })
    if not np.isfinite(probabilities).all() or not ((priors > 0) & (priors < 1)).all():
        raise ValueError("Incomplete or invalid OOF domain predictions")

    raw = probabilities / priors
    ceiling = np.minimum(config["ratio_cap"], 1 / priors)
    ratios = np.clip(raw, config["ratio_floor"], ceiling)
    class_diagnostics = []
    for label in (0, 1):
        rows = labels == label
        class_diagnostics.append({
            "class": label,
            "auc_oof": roc_auc_score(recent[rows], probabilities[rows]),
            "brier_oof": brier_score_loss(recent[rows], probabilities[rows]),
            "brier_fold_prior": brier_score_loss(recent[rows], priors[rows]),
            "clipped_low_fraction": (raw[rows] < config["ratio_floor"]).mean(),
            "clipped_high_fraction": (raw[rows] > ceiling[rows]).mean(),
            "ratio_quantiles": np.quantile(ratios[rows], [0, 0.01, 0.5, 0.99, 1]),
        })
    return ratios, probabilities, priors, fold_ids, diagnostics, class_diagnostics


def ess_fraction(weights):
    if np.all(weights == weights[0]):
        return 1.0
    return float(weights.mean() ** 2 / np.square(weights).mean())


def temper(ratios, floor):
    if not 0 < floor <= 1:
        raise ValueError("ESS floor must lie in (0, 1]")
    if np.all(ratios == ratios[0]):
        return 1.0, np.ones_like(ratios)
    if floor == 1:
        return 0.0, np.ones_like(ratios)
    if ess_fraction(ratios) >= floor:
        return 1.0, ratios
    log_ratios = np.log(ratios)
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        if ess_fraction(np.exp(middle * log_ratios)) >= floor:
            low = middle
        else:
            high = middle
    return low, np.exp(low * log_ratios)


def sample_weights(labels, ratios, q, floors):
    """Allocate class mass, then distribute it within each class under the ESS floor."""
    if (
        not 0 < q < 1
        or ratios.shape != labels.shape
        or not np.isfinite(ratios).all()
        or not (ratios > 0).all()
        or not ((labels == 0) | (labels == 1)).all()
        or not (0 < labels.sum() < len(labels))
    ):
        raise ValueError("Invalid labels, ratios, or class mass")
    weights = np.empty(len(labels), dtype=float)
    details = []
    for label, mass in enumerate((1 - q, q)):
        rows = labels == label
        gamma, tempered = temper(ratios[rows], floors[label])
        target = len(labels) * mass
        weights[rows] = (target / rows.sum()) * (tempered / tempered.mean())
        actual = ess_fraction(weights[rows])
        if actual + 1e-12 < floors[label] or not np.isclose(weights[rows].sum(), target, rtol=1e-12):
            raise ValueError(f"Class {label} weight mass or ESS floor failed")
        details.append({"class": label, "gamma": gamma, "ess_fraction": actual})
    if not (np.isfinite(weights) & (weights > 0)).all() or not np.isclose(weights.mean(), 1, rtol=1e-12):
        raise ValueError("Invalid normalized weights")
    return weights, details
