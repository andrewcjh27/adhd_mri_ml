"""Classifier building blocks, leave-one-site-out evaluation, permutation test and site decoding."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Options that only newer scikit-learn versions accept (they silence deprecation warnings there).
_LRCV_PARAMS = inspect.signature(LogisticRegressionCV).parameters
_LRCV_EXTRA = {k: v for k, v in {"l1_ratios": (0,), "use_legacy_attributes": False}.items()
               if k in _LRCV_PARAMS}


def site_groups(sites):
    """Merge sub-sites such as Peking_1/2/3 into one site ('Peking')."""
    return pd.Series(sites).astype(str).str.replace(r"_\d+$", "", regex=True).to_numpy()


def fisher_z(X):
    """Turn correlations (-1..1) into z-values, which behave better in linear models."""
    return np.arctanh(np.clip(X, -0.999999, 0.999999))


def make_pipeline(C=1.0, use_fisher_z=True, class_weight="balanced", n_jobs=None):
    """Impute -> (Fisher z) -> standardize -> L2 logistic regression.
    If C is a list, the best C is chosen by 5-fold CV (AUC) inside the training data only."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if use_fisher_z:
        steps.append(("fisher_z", FunctionTransformer(fisher_z)))
    if isinstance(C, (list, tuple)):
        clf = LogisticRegressionCV(Cs=list(C), cv=5, scoring="roc_auc", class_weight=class_weight,
                                   max_iter=5000, n_jobs=n_jobs, **_LRCV_EXTRA)
    else:
        clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=5000)
    steps += [("scale", StandardScaler()), ("clf", clf)]
    return Pipeline(steps)


def _chosen_C(fitted):
    """Regularization strength actually used by a fitted pipeline (NaN for non-logistic models)."""
    clf = fitted[-1] if isinstance(fitted, Pipeline) else fitted
    if hasattr(clf, "C_"):
        return float(np.ravel(clf.C_)[0])
    return float(getattr(clf, "C", np.nan))


def evaluate_loso(model, X, y, groups, min_cases=10):
    """Leave-one-site-out. Main metric: AUC within each test site, averaged over sites with
    at least `min_cases` ADHD and control subjects (pooled AUC is biased by site ADHD rates)."""
    oof = np.zeros(len(y))
    rows = []
    for site in np.unique(groups):
        test = groups == site
        fitted = clone(model).fit(X[~test], y[~test])
        prob = fitted.predict_proba(X[test])[:, 1]
        oof[test] = prob
        n_adhd = int(y[test].sum())
        n_ctrl = int(test.sum()) - n_adhd
        both = n_adhd > 0 and n_ctrl > 0
        rows.append({"site": site, "n_test": int(test.sum()), "n_adhd": n_adhd,
                     "accuracy": accuracy_score(y[test], prob >= 0.5),
                     "balanced_accuracy": balanced_accuracy_score(y[test], prob >= 0.5) if both else np.nan,
                     "roc_auc": roc_auc_score(y[test], prob) if both else np.nan,
                     "used_in_mean": n_adhd >= min_cases and n_ctrl >= min_cases,
                     "chosen_C": _chosen_C(fitted)})
    per_site = pd.DataFrame(rows)
    used = per_site[per_site["used_in_mean"]]
    overall = {
        "mean_site_auc": float(used["roc_auc"].mean()),
        "mean_site_balanced_accuracy": float(used["balanced_accuracy"].mean()),
        "pooled_auc_biased": float(roc_auc_score(y, oof)),
    }
    return overall, per_site, oof


def _shuffle_within(y, groups, rng):
    """Shuffle labels inside each site, keeping every site's ADHD proportion."""
    y_perm = y.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        y_perm[idx] = rng.permutation(y[idx])
    return y_perm


def _mean_site_auc_loso(model, X, y, groups, min_cases):
    return evaluate_loso(model, X, y, groups, min_cases=min_cases)[0]["mean_site_auc"]


def permutation_test_loso(model, X, y, groups, n_permutations=100, seed=0, n_jobs=1, min_cases=10):
    """Mean within-site leave-one-site-out AUC vs. a null built from labels shuffled within each site."""
    observed = _mean_site_auc_loso(model, X, y, groups, min_cases)
    rng = np.random.default_rng(seed)
    shuffled = [_shuffle_within(y, groups, rng) for _ in range(n_permutations)]
    null = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_mean_site_auc_loso)(model, X, yp, groups, min_cases) for yp in shuffled))
    p = (np.sum(null >= observed) + 1) / (n_permutations + 1)
    return observed, null, p


def mean_site_auc(y, score, groups, min_cases=10):
    """Average AUC within sites having >= min_cases ADHD and >= min_cases controls.
    Returns (mean AUC, number of sites used)."""
    aucs = []
    for g in np.unique(groups):
        m = groups == g
        n_adhd = int(y[m].sum())
        n_ctrl = int(m.sum()) - n_adhd
        if n_adhd >= min_cases and n_ctrl >= min_cases:
            aucs.append(roc_auc_score(y[m], score[m]))
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def site_decoding(X, groups, C=1.0, n_splits=5, seed=0):
    """How well can the acquisition site be predicted from the features?
    Random stratified folds (sites seen in training), so a high score means a strong scanner fingerprint."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(make_pipeline(C=C), X, groups, cv=cv)
    labels, counts = np.unique(groups, return_counts=True)
    return {
        "site_accuracy": float(accuracy_score(groups, pred)),
        "site_balanced_accuracy": float(balanced_accuracy_score(groups, pred)),
        "n_sites": int(len(labels)),
        "chance_balanced_accuracy": float(1 / len(labels)),
        "majority_site_rate": float(counts.max() / counts.sum()),
    }
