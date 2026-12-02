"""Classifier building blocks and leave-one-site-out evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV



def site_groups(sites):
    """Merge sub-sites such as Peking_1/2/3 into one site ('Peking')."""
    return pd.Series(sites).astype(str).str.replace(r"_\d+$", "", regex=True).to_numpy()


def fisher_z(X):
    """Turn correlations (-1..1) into z-values, which behave better in linear models."""
    return np.arctanh(np.clip(X, -0.999999, 0.999999))

def make_pipeline(C=1.0, use_fisher_z=True, class_weight="balanced"):
    """Impute -> (Fisher z) -> standardize -> logistic regression.
    If C is a list, the best C is chosen by 5-fold CV inside the training data only."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if use_fisher_z:
        steps.append(("fisher_z", FunctionTransformer(fisher_z)))
    if isinstance(C, list):
        clf = LogisticRegressionCV(Cs=C, cv=5, scoring="roc_auc",
             class_weight=class_weight, max_iter=5000, l1_ratios=(0,), use_legacy_attributes=False)
    else:
        clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=5000)
    steps += [("scale", StandardScaler()), ("clf", clf)]
    return Pipeline(steps)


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
        rows.append({"site": site, "n_test": int(test.sum()), "n_adhd": n_adhd,
                     "accuracy": accuracy_score(y[test], prob >= 0.5),
                     "balanced_accuracy": balanced_accuracy_score(y[test], prob >= 0.5) if n_adhd and n_ctrl else np.nan,
                     "roc_auc": roc_auc_score(y[test], prob) if n_adhd and n_ctrl else np.nan,
                     "used_in_mean": n_adhd >= min_cases and n_ctrl >= min_cases})
    per_site = pd.DataFrame(rows)
    used = per_site[per_site["used_in_mean"]]
    overall = {
        "mean_site_auc": float(used["roc_auc"].mean()),
        "mean_site_balanced_accuracy": float(used["balanced_accuracy"].mean()),
        "pooled_auc_biased": roc_auc_score(y, oof),
    }
    return overall, per_site, oof

def _shuffle_within(y, groups, rng):
    """Shuffle labels inside each site, keeping every site's ADHD proportion."""
    y_perm = y.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        y_perm[idx] = rng.permutation(y[idx])
    return y_perm


def _pooled_auc(model, X, y, groups):
    return evaluate_loso(model, X, y, groups)[0]["mean_site_auc"]


def permutation_test_loso(model, X, y, groups, n_permutations=100, seed=0, n_jobs=1):
    """Pooled leave-one-site-out AUC vs. a null built from labels shuffled within each site."""
    observed = _pooled_auc(model, X, y, groups)
    rng = np.random.default_rng(seed)
    shuffled = [_shuffle_within(y, groups, rng) for _ in range(n_permutations)]
    null = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_pooled_auc)(model, X, yp, groups) for yp in shuffled))
    p = (np.sum(null >= observed) + 1) / (n_permutations + 1)
    return observed, null, p