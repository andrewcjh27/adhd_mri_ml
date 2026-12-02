"""Classifier building blocks and leave-one-site-out evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from joblib import Parallel, delayed


def site_groups(sites):
    """Merge sub-sites such as Peking_1/2/3 into one site ('Peking')."""
    return pd.Series(sites).astype(str).str.replace(r"_\d+$", "", regex=True).to_numpy()


def fisher_z(X):
    """Turn correlations (-1..1) into z-values, which behave better in linear models."""
    return np.arctanh(np.clip(X, -0.999999, 0.999999))


def make_pipeline(C=1.0, use_fisher_z=True):
    """Impute -> (Fisher z) -> standardize -> logistic regression. Every step is fit on training data only."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if use_fisher_z:
        steps.append(("fisher_z", FunctionTransformer(fisher_z)))
    steps += [("scale", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=5000))]
    return Pipeline(steps)


def evaluate_loso(model, X, y, groups):
    """Leave-one-site-out: train on all sites but one, test on the held-out site, repeat for every site."""
    oof = np.zeros(len(y))
    rows = []
    for site in np.unique(groups):
        test = groups == site
        fitted = clone(model).fit(X[~test], y[~test])
        prob = fitted.predict_proba(X[test])[:, 1]
        oof[test] = prob
        both = len(np.unique(y[test])) == 2
        rows.append({"site": site, "n_test": int(test.sum()), "n_adhd": int(y[test].sum()),
                     "accuracy": accuracy_score(y[test], prob >= 0.5),
                     "roc_auc": roc_auc_score(y[test], prob) if both else np.nan})
    pred = (oof >= 0.5).astype(int)
    overall = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "roc_auc": roc_auc_score(y, oof),
    }
    return overall, pd.DataFrame(rows), oof

def _shuffle_within(y, groups, rng):
    """Shuffle labels inside each site, keeping every site's ADHD proportion."""
    y_perm = y.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        y_perm[idx] = rng.permutation(y[idx])
    return y_perm


def _pooled_auc(model, X, y, groups):
    return evaluate_loso(model, X, y, groups)[0]["roc_auc"]


def permutation_test_loso(model, X, y, groups, n_permutations=100, seed=0, n_jobs=1):
    """Pooled leave-one-site-out AUC vs. a null built from labels shuffled within each site."""
    observed = _pooled_auc(model, X, y, groups)
    rng = np.random.default_rng(seed)
    shuffled = [_shuffle_within(y, groups, rng) for _ in range(n_permutations)]
    null = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_pooled_auc)(model, X, yp, groups) for yp in shuffled))
    p = (np.sum(null >= observed) + 1) / (n_permutations + 1)
    return observed, null, p