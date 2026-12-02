"""Classifier building blocks and leave-one-site-out evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def site_groups(sites):
    """Merge sub-sites such as Peking_1/2/3 into one site ('Peking')."""
    return pd.Series(sites).astype(str).str.replace(r"_\d+$", "", regex=True).to_numpy()


def fisher_z(X):
    """Turn correlations (-1..1) into z-values, which behave better in linear models."""
    return np.arctanh(np.clip(X, -0.999999, 0.999999))


def make_pipeline(C=1.0, use_fisher_z=True):
    """Feature transforms + classifier. Fit as one unit, so scaling is learned from training data only."""
    steps = []
    if use_fisher_z:
        steps.append(("fisher_z", FunctionTransformer(fisher_z)))
    steps += [
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=5000)),
    ]
    return Pipeline(steps)


def evaluate_loso(model, X, y, groups):
    """Leave-one-site-out: train on all sites but one, test on the held-out site, repeat for every site."""
    oof = np.zeros(len(y))                       # out-of-fold predicted probability of ADHD
    rows = []
    for site in np.unique(groups):
        test = groups == site
        fitted = clone(model).fit(X[~test], y[~test])
        prob = fitted.predict_proba(X[test])[:, 1]
        oof[test] = prob
        rows.append({"site": site, "n_test": int(test.sum()),
                     "accuracy": accuracy_score(y[test], prob >= 0.5)})
    pred = (oof >= 0.5).astype(int)
    overall = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "roc_auc": roc_auc_score(y, oof),
    }
    return overall, pd.DataFrame(rows), oof