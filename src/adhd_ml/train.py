"""Train and evaluate the baseline.  Usage: python -m adhd_ml.train configs/model.yaml"""
import json
import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import LeaveOneGroupOut, permutation_test_score

from adhd_ml.model import evaluate_loso, make_pipeline, site_groups


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # ---- load features and labels, and confirm they line up ----
    data = np.load(cfg["features"] + ".npz")
    X = data["X"]
    pheno = pd.read_csv(cfg["features"] + ".pheno.csv")
    if not (pheno[cfg["id_column"]].astype(str).to_numpy() == data["subject_ids"]).all():
        raise ValueError("Feature rows and phenotype rows are not in the same order")
    y = pheno[cfg["label_column"]].astype(int).to_numpy()
    groups = site_groups(pheno[cfg["site_column"]])
    motion = pheno[[cfg["motion_column"]]].to_numpy()

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    with mlflow.start_run(run_name=cfg["run_name"]):
        meta = json.loads(Path(cfg["features"] + ".json").read_text())
        mlflow.log_params({
            "features": Path(cfg["features"]).name,
            "atlas": meta["config"]["atlas"],
            "kind": meta["config"]["kind"],
            "n_subjects": len(y),
            "n_features": X.shape[1],
            "n_sites": len(np.unique(groups)),
            **{f"model_{k}": v for k, v in cfg["model"].items()},
        })

        # ---- the three models ----
        model = make_pipeline(**cfg["model"])
        candidates = {
            "connectivity": (model, X),
            "motion_only": (make_pipeline(use_fisher_z=False), motion),
            "chance": (DummyClassifier(strategy="prior"), X),
        }
        for name, (m, features) in candidates.items():
            overall, per_site, _ = evaluate_loso(m, features, y, groups)
            mlflow.log_metrics({f"{name}_{k}": v for k, v in overall.items()})
            print(f"{name:13s} " + "  ".join(f"{k}={v:.3f}" for k, v in overall.items()))
            if name == "connectivity":
                per_site.to_csv("outputs/per_site.csv", index=False)
                mlflow.log_artifact("outputs/per_site.csv")
                print(per_site.to_string(index=False))

        # ---- is connectivity better than chance? shuffle labels and retest ----
        if cfg.get("n_permutations"):
            score, _, p = permutation_test_score(
                model, X, y, groups=groups, cv=LeaveOneGroupOut(),
                n_permutations=cfg["n_permutations"], scoring="accuracy",
                random_state=cfg["seed"])
            mlflow.log_metric("connectivity_permutation_p", p)
            print(f"permutation test: accuracy={score:.3f}, p={p:.3f}")

        # ---- save a final model trained on all subjects ----
        final = model.fit(X, y)
        joblib.dump(final, "outputs/model.joblib")
        mlflow.log_artifact("outputs/model.joblib")
        mlflow.log_artifact(cfg["features"] + ".json")


if __name__ == "__main__":
    main(sys.argv[1])