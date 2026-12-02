"""Train and evaluate.  Usage: python -m adhd_ml.train <config.yaml>"""
import json
import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from adhd_ml.model import evaluate_loso, make_pipeline, permutation_test_loso, site_groups

from adhd_ml.model import evaluate_loso, make_pipeline, site_groups


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    data = np.load(cfg["features"] + ".npz")
    X = data["X"]
    pheno = pd.read_csv(cfg["features"] + ".pheno.csv")
    if not (pheno[cfg["id_column"]].astype(str).to_numpy() == data["subject_ids"]).all():
        raise ValueError("Feature rows and phenotype rows are not in the same order")
    y = pheno[cfg["label_column"]].astype(int).to_numpy()
    groups = site_groups(pheno[cfg["site_column"]])
    Path("outputs").mkdir(exist_ok=True)

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    with mlflow.start_run(run_name=cfg["run_name"]):
        meta = json.loads(Path(cfg["features"] + ".json").read_text())
        mlflow.log_params({
            "features": Path(cfg["features"]).name,
            "atlas": meta["config"]["atlas"],
            "kind": meta["config"]["kind"],
            "n_subjects": len(y),
            "n_adhd": int(y.sum()),
            "n_features": X.shape[1],
            "n_sites": len(np.unique(groups)),
            **{f"model_{k}": v for k, v in cfg["model"].items()},
        })

        model = make_pipeline(**cfg["model"])
        candidates = {"connectivity": (model, X), "chance": (DummyClassifier(strategy="prior"), X)}
        for name, cols in cfg.get("baselines", {}).items():
            candidates[name] = (make_pipeline(use_fisher_z=False), pheno[cols].to_numpy(dtype=float))

        for name, (m, features) in candidates.items():
            overall, per_site, _ = evaluate_loso(m, features, y, groups)
            mlflow.log_metrics({f"{name}_{k}": v for k, v in overall.items()})
            print(f"{name:14s} " + "  ".join(f"{k}={v:.3f}" for k, v in overall.items()))
            if name == "connectivity":
                per_site.to_csv("outputs/per_site.csv", index=False)
                mlflow.log_artifact("outputs/per_site.csv")
                print(per_site.round(3).to_string(index=False))

        if cfg.get("n_permutations"):
            observed, null, p = permutation_test_loso(
                model, X, y, groups, n_permutations=cfg["n_permutations"],
                seed=cfg["seed"], n_jobs=cfg.get("n_jobs", 1))
            mlflow.log_metrics({"connectivity_permutation_p": p,
                                "connectivity_null_auc_mean": float(null.mean())})
            np.save("outputs/null_auc.npy", null)
            mlflow.log_artifact("outputs/null_auc.npy")
            print(f"permutation test: AUC={observed:.3f}, null mean={null.mean():.3f}, p={p:.3f}")

        final = model.fit(X, y)
        joblib.dump(final, "outputs/model.joblib")
        mlflow.log_artifact("outputs/model.joblib")
        mlflow.log_artifact(cfg["features"] + ".json")


if __name__ == "__main__":
    main(sys.argv[1])