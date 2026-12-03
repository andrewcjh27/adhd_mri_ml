"""Train and evaluate with leave-one-site-out CV.  Usage: python -m adhd_ml.train <config.yaml>

Every number reported in the README is written to `results_dir` (CSV/JSON) and logged to MLflow:
  models.csv            one row per model: mean within-site AUC / balanced accuracy, pooled AUC
  per_site.csv          per-site metrics for every model (same leave-one-site-out splits)
  permutation_null.csv  null distribution of the mean within-site AUC
  metrics.json          summary: cohort size, chosen C per fold, permutation test, site decoding, versions
"""
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import nilearn
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.dummy import DummyClassifier

from adhd_ml.model import (evaluate_loso, fisher_z, make_pipeline, permutation_test_loso,
                           site_decoding, site_groups)


def load_features(cfg):
    """Feature matrix + phenotype table, with a hard check that their rows line up."""
    data = np.load(cfg["features"] + ".npz")
    pheno = pd.read_csv(cfg["features"] + ".pheno.csv")
    if not (pheno[cfg["id_column"]].astype(str).to_numpy() == data["subject_ids"]).all():
        raise ValueError("Feature rows and phenotype rows are not in the same order")
    return data["X"], pheno


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=float))


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    X, pheno = load_features(cfg)
    y = pheno[cfg["label_column"]].astype(int).to_numpy()
    groups = site_groups(pheno[cfg["site_column"]])
    min_cases = cfg.get("min_cases", 10)
    n_jobs = cfg.get("n_jobs", 1)
    seed = cfg.get("seed", 0)
    out = Path(cfg.get("results_dir", "results"))
    out.mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    meta = json.loads(Path(cfg["features"] + ".json").read_text())

    metrics = {
        "features": Path(cfg["features"]).name,
        "atlas": meta["config"]["atlas"],
        "connectivity_kind": meta["config"]["kind"],
        "n_subjects": int(len(y)),
        "n_adhd": int(y.sum()),
        "n_controls": int(len(y) - y.sum()),
        "n_features": int(X.shape[1]),
        "n_sites": int(len(np.unique(groups))),
        "min_cases_per_class_for_site_mean": min_cases,
        "C_grid": cfg["model"]["C"],
    }

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    with mlflow.start_run(run_name=cfg["run_name"]):
        mlflow.log_params({k: v for k, v in metrics.items() if k != "C_grid"}
                          | {"C_grid": str(cfg["model"]["C"]), "seed": seed,
                             "n_permutations": cfg.get("n_permutations", 0)})

        # ---- every model is evaluated on the same leave-one-site-out splits ----
        model = make_pipeline(**cfg["model"], n_jobs=n_jobs)
        Xz = fisher_z(X)                       # stateless, so safe to apply before the folds
        candidates = {"connectivity": (model, X), "chance": (DummyClassifier(strategy="prior"), X)}
        for name, cols in cfg.get("baselines", {}).items():
            candidates[name] = (make_pipeline(use_fisher_z=False), pheno[cols].to_numpy(dtype=float))
        for name, cols in cfg.get("combined", {}).items():
            Xc = np.hstack([Xz, pheno[cols].to_numpy(dtype=float)])
            candidates[name] = (make_pipeline(C=cfg["model"]["C"], use_fisher_z=False, n_jobs=n_jobs), Xc)

        summary, per_site_all = [], []
        for name, (m, feats) in candidates.items():
            overall, per_site, _ = evaluate_loso(m, feats, y, groups, min_cases=min_cases)
            summary.append({"model": name, **overall, "n_features": int(feats.shape[1])})
            per_site_all.append(per_site.assign(model=name))
            mlflow.log_metrics({f"{name}_{k}": v for k, v in overall.items()})
            print(f"{name:14s} " + "  ".join(f"{k}={v:.3f}" for k, v in overall.items()), flush=True)
        models = pd.DataFrame(summary)
        per_site_all = pd.concat(per_site_all, ignore_index=True)
        models.to_csv(out / "models.csv", index=False)
        per_site_all.to_csv(out / "per_site.csv", index=False)

        conn = per_site_all[per_site_all["model"] == "connectivity"]
        metrics["sites_in_mean"] = conn.loc[conn["used_in_mean"], "site"].tolist()
        metrics["chosen_C_per_test_site"] = dict(zip(conn["site"], conn["chosen_C"]))
        metrics["models"] = models.set_index("model").drop(columns="n_features").to_dict(orient="index")
        _write_json(out / "metrics.json", metrics)

        # ---- how strongly is the scanner/site encoded in the connectivity features? ----
        site = site_decoding(X, groups, C=cfg.get("site_decoding_C", 1.0), seed=seed)
        metrics["site_decoding"] = site
        mlflow.log_metrics({f"site_decoding_{k}": v for k, v in site.items()})
        print(f"site decoding: accuracy={site['site_accuracy']:.3f}  "
              f"balanced={site['site_balanced_accuracy']:.3f}  "
              f"(chance balanced={site['chance_balanced_accuracy']:.3f}, "
              f"majority site={site['majority_site_rate']:.3f})", flush=True)
        _write_json(out / "metrics.json", metrics)

        # ---- within-site label permutation test for the connectivity model ----
        n_perm = cfg.get("n_permutations", 0)
        if n_perm:
            perm_C = cfg.get("permutation_C", "auto")
            if perm_C == "auto":    # the C chosen most often by the inner CV across the outer folds
                perm_C = float(Counter(conn["chosen_C"]).most_common(1)[0][0])
            perm_model = make_pipeline(C=perm_C, use_fisher_z=cfg["model"].get("use_fisher_z", True))
            observed, null, p = permutation_test_loso(perm_model, X, y, groups, n_permutations=n_perm,
                                                      seed=seed, n_jobs=n_jobs, min_cases=min_cases)
            pd.DataFrame({"null_mean_site_auc": null}).to_csv(out / "permutation_null.csv", index=False)
            metrics["permutation"] = {
                "n_permutations": n_perm,
                "labels_shuffled": "within each site",
                "C_fixed": perm_C,
                "observed_mean_site_auc": observed,
                "null_mean": float(null.mean()),
                "null_95th_percentile": float(np.percentile(null, 95)),
                "p_value": p,
            }
            mlflow.log_metrics({"permutation_p": p, "permutation_observed_auc": observed,
                                "permutation_null_mean": float(null.mean())})
            print(f"permutation test (C={perm_C}): AUC={observed:.3f}, "
                  f"null mean={null.mean():.3f}, p={p:.4f}", flush=True)

        metrics["environment"] = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                                  "numpy": np.__version__, "nilearn": nilearn.__version__}
        metrics["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _write_json(out / "metrics.json", metrics)

        final = model.fit(X, y)
        joblib.dump(final, "outputs/model.joblib")
        mlflow.log_artifacts(str(out), artifact_path="results")
        mlflow.log_artifact(cfg["features"] + ".json")


if __name__ == "__main__":
    main(sys.argv[1])
