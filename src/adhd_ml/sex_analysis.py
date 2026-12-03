"""Sex analysis.  Usage: python -m adhd_ml.sex_analysis configs/model_cc200.yaml

(A) one model trained on everyone, evaluated separately in girls and boys
(B) separate models trained and tested within each sex (removes the sex confound)
"""
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier

from adhd_ml.model import evaluate_loso, fisher_z, make_pipeline, mean_site_auc, site_groups


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    data = np.load(cfg["features"] + ".npz")
    pheno = pd.read_csv(cfg["features"] + ".pheno.csv")
    if not (pheno[cfg["id_column"]].astype(str).to_numpy() == data["subject_ids"]).all():
        raise ValueError("Feature rows and phenotype rows are not in the same order")
    Xz = fisher_z(data["X"])
    y = pheno[cfg["label_column"]].astype(int).to_numpy()
    groups = site_groups(pheno[cfg["site_column"]])
    sex = pheno["sex"].to_numpy()
    min_cases = cfg.get("sex_min_cases", 5)
    conn_model = make_pipeline(C=cfg["model"]["C"], use_fisher_z=False)

    print(pd.crosstab([pheno["site"], pheno["sex"]], pheno["adhd"]))   # who is available per site
    rows = []

    # ---- (A) train on everyone, evaluate within each sex ----
    designs_a = {
        "connectivity": (conn_model, Xz),
        "age_sex": (make_pipeline(use_fisher_z=False), pheno[["age", "is_male"]].to_numpy(float)),
    }
    for name, (m, feats) in designs_a.items():
        _, _, oof = evaluate_loso(m, feats, y, groups)
        for s in ["F", "M"]:
            mask = sex == s
            auc, n_sites = mean_site_auc(y[mask], oof[mask], groups[mask], min_cases)
            rows.append({"design": "A_train_all", "sex": s, "model": name, "mean_site_auc": auc,
                         "n_sites": n_sites, "n": int(mask.sum()), "n_adhd": int(y[mask].sum())})

    # ---- (B) train and test within each sex ----
    for s in ["F", "M"]:
        mask = sex == s
        designs_b = {
            "connectivity": (conn_model, Xz[mask]),
            "age_only": (make_pipeline(use_fisher_z=False), pheno.loc[mask, ["age"]].to_numpy(float)),
            "chance": (DummyClassifier(strategy="prior"), Xz[mask]),
        }
        for name, (m, feats) in designs_b.items():
            overall, per_site, _ = evaluate_loso(m, feats, y[mask], groups[mask], min_cases=min_cases)
            n_sites = int(per_site["used_in_mean"].sum())
            rows.append({"design": "B_within_sex", "sex": s, "model": name,
                         "mean_site_auc": overall["mean_site_auc"], "n_sites": n_sites,
                         "n": int(mask.sum()), "n_adhd": int(y[mask].sum())})

    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))

    Path("outputs").mkdir(exist_ok=True)
    table.to_csv("outputs/sex_analysis.csv", index=False)
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    with mlflow.start_run(run_name="sex_analysis"):
        mlflow.log_params({"features": Path(cfg["features"]).name, "model_C": str(cfg["model"]["C"]),
                           "sex_min_cases": min_cases})
        for r in rows:
            mlflow.log_metric(f"{r['design']}_{r['sex']}_{r['model']}_auc", r["mean_site_auc"])
        mlflow.log_artifact("outputs/sex_analysis.csv")


if __name__ == "__main__":
    main(sys.argv[1])