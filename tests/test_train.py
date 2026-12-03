"""End-to-end check of train.py on a tiny synthetic dataset (no real data needed)."""
import json

import numpy as np
import pandas as pd
import yaml

from adhd_ml.train import main


def test_train_writes_all_result_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    n = 60
    y = np.tile([0, 1], n // 2)
    X = rng.uniform(-0.5, 0.5, (n, 15))
    X[:, 0] += 0.3 * y
    feats = tmp_path / "toy"
    np.savez(f"{feats}.npz", X=X, subject_ids=np.arange(n).astype(str))
    pd.DataFrame({"subject_id": np.arange(n), "site": np.repeat(["A", "B", "C"], 20), "adhd": y,
                  "age": rng.uniform(7, 21, n), "is_male": rng.integers(0, 2, n)}).to_csv(
        f"{feats}.pheno.csv", index=False)
    (tmp_path / "toy.json").write_text(json.dumps({"config": {"atlas": "toy", "kind": "correlation"}}))
    cfg = {"features": str(feats), "results_dir": "results", "tracking_uri": f"sqlite:///{tmp_path}/m.db",
           "experiment": "test", "run_name": "toy", "id_column": "subject_id", "label_column": "adhd",
           "site_column": "site", "min_cases": 5, "baselines": {"sex_only": ["is_male"]},
           "combined": {"conn_age_sex": ["age", "is_male"]},
           "model": {"C": [0.1, 1.0], "use_fisher_z": True}, "n_permutations": 5, "n_jobs": 1, "seed": 0}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))

    main(str(tmp_path / "cfg.yaml"))

    models = pd.read_csv(tmp_path / "results/models.csv")
    assert set(models["model"]) == {"connectivity", "chance", "sex_only", "conn_age_sex"}
    assert models.set_index("model").loc["chance", "mean_site_auc"] == 0.5
    metrics = json.loads((tmp_path / "results/metrics.json").read_text())
    assert {"site_decoding", "permutation", "chosen_C_per_test_site"} <= metrics.keys()
    assert len(pd.read_csv(tmp_path / "results/permutation_null.csv")) == 5
