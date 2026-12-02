"""Build connectivity features.  Usage: python -m adhd_ml.build_features configs/features.yaml"""
import sys

import pandas as pd
import yaml
from nilearn import datasets

from adhd_ml.connectivity import (align_phenotypes, check_alignment, compute_connectivity,
                                  extract_timeseries, save_features)

ATLASES = {"msdl": lambda data_dir: datasets.fetch_atlas_msdl(data_dir=data_dir).maps}


def main(config_path):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    adhd = datasets.fetch_adhd(n_subjects=config["n_subjects"], data_dir=config["data_dir"])
    pheno = align_phenotypes(adhd.func, pd.DataFrame(adhd.phenotypic), config["id_column"])
    ids = pheno[config["id_column"]].astype(int).tolist()
    check_alignment(adhd.func, ids)

    maps = ATLASES[config["atlas"]](config["data_dir"])
    timeseries = [extract_timeseries(f, maps, c) for f, c in zip(adhd.func, adhd.confounds)]
    X = compute_connectivity(timeseries, config["kind"])

    path = save_features(X, ids, config, config["out_dir"])
    pheno.to_csv(path.with_suffix(".pheno.csv"), index=False)
    print(f"Saved {X.shape[0]} subjects x {X.shape[1]} features -> {path}")


if __name__ == "__main__":
    main(sys.argv[1])