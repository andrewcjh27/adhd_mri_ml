"""Build connectivity features.  Usage: python -m adhd_ml.build_features <config.yaml>"""
import sys

import pandas as pd
import yaml
from nilearn import datasets

from adhd_ml.athena import find_scan, load_motion, load_phenotypes, read_timeseries, run_name
from adhd_ml.connectivity import (align_phenotypes, check_alignment, compute_connectivity,
                                  extract_timeseries, save_features)

ATLASES = {"msdl": lambda data_dir: datasets.fetch_atlas_msdl(data_dir=data_dir).maps}


def build_nilearn_sample(config):
    """The original 40-subject Nilearn sample (4D scans -> time series -> connectivity)."""
    adhd = datasets.fetch_adhd(n_subjects=config["n_subjects"], data_dir=config["data_dir"])
    pheno = align_phenotypes(adhd.func, pd.DataFrame(adhd.phenotypic), config["id_column"])
    ids = pheno[config["id_column"]].astype(int).tolist()
    check_alignment(adhd.func, ids)
    maps = ATLASES[config["atlas"]](config["data_dir"])
    timeseries = [extract_timeseries(f, maps, c) for f, c in zip(adhd.func, adhd.confounds)]
    return compute_connectivity(timeseries, config["kind"]), pheno, ids, None


def build_athena(config):
    """Full ADHD-200 from Athena time courses (already extracted per region)."""
    pheno = load_phenotypes(config["phenotypes"])
    rows, series = [], []
    for r in pheno.itertuples(index=False):
        path = find_scan(config["root"], r.subject_id, config["atlas"], config.get("filtered", True))
        if path is None:
            continue
        ts = read_timeseries(path)
        if len(ts) < config.get("min_timepoints", 50):
            continue
        series.append(ts)
        rows.append({**r._asdict(), "run": run_name(path), "n_timepoints": len(ts), "file": str(path)})
    print(f"{len(rows)} of {len(pheno)} labeled, QC-passed subjects have a usable scan")

    # keep regions present, and not flat, in every subject
    regions = [c for c in series[0].columns if all(c in s.columns for s in series)]
    regions = [c for c in regions if all(s[c].std() > 0 for s in series)]
    print(f"{len(regions)} regions used")

    X = compute_connectivity([s[regions].to_numpy() for s in series], config["kind"])
    table = pd.DataFrame(rows).merge(load_motion(config["motion_dir"]), on=["subject_id", "run"], how="left")
    print(f"motion available for {table['max_motion_mm'].notna().sum()} subjects")
    return X, table, table["subject_id"].tolist(), regions


def main(config_path):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    builder = build_athena if config.get("source") == "athena" else build_nilearn_sample
    X, pheno, ids, regions = builder(config)

    path = save_features(X, ids, config, config["out_dir"])
    pheno.to_csv(path.with_suffix(".pheno.csv"), index=False)
    if regions is not None:
        path.with_suffix(".regions.txt").write_text("\n".join(regions))
    print(f"Saved {X.shape[0]} subjects x {X.shape[1]} features -> {path}")


if __name__ == "__main__":
    main(sys.argv[1])