"""Turn resting-state fMRI scans into functional connectivity features."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import nilearn
import numpy as np
from nilearn.connectome import ConnectivityMeasure
from nilearn.maskers import NiftiMapsMasker


def extract_timeseries(func_img, maps_img, confounds=None):
    """Average signal in each atlas region at every time point -> (time, regions)."""
    masker = NiftiMapsMasker(maps_img=maps_img, standardize="zscore_sample")
    return masker.fit_transform(func_img, confounds=confounds)


def compute_connectivity(timeseries_list, kind="correlation"):
    """One feature vector per subject: each region pair's connectivity, no duplicates or diagonal."""
    measure = ConnectivityMeasure(kind=kind, vectorize=True, discard_diagonal=True)
    return measure.fit_transform(timeseries_list)


def n_features(n_regions):
    """Number of unique region pairs, e.g. 39 regions -> 741."""
    return n_regions * (n_regions - 1) // 2


def check_alignment(func_paths, subject_ids):
    """Fail loudly if the i-th scan does not belong to the i-th subject."""
    for path, sid in zip(func_paths, subject_ids, strict=True):
        if str(sid).lstrip("0") not in str(path):
            raise ValueError(f"Scan {path} does not match subject {sid}")


def config_hash(config):
    """Short fingerprint of the settings, so different runs never overwrite each other."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]


def save_features(X, subject_ids, config, out_dir="outputs/features"):
    """Save features plus a metadata file recording exactly how they were made."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{config['atlas']}_{config['kind']}_{config_hash(config)}"
    np.savez_compressed(out / f"{tag}.npz", X=X, subject_ids=np.asarray(subject_ids, dtype=str))
    meta = {
        "config": config,
        "n_subjects": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "nilearn_version": nilearn.__version__,
        "created": datetime.now(timezone.utc).isoformat(),
    }
    (out / f"{tag}.json").write_text(json.dumps(meta, indent=2))
    return out / f"{tag}.npz"

def align_phenotypes(func_paths, pheno, id_column):
    """Reorder the phenotype table so row i describes scan i (IDs read from each scan's folder name)."""
    scan_ids = [int(Path(p).parent.name) for p in func_paths]
    table = pheno.copy()
    table["_id"] = table[id_column].astype(int)
    if table["_id"].duplicated().any():
        raise ValueError("Phenotype table has duplicate subject IDs")
    missing = set(scan_ids) - set(table["_id"])
    if missing:
        raise ValueError(f"No phenotype row for scans: {sorted(missing)}")
    return table.set_index("_id").loc[scan_ids].reset_index(drop=True)