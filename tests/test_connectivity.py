import nibabel as nib
import numpy as np
import pytest
import pandas as pd

from adhd_ml.connectivity import (check_alignment, compute_connectivity, config_hash, align_phenotypes,
                                  extract_timeseries, n_features)

rng = np.random.default_rng(0)


def test_n_features():
    assert n_features(39) == 741


def test_connectivity_shape_and_range():
    ts = [rng.standard_normal((100, 5)) for _ in range(3)]
    X = compute_connectivity(ts)
    assert X.shape == (3, n_features(5))
    assert np.all(np.abs(X) <= 1)          # correlations must lie in [-1, 1]


def test_correlated_regions_score_high():
    base = rng.standard_normal(200)
    ts = np.column_stack([base, base + 0.1 * rng.standard_normal(200), rng.standard_normal(200)])
    X = compute_connectivity([ts])[0]       # pairs: (1,0), (2,0), (2,1)
    assert X[0] > 0.9
    assert X[0] > abs(X[1]) and X[0] > abs(X[2])


def test_extract_timeseries_shape():
    affine = np.eye(4)
    func = nib.Nifti1Image(rng.standard_normal((6, 6, 6, 30)).astype("float32"), affine)
    maps = np.zeros((6, 6, 6, 2), dtype="float32")
    maps[:3, ..., 0] = 1                    # region 1 = left half
    maps[3:, ..., 1] = 1                    # region 2 = right half
    ts = extract_timeseries(func, nib.Nifti1Image(maps, affine))
    assert ts.shape == (30, 2)


def test_alignment_passes():
    check_alignment(["data/0010042_rest.nii.gz"], ["0010042"])


def test_alignment_fails_on_mismatch():
    with pytest.raises(ValueError):
        check_alignment(["data/0010042_rest.nii.gz"], ["0010064"])


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_align_phenotypes_reorders_rows():
    paths = ["data/0010042/scan.nii.gz", "data/2014113/scan.nii.gz"]
    pheno = pd.DataFrame({"Subject": [2014113, 10042, 999], "adhd": [1, 0, 1]})
    out = align_phenotypes(paths, pheno, "Subject")
    assert out["Subject"].tolist() == [10042, 2014113]
    assert out["adhd"].tolist() == [0, 1]


def test_align_phenotypes_errors_when_missing():
    with pytest.raises(ValueError):
        align_phenotypes(["data/0010042/scan.nii.gz"], pd.DataFrame({"Subject": [1]}), "Subject")