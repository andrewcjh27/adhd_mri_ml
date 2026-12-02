import numpy as np

from adhd_ml.model import evaluate_loso, fisher_z, make_pipeline, site_groups, _shuffle_within, permutation_test_loso

def test_site_groups_merges_subsites():
    out = site_groups(["Peking_1", "Peking_2", "NYU", "Peking_3"])
    assert list(out) == ["Peking", "Peking", "NYU", "Peking"]


def test_fisher_z_is_finite_at_edges():
    assert np.isfinite(fisher_z(np.array([-1.0, 0.0, 1.0]))).all()


def test_loso_learns_a_separable_signal():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 30)
    X = rng.standard_normal((60, 10)) * 0.1
    X[:, 0] += y * 0.5                              # feature 0 carries the label
    groups = np.repeat(["A", "B", "C"], 20)
    overall, per_site, oof = evaluate_loso(make_pipeline(use_fisher_z=False), X, y, groups)
    assert overall["mean_site_auc"] > 0.9
    assert len(per_site) == 3 and len(oof) == 60

def test_shuffle_within_keeps_site_proportions():
    rng = np.random.default_rng(0)
    y = np.array([1, 1, 0, 0, 0, 0])
    groups = np.array(["A", "A", "A", "B", "B", "B"])
    yp = _shuffle_within(y, groups, rng)
    assert yp[groups == "A"].sum() == 2 and yp[groups == "B"].sum() == 0


def test_permutation_detects_real_signal():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 30)
    X = rng.standard_normal((60, 5)) * 0.1
    X[:, 0] += y * 0.5
    groups = np.repeat(["A", "B", "C"], 20)
    obs, null, p = permutation_test_loso(make_pipeline(use_fisher_z=False), X, y, groups,
                                         n_permutations=20, seed=0)
    assert obs > 0.9 and p < 0.1