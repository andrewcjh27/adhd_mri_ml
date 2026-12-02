import numpy as np

from adhd_ml.model import evaluate_loso, fisher_z, make_pipeline, site_groups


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
    assert overall["accuracy"] > 0.9
    assert len(per_site) == 3 and len(oof) == 60