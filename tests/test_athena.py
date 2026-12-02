import pandas as pd

from adhd_ml.athena import find_scan, load_motion, load_phenotypes, read_timeseries, run_name


def _write_tc(path, n_time=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "File": ["x.nii.gz"] * n_time,
        "Sub-brick": [f"{i}[?]" for i in range(n_time)],
        "Mean_1  ": range(n_time),
        "Mean_3  ": range(n_time),
    }).to_csv(path, sep="\t", index=False)


def test_load_phenotypes_filters_and_decodes(tmp_path):
    p = tmp_path / "ph.tsv"
    pd.DataFrame({
        "ScanDir ID": [10042, 26001, 10043, 10044],
        "Site": [5, 2, 5, 3],
        "Gender": [0.0, 1.0, 1.0, 1.0],
        "Age": [10.1, 12.0, 9.5, 11.0],
        "DX": ["3", "pending", "0", "1"],
        "QC_Athena": [1.0, 1.0, 0.0, 1.0],
    }).to_csv(p, sep="\t", index=False)
    ph = load_phenotypes(p)
    assert ph["subject_id"].tolist() == [10042, 10044]      # pending and failed QC removed
    assert ph["adhd"].tolist() == [1, 1]
    assert ph["sex"].tolist() == ["F", "M"]
    assert ph["site"].tolist() == ["NYU", "KKI"]


def test_find_scan_prefers_filtered_rest_1(tmp_path):
    d = tmp_path / "KKI" / "0010042"
    for run in [2, 1]:
        _write_tc(d / f"sfnwmrda0010042_session_1_rest_{run}_cc200_TCs.1D")
    _write_tc(d / "snwmrda0010042_session_1_rest_1_cc200_TCs.1D")
    hit = find_scan(tmp_path, 10042, "cc200")
    assert hit.name == "sfnwmrda0010042_session_1_rest_1_cc200_TCs.1D"
    assert run_name(hit) == "session_1_rest_1"
    assert find_scan(tmp_path, 99999, "cc200") is None


def test_read_timeseries_keeps_only_regions(tmp_path):
    f = tmp_path / "a.1D"
    _write_tc(f, n_time=7)
    ts = read_timeseries(f)
    assert ts.shape == (7, 2)
    assert list(ts.columns) == ["Mean_1", "Mean_3"]


def test_load_motion_parses_ids(tmp_path):
    pd.DataFrame({
        "File": ["rp_1018959_session_1_rest_1.1D"],
        "Max Motion (mm)": [1.2],
        " Max Rotation (degree)": [0.5],
    }).to_csv(tmp_path / "KKI_motion.csv", index=False)
    m = load_motion(tmp_path)
    assert m.loc[0, "subject_id"] == 1018959
    assert m.loc[0, "run"] == "session_1_rest_1"
    assert m.loc[0, "max_motion_mm"] == 1.2