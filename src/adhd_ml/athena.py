"""Load ADHD-200 Athena-preprocessed time courses, phenotypes and motion summaries."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# Site codes in the consolidated phenotype file (2 = Brown, whose labels were withheld)
SITE_CODES = {1: "Peking", 3: "KKI", 4: "NeuroIMAGE", 5: "NYU", 6: "OHSU", 7: "Pittsburgh", 8: "WashU"}


def load_phenotypes(path):
    """Consolidated phenotype file -> one clean row per usable subject."""
    ph = pd.read_csv(path, sep="\t")
    ph.columns = ph.columns.str.strip()
    ph = ph[ph["DX"].astype(str).str.strip() != "pending"]     # drop withheld labels (Brown)
    ph = ph[ph["QC_Athena"] == 1]                              # keep scans that passed QC
    out = pd.DataFrame({
        "subject_id": ph["ScanDir ID"].astype(int),
        "site": ph["Site"].map(SITE_CODES),
        "dx": ph["DX"].astype(int),
        "sex": ph["Gender"].map({0: "F", 1: "M"}),
        "age": pd.to_numeric(ph["Age"], errors="coerce"),
    })
    out["adhd"] = (out["dx"] > 0).astype(int)                  # any ADHD subtype = 1
    out["is_male"] = (out["sex"] == "M").astype(int)
    return out.dropna(subset=["site", "sex"]).reset_index(drop=True)


def find_scan(root, subject_id, atlas, filtered=True):
    """First session-1 resting scan for a subject (rest_1 if present), or None."""
    prefix = "sfnwmrda" if filtered else "snwmrda"
    sid = f"{int(subject_id):07d}"                             # folders use 7-digit IDs, e.g. 0010042
    hits = sorted(Path(root).glob(f"*/{sid}/{prefix}{sid}_session_1_rest_*_{atlas}_TCs.1D"))
    return hits[0] if hits else None


def read_timeseries(path):
    """Athena .1D file -> DataFrame (time points x regions), without the bookkeeping columns."""
    df = pd.read_csv(path, sep="\t")
    df.columns = df.columns.str.strip()
    return df.loc[:, df.columns.str.startswith("Mean_")].astype(float)


def run_name(path):
    """'...session_1_rest_2_cc200_TCs.1D' -> 'session_1_rest_2'."""
    return re.search(r"session_\d+_rest_\d+", Path(path).name).group(0)


def load_motion(motion_dir):
    """Per-run maximum head motion and rotation from the site motion files."""
    frames = []
    for f in sorted(Path(motion_dir).glob("*_motion.csv")):
        m = pd.read_csv(f)
        m.columns = m.columns.str.strip()
        parsed = m["File"].astype(str).str.extract(r"rp_(\d+)_(session_\d+_rest_\d+)")
        ok = parsed.notna().all(axis=1)
        frames.append(pd.DataFrame({
            "subject_id": parsed.loc[ok, 0].astype(int),
            "run": parsed.loc[ok, 1],
            "max_motion_mm": m.loc[ok, "Max Motion (mm)"],
            "max_rotation_deg": m.loc[ok, "Max Rotation (degree)"],
        }))
    return pd.concat(frames, ignore_index=True).drop_duplicates(["subject_id", "run"])