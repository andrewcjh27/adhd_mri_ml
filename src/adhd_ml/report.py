"""Figure + cohort tables for the README, built only from saved files.
Usage: python -m adhd_ml.report configs/model_cc200.yaml   (after adhd_ml.train)

Writes to `results_dir`:
  per_site_auc.png   per-site AUC: connectivity vs. demographic and motion baselines
  cohort.csv         subjects per site (ADHD, controls, girls, age)
  cohort_flow.json   how 973 phenotype rows became the analysed sample
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from adhd_ml.athena import load_phenotypes  # noqa: E402
from adhd_ml.model import site_groups  # noqa: E402

# Validated categorical slots 1-3 (light surface); marker shape is a second, colour-free cue.
SERIES = [
    ("connectivity", "Connectivity (CC200)", "#257de0", "o"),
    ("age_sex", "Age + sex", "#f47230", "s"),
    ("motion_only", "Head motion", "#00b894", "D"),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def per_site_figure(per_site, models, path):
    conn = per_site[per_site["model"] == "connectivity"]
    used_sites = sorted(conn.loc[conn["used_in_mean"], "site"])
    excluded = conn.loc[~conn["used_in_mean"], ["site", "n_adhd"]].sort_values("site")
    rows = used_sites + ["Mean (5 sites)"]
    ypos = {s: i for i, s in enumerate(reversed(rows))}

    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=200)
    fig.patch.set_facecolor("white")
    ax.axvline(0.5, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(0.5, len(rows) - 0.45, "chance", color=MUTED, fontsize=8, ha="center", va="bottom")

    offsets = {"connectivity": 0.18, "age_sex": 0.0, "motion_only": -0.18}
    for key, label, color, marker in SERIES:
        d = per_site[per_site["model"] == key].set_index("site")
        xs = [d.loc[s, "roc_auc"] for s in used_sites] + [models.loc[key, "mean_site_auc"]]
        ys = [ypos[s] + offsets[key] for s in rows]
        ax.scatter(xs, ys, s=46, color=color, marker=marker, edgecolor="white", linewidth=1.2,
                   zorder=3, label=label)

    ax.axhline(ypos["Mean (5 sites)"] + 0.5, color=GRID, lw=1)
    ax.set_yticks(range(len(rows)), list(reversed(rows)), fontsize=9, color=TEXT)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0.25, 0.9)
    ax.set_ylim(-0.6, len(rows) - 0.15)
    ax.set_xlabel("AUC within the held-out site (leave-one-site-out)", fontsize=9, color=TEXT)
    ax.tick_params(axis="x", labelsize=8, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=8.5,
              handletextpad=0.3, columnspacing=1.4)
    note = ", ".join(f"{r.site} ({r.n_adhd} ADHD)" for r in excluded.itertuples())
    fig.text(0.01, 0.01, f"Training-only sites, too few ADHD cases for a within-site AUC: {note}.",
             fontsize=7.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def cohort_tables(features, phenotypes_path, out):
    pheno = pd.read_csv(features + ".pheno.csv")
    pheno["site"] = site_groups(pheno["site"])
    cohort = (pheno.groupby("site")
              .agg(n=("adhd", "size"), adhd=("adhd", "sum"),
                   girls=("is_male", lambda s: int((s == 0).sum())),
                   girls_with_adhd=("adhd", lambda s: int(((s == 1) & (pheno.loc[s.index, "is_male"] == 0)).sum())),
                   age_mean=("age", "mean"))
              .assign(controls=lambda d: d["n"] - d["adhd"]))
    cohort = cohort[["n", "adhd", "controls", "girls", "girls_with_adhd", "age_mean"]]
    cohort.loc["Total"] = cohort.sum(numeric_only=True)
    cohort.loc["Total", "age_mean"] = pheno["age"].mean()
    cohort["age_mean"] = cohort["age_mean"].round(1)
    cohort.to_csv(out / "cohort.csv")

    raw = pd.read_csv(phenotypes_path, sep="\t")
    raw.columns = raw.columns.str.strip()
    labeled = raw[raw["DX"].astype(str).str.strip() != "pending"]
    usable = load_phenotypes(phenotypes_path)        # same filter the feature builder uses
    flow = {
        "phenotype_rows": int(len(raw)),
        "labels_withheld_brown": int(len(raw) - len(labeled)),
        "labeled": int(len(labeled)),
        "failed_or_missing_athena_qc": int((labeled["QC_Athena"] != 1).sum()),
        "labeled_and_qc_passed": int((labeled["QC_Athena"] == 1).sum()),
        "missing_sex": int((labeled["QC_Athena"] == 1).sum() - len(usable)),
        "eligible": int(len(usable)),
        "no_usable_session1_scan": int(len(usable) - len(pheno)),
        "analysed": int(len(pheno)),
    }
    (out / "cohort_flow.json").write_text(json.dumps(flow, indent=2))
    return cohort, flow


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    out = Path(cfg.get("results_dir", "results"))
    per_site = pd.read_csv(out / "per_site.csv")
    models = pd.read_csv(out / "models.csv").set_index("model")
    per_site_figure(per_site, models, out / "per_site_auc.png")
    meta = json.loads(Path(cfg["features"] + ".json").read_text())
    cohort, flow = cohort_tables(cfg["features"], meta["config"]["phenotypes"], out)
    print(cohort.to_string())
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
