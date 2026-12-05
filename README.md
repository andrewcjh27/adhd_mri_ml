# ADHD-200 connectivity classifier: a leakage-aware evaluation

[![CI](https://github.com/andrewcjh27/adhd_mri_ml/actions/workflows/ci.yml/badge.svg)](https://github.com/andrewcjh27/adhd_mri_ml/actions/workflows/ci.yml)

**Finding:** On 864 children from 7 ADHD-200 sites, resting-state functional connectivity did **not** predict ADHD at held-out sites (mean within-site AUC **0.49**, within-site permutation p = **0.65**). It was beaten by simple **age + sex (0.67)** and **head-motion (0.56)** baselines, while the **scanner site** could be decoded from the same features with **93%** accuracy.

The contribution is the evaluation: site-held-out testing, a site-unbiased metric, confound baselines on identical splits, and a within-site permutation test. Together they show where an apparently promising fMRI classifier's signal actually comes from.

---

## How this project started

ADHD is diagnosed far more often in boys than in girls, and I first asked whether biology could explain part of that gap. In a [genomics project](https://github.com/andrewcjh27/adhd_project), I tested whether 76 GWAS-prioritized ADHD risk genes showed sex-biased expression across five GTEx brain regions, adjusting for age, RNA quality and ischemic time and comparing against 1,000 matched random gene sets. The risk genes showed no more sex difference than random genes did.

Gene expression is one step removed from how the brain works, so I turned to brain function directly: can resting-state connectivity tell children with ADHD apart from those without?

I already knew one way this could go wrong. Working with multi-institutional CT scans at Asan Medical Center, I learned how much images differ depending on which hospital they came from. ADHD-200 pools 7 sites with very different shares of ADHD cases, so a model could learn the hospital and look like it was learning ADHD. ADHD is diagnosed through interviews and behavior ratings, so an objective brain-based marker would be valuable, especially for groups like girls who may be missed. But a marker that only works because of where a scan was taken would look trustworthy while being wrong. This project is built to tell those two apart.

## Problem

Published ADHD-vs-control classifiers from resting-state fMRI often report high accuracy that does not replicate. Two confounds explain much of the gap:

- **Site.** Multi-site datasets mix scanners, protocols and recruitment. ADHD prevalence also differs by site (0–57% here). A model can score well by recognising the scanner rather than the diagnosis, especially when train and test splits share sites.
- **Head motion.** Children with ADHD move more in the scanner, and motion distorts connectivity. A classifier can learn motion artefacts that track the label.

This repo asks whether connectivity carries ADHD signal **that transfers to an unseen site and beats these confounds**.

## Data

- **ADHD-200, Neuro Bureau "Athena" preprocessing**: region-averaged, band-pass-filtered resting-state time courses (`sfnwmrda…_TCs.1D`), plus the consolidated phenotype file (training and released test labels) and per-run motion summaries.
- **Atlas: CC200** (Craddock et al., 2012). 183 of its 190 regions are present and non-flat in every subject, giving **16,653 connections** per subject.
- **One scan per subject**: the first resting run of session 1.
- Raw data is **not committed**. Download it from NITRC (see *How to run*).

**Cohort** (`results/cc200_full/cohort_flow.json`): 973 phenotype rows → 26 Brown subjects removed (diagnoses withheld by the organizers) → 947 labeled → 75 failed or missing Athena QC → 1 missing sex → 871 eligible → 7 without a usable session-1 scan → **864 analysed** (324 ADHD, 540 controls).

| Site | Subjects | ADHD | Controls | Girls | Girls with ADHD | Mean age |
|---|---:|---:|---:|---:|---:|---:|
| KKI | 88 | 24 | 64 | 37 | 10 | 10.2 |
| NYU | 224 | 127 | 97 | 82 | 32 | 11.4 |
| NeuroIMAGE | 65 | 30 | 35 | 28 | 4 | 17.8 |
| OHSU | 104 | 40 | 64 | 48 | 12 | 9.1 |
| Peking (1–3 merged) | 240 | 99 | 141 | 70 | 11 | 11.7 |
| Pittsburgh | 96 | 4 | 92 | 44 | 1 | 15.1 |
| WashU | 47 | 0 | 47 | 23 | 0 | 11.3 |
| **Total** | **864** | **324** | **540** | **332** | **70** | **12.0** |

Sex is recorded sex (F/M). ADHD subjects are 78% male versus 51% of controls, so sex is itself a confound.

## Method

```mermaid
flowchart LR
    A["Athena ROI time series<br/>(CC200, 183 regions)"] --> B["Correlation matrix<br/>(Ledoit-Wolf)"]
    B --> C["Upper triangle<br/>16,653 edges"]
    C --> D["Fisher z"]
    D --> E["Standardize<br/>(fit on training sites)"]
    E --> F["L2 logistic regression<br/>C tuned by inner 5-fold CV"]
    F --> G["Predict held-out site"]
```

- **Leave-one-site-out (7 folds).** Each fold trains on 6 sites and tests on the 7th. Scaling, imputation and the choice of C (from 10⁻⁴ to 1) are all fit inside the training sites only. Classes are weighted to balance ADHD and controls.
- **Main metric: mean within-site AUC.** AUC is computed inside each held-out site, then averaged over the **5 sites with at least 10 ADHD and 10 control subjects**. Pooling predictions across sites is biased here: each fold's model is calibrated to its own training prevalence, so a constant predictor scores a pooled AUC of 0.31 instead of 0.50. The pooled number is reported only to show that bias.
- **Confound baselines on the same splits:** head motion only (max displacement and rotation), sex only, age + sex, and connectivity + age + sex.
- **Permutation test.** ADHD labels are shuffled **within each site**, which keeps each site's ADHD rate, and the full leave-one-site-out evaluation is rerun 500 times. p = (k + 1) / (500 + 1). Re-tuning C inside every permutation was too slow, so the test uses a fixed C = 0.01. The inner CV picked 0.01 in 3 of 7 folds, tied with 10⁻⁴ in 3.
- **Site decoding.** A multinomial logistic regression (C = 1) predicts the site from the same connectivity features, with 5-fold stratified CV.
- Every run is logged to **MLflow**, and every number below is read from **`results/cc200_full/`** (`models.csv`, `per_site.csv`, `metrics.json`, `permutation_null.csv`).

## Results

| Model (same leave-one-site-out splits) | Features | Mean within-site AUC | Mean within-site balanced accuracy | Pooled AUC (biased) |
|---|---:|---:|---:|---:|
| **Connectivity (CC200)** | 16,653 | **0.491** | 0.508 | 0.415 |
| Connectivity + age + sex | 16,655 | 0.496 | 0.513 | 0.417 |
| **Age + sex** | 2 | **0.667** | 0.603 | 0.627 |
| Sex only | 1 | 0.639 | 0.639 | 0.601 |
| Head motion only | 2 | 0.558 | 0.517 | 0.502 |
| Chance (constant prediction) | — | 0.500 | 0.500 | 0.305 |

| Check | Result |
|---|---|
| Permutation test, connectivity (500 within-site shuffles) | AUC 0.491 vs. null mean 0.501, **p = 0.65** |
| Site decoding from connectivity (7 sites) | **92.7%** accuracy, 91.1% balanced (chance 14.3%; largest site 27.8%) |

![Per-site AUC: connectivity vs. baselines](results/cc200_full/per_site_auc.png)

What this shows:
- **Connectivity is at chance at every held-out site** (AUC 0.35–0.54), and its mean (0.49) is indistinguishable from the permutation null.
- **Simple baselines beat it.** Age + sex reaches 0.67 and head motion reaches 0.56. Adding the connectivity features to age + sex lowers performance to 0.50, because the 16,653 weakly informative edges drown out the two useful covariates under L2 regularization.
- **The features encode site far more strongly than diagnosis** (93% site accuracy). An evaluation that shares sites between training and testing could easily mistake this scanner signal for ADHD signal.

## Limitations

- **One scan per subject** (session 1, first run, 72–257 time points depending on site). Using all runs would give more stable connectivity.
- **Site imbalance.** Pittsburgh (4 ADHD) and WashU (0 ADHD) can only serve as training sites, so the mean AUC covers 5 of 7 sites, and NeuroIMAGE contributes 30 ADHD cases.
- **One configuration.** One preprocessing pipeline (Athena), one atlas, one connectivity measure and a linear model. Tangent-space connectivity, other atlases or site harmonization might behave differently.
- **Permutation test with fixed C.** It uses C = 0.01 rather than re-tuning in each permutation (see Method).
- **Coarse motion summary.** Only maximum displacement and rotation are available, not framewise displacement, and they are missing for 156 test-release subjects (imputed within the training folds).
- **Labels and sex.** The three ADHD subtypes are pooled into one label, and sex is recorded rather than chromosomal.

## How to run

**1. Get the data** (free NITRC account): from the [Neuro Bureau ADHD-200 preprocessed release](https://www.nitrc.org/projects/neurobureau) download the Athena *CC200 Time Courses Corrected Filtering*, *Test Release CC200 Time Courses*, `adhd200_preprocessed_phenotypics.tsv`, and the `{Site}_motion.csv` files. Extract them to:

```
data/adhd200_athena/
├── adhd200_preprocessed_phenotypics.tsv
├── motion/            # *_motion.csv
├── KKI/ NYU/ NeuroIMAGE/ OHSU/ Peking_1/ Peking_2/ Peking_3/ Pittsburgh/ WashU/ Brown/
```

**2. Install** (Python 3.12):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e .
```

**3. Run, in this order:**

```bash
python -m adhd_ml.build_features configs/features_cc200.yaml   # -> outputs/features/cc200_correlation_<hash>.*
python -m adhd_ml.train          configs/model_cc200.yaml      # -> results/cc200_full/*.csv|json + MLflow run
python -m adhd_ml.report         configs/model_cc200.yaml      # -> per_site_auc.png, cohort tables
mlflow ui --backend-store-uri sqlite:///mlflow.db              # browse runs
```

The feature file name includes a hash of the feature config, so changing a setting never overwrites earlier features. The full evaluation, including 500 permutations, takes about an hour on 2 CPU cores.

**Tests and Docker.** `pytest` runs 22 tests on synthetic data, covering the loaders, alignment checks, leave-one-site-out evaluation, permutation test, site decoding and an end-to-end `train.py` run. **All pass**, and GitHub Actions runs them on every push, both directly and inside Docker:

```bash
pytest
docker build -t adhd-mri-ml . && docker run --rm adhd-mri-ml        # runs the test suite
```

## Next steps (not done yet)

- **Sex-stratified analysis:** train and test within girls and within boys, to remove the sex confound. A draft script (`src/adhd_ml/sex_analysis.py`) exists, but its results are not validated or reported here.
- **GNN / 3D CNN comparison:** a graph neural network on the connectivity matrix, or a 3D CNN on the images, evaluated on the same leave-one-site-out splits and baselines.
- Tangent-space connectivity and ComBat site harmonization (fit on training sites only).

## Repository layout

```
src/adhd_ml/   athena.py (loaders) · connectivity.py · build_features.py · model.py (pipeline, LOSO, permutation, site decoding) · train.py · report.py
configs/       features_cc200.yaml · model_cc200.yaml (full data) · features.yaml · model.yaml (40-subject Nilearn prototype)
results/       cc200_full/ — every number in this README
notebooks/     exploration on the 40-subject sample and data checks (not the source of results)
tests/         pytest suite, run in CI
```

**Data and references:** ADHD-200 Consortium (2012), *Front. Syst. Neurosci.* 6:62; Bellec et al. (2017), *The Neuro Bureau ADHD-200 Preprocessed repository*, NeuroImage 144:275–286; Craddock et al. (2012), *Hum. Brain Mapp.* 33:1914–1928.
