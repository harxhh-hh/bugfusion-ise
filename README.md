# BUGFusion

A CPU-only tool for **bug report classification** (bug vs. non-bug) that
replaces the TF-IDF + Multinomial Naive Bayes baseline from Lab 1 of the
Intelligent Software Engineering module with a dual-view, class-balanced
linear ensemble.

**Author:** Harshdev Singh (Student ID: 3069793)  —  University of Birmingham ISE coursework  —  17 April 2026

## Headline result

On a 240-run stratified benchmark (4 projects × 2 views × 30 repeats),
BUGFusion significantly outperforms the baseline on 4 of 6 metrics with
**large** Vargha–Delaney effect size:

| Metric     | Baseline | BUGFusion | Δ (pp) | A₁₂ | Wilcoxon *p* |
|------------|---------:|----------:|-------:|-----:|-------------:|
| Accuracy   | 0.824    | 0.847     | +2.34  | 0.68 | 2.7e-25      |
| Precision  | 0.799    | 0.780     | −1.88  | 0.41 | 3.1e-15      |
| **Recall** | **0.682**| **0.826** |**+14.39**|**0.87**|**2.7e-39**|
| **F1**     | **0.731**| **0.799** |**+6.83** |**0.72**|**3.5e-35**|
| AUC        | 0.871    | 0.873     | +0.16  | 0.51 | 0.061 (ns)   |
| **MCC**    | **0.604**| **0.678** |**+7.39** |**0.71**|**1.8e-30**|

(See `results/aggregate.csv` and `report/report.pdf`.)

## Repository layout

```
bugfusion-ise/
  code/
    dataset.py            # deterministic benchmark generator
    models.py             # build_baseline(), build_proposed()
    stats.py              # Wilcoxon + Vargha-Delaney A12
    run_experiments.py    # main experimental driver
    make_figures.py       # rebuild PDF/PNG figures
    make_architecture.py  # rebuild the architecture diagram
    cli.py                # single-issue classifier
  data/                   # corpus.csv (auto-generated, reproducible)
  results/                # raw_results / summary / aggregate / runtime CSVs
  figures/                # PDFs and PNGs used in the report
  report/
    report.pdf            # main 6-page submission
    manual.pdf            # user manual
    replication.pdf       # replication instructions
    requirements.pdf      # requirements document
    report.tex, refs.bib
  requirements.txt        # exact package pins
  README.md
```

## Install

```bash
git clone https://github.com/harxhh-hh/bugfusion-ise && cd bugfusion-ise
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce every number in the report

```bash
python code/dataset.py            # 1-2 s  -> data/corpus.csv (seed=20250417)
python code/run_experiments.py    # ~30 s  -> results/*.csv
python code/make_figures.py       # 2 s    -> figures/*.{pdf,png}
python code/make_architecture.py  # 1 s    -> figures/architecture.{pdf,png}
```

Wall-clock time on a laptop: under one minute.  All randomness is seeded
(`PRNG=20250417`, `StratifiedShuffleSplit.random_state=42`); results are
bit-identical across machines up to floating-point rounding.

## Classify a single issue

```bash
python code/cli.py --train data/corpus.csv \
    --text "Traceback (most recent call last): RuntimeError on backward()"
# => label = bug    P(bug) = 0.94

python code/cli.py --train data/corpus.csv --threshold 0.75 \
    --text "RFC: should we add a --dry-run flag?"
# => label = nonbug P(bug) = 0.17
```

## Using your own data

Any CSV with `text` and `label` columns will work, where `label` is
`0` (non-bug) or `1` (bug).  For instance, to run BUGFusion over the
public NLBSE'23 dataset:

```python
from datasets import load_dataset   # pip install datasets
ds = load_dataset("NLBSE/nlbse23-issue-classification", split="train")
ds.to_pandas().assign(label=lambda d: (d.labels == "bug").astype(int))\
  .rename(columns={"issue_title": "title", "issue_body": "body"})\
  .assign(text=lambda d: d.title.fillna("") + ". " + d.body.fillna(""))\
  .to_csv("data/nlbse23.csv", index=False)
```

then:

```bash
python code/run_experiments.py --data data/nlbse23.csv
```

## What BUGFusion does differently to the baseline

1. **Dual-view TF-IDF features**: a *word* (1-2 gram) view captures topical
   cues; a *character* (3-5 gram, `char_wb`) view captures robust sub-word
   signals like exception suffixes (`*Error`), version strings (`v1.12`) and
   identifiers that survive tokenisation noise.  The views are stacked with
   `FeatureUnion` and L2-normalised.
2. **SMOTE over-sampling** of the minority (bug) class — applied *inside*
   each training fold via `imblearn.Pipeline` so there is no leakage.
3. **Calibrated linear ensemble**: Logistic Regression (class-balanced) +
   Complement Naive Bayes, combined by soft voting (weights 2:1).

All three choices are individually known in the text-classification
literature; their combination on bug-report triage is, to my knowledge,
novel.

## Citing

Please cite the main report (`report/report.pdf`):

> Singh, H.  *BUGFusion: a dual-view, class-balanced linear ensemble for
> bug report classification.*  University of Birmingham ISE coursework
> (Student ID: 3069793), April 2026.

## Licence

Coursework submission — released for academic review.
