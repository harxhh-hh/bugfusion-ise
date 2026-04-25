# BUGFusion - experiment driver
# Harshdev Singh (3069793) - ISE coursework, April 2026
#
# For each (project, view) pair we run 30 stratified 70/30 splits and fit both
# the baseline and BUGFusion on the SAME training set per split, so the
# resulting metric pairs are paired observations (good for Wilcoxon).
#
# Outputs (all under ../results):
#   raw_results.csv   one row per (split, project, view, method)
#   summary.csv       per (project, view, metric) means + Wilcoxon p + A12
#   aggregate.csv     pooled metrics (this is what Table 1 in the report uses)
#   runtime.csv       train+predict wall-clock per method

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from models import build_baseline, build_proposed  # noqa: E402
from stats import a12_magnitude, paired_wilcoxon, vargha_delaney_a12  # noqa: E402


PROJECTS = ["pyproj-core", "pyproj-ml", "pyproj-web", "pyproj-infra"]
VIEWS = ["title", "text"]
METRICS = ["accuracy", "precision", "recall", "f1", "auc", "mcc"]
N_REPEATS = 30
TEST_SIZE = 0.30


def _evaluate(model, X_tr, X_te, y_tr, y_te) -> Dict[str, float]:
    model.fit(X_tr, y_tr)
    y_hat = model.predict(X_te)
    try:
        y_prob = model.predict_proba(X_te)[:, 1]
    except AttributeError:
        # decision_function would also work, but predict_proba is enough for
        # both pipelines we use here.
        y_prob = y_hat.astype(float)
    return {
        "accuracy":  accuracy_score(y_te, y_hat),
        "precision": precision_score(y_te, y_hat, zero_division=0),
        "recall":    recall_score(y_te, y_hat, zero_division=0),
        "f1":        f1_score(y_te, y_hat, zero_division=0),
        "auc":       roc_auc_score(y_te, y_prob),
        "mcc":       matthews_corrcoef(y_te, y_hat),
    }


def run(data_csv: str, out_dir: str, n_repeats: int = N_REPEATS) -> None:
    df = pd.read_csv(data_csv)
    os.makedirs(out_dir, exist_ok=True)

    rows: List[dict] = []
    t0 = time.time()
    total = len(PROJECTS) * len(VIEWS) * n_repeats
    done = 0

    for project in PROJECTS:
        sub = df[df["project"] == project].reset_index(drop=True)
        y = sub["label"].to_numpy()
        for view in VIEWS:
            X = sub[view].to_numpy()
            splitter = StratifiedShuffleSplit(
                n_splits=n_repeats, test_size=TEST_SIZE, random_state=42,
            )
            for rep, (tr, te) in enumerate(splitter.split(X, y)):
                X_tr, X_te = X[tr], X[te]
                y_tr, y_te = y[tr], y[te]

                m_base = build_baseline()
                t = time.time()
                metrics_b = _evaluate(m_base, X_tr, X_te, y_tr, y_te)
                t_base = time.time() - t

                m_prop = build_proposed(random_state=rep)
                t = time.time()
                metrics_p = _evaluate(m_prop, X_tr, X_te, y_tr, y_te)
                t_prop = time.time() - t

                rows.append({"project": project, "view": view, "rep": rep,
                             "method": "baseline", "train_time_s": t_base, **metrics_b})
                rows.append({"project": project, "view": view, "rep": rep,
                             "method": "proposed", "train_time_s": t_prop, **metrics_p})
                done += 1
                if done % 5 == 0:
                    el = time.time() - t0
                    eta = (el / done) * (total - done)
                    print(f"[{done:3d}/{total}] {project:12s} {view:5s} rep={rep:02d}  "
                          f"base F1={metrics_b['f1']:.3f}  prop F1={metrics_p['f1']:.3f}"
                          f"  (elapsed {el:5.0f}s eta {eta:5.0f}s)")

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(out_dir, "raw_results.csv"), index=False)

    # Per-(project, view) summary with Wilcoxon + A12.
    sum_rows: List[dict] = []
    for project in PROJECTS:
        for view in VIEWS:
            sub = raw[(raw["project"] == project) & (raw["view"] == view)]
            for metric in METRICS:
                b = sub[sub["method"] == "baseline"].sort_values("rep")[metric].values
                p = sub[sub["method"] == "proposed"].sort_values("rep")[metric].values
                _, pval = paired_wilcoxon(p, b)
                a12 = vargha_delaney_a12(p, b)
                sum_rows.append({
                    "project": project, "view": view, "metric": metric,
                    "baseline_mean": float(np.mean(b)),
                    "baseline_std":  float(np.std(b, ddof=1)),
                    "proposed_mean": float(np.mean(p)),
                    "proposed_std":  float(np.std(p, ddof=1)),
                    "delta":         float(np.mean(p) - np.mean(b)),
                    "wilcoxon_p":    pval,
                    "A12":           a12,
                    "A12_mag":       a12_magnitude(a12),
                })
    pd.DataFrame(sum_rows).to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # Pooled aggregate. Pair by (project, view, rep) so the Wilcoxon is paired.
    agg_rows: List[dict] = []
    for metric in METRICS:
        bdf = raw[raw["method"] == "baseline"][["project", "view", "rep", metric]].rename(columns={metric: "base"})
        pdf = raw[raw["method"] == "proposed"][["project", "view", "rep", metric]].rename(columns={metric: "prop"})
        merged = bdf.merge(pdf, on=["project", "view", "rep"])
        _, pval = paired_wilcoxon(merged["prop"].values, merged["base"].values)
        a12 = vargha_delaney_a12(merged["prop"].values, merged["base"].values)
        b = raw[raw["method"] == "baseline"][metric].values
        p = raw[raw["method"] == "proposed"][metric].values
        agg_rows.append({
            "metric": metric,
            "baseline_mean": float(np.mean(b)),
            "baseline_std":  float(np.std(b, ddof=1)),
            "proposed_mean": float(np.mean(p)),
            "proposed_std":  float(np.std(p, ddof=1)),
            "delta":         float(np.mean(p) - np.mean(b)),
            "wilcoxon_p":    pval,
            "A12":           a12,
            "A12_mag":       a12_magnitude(a12),
        })
    pd.DataFrame(agg_rows).to_csv(os.path.join(out_dir, "aggregate.csv"), index=False)

    rt = raw.groupby("method")["train_time_s"].agg(["mean", "std"]).round(3)
    rt.to_csv(os.path.join(out_dir, "runtime.csv"))

    print("\n=== DONE ===")
    print(pd.DataFrame(agg_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",    default=os.path.join(HERE, "..", "data", "corpus.csv"))
    ap.add_argument("--out",     default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    args = ap.parse_args()
    run(args.data, args.out, n_repeats=args.repeats)
