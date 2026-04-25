# BUGFusion - command-line classifier
# Harshdev Singh (3069793) - ISE coursework, April 2026
#
# Usage:
#   python code/cli.py --train data/corpus.csv \
#       --text "Traceback (most recent call last): RuntimeError on backward()"
#
# CSV must have a 'text' column and an integer 'label' column (1 = bug).

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pandas as pd  # noqa: E402

from models import build_proposed  # noqa: E402


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="bugfusion",
                                 description="Classify a single issue report as bug or non-bug.")
    ap.add_argument("--train", required=True,
                    help="Labelled training CSV (needs 'text' and 'label' columns).")
    ap.add_argument("--text", required=True,
                    help="Title+body of the issue to classify (quote it).")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Decision threshold on P(bug). Default 0.5.")
    ap.add_argument("--seed", type=int, default=0,
                    help="PRNG seed for the proposed pipeline.")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    if not os.path.isfile(args.train):
        print(f"error: training file not found: {args.train}", file=sys.stderr)
        return 2

    df = pd.read_csv(args.train)
    needed = {"text", "label"}
    if not needed.issubset(df.columns):
        print(f"error: training CSV must contain {sorted(needed)}; "
              f"found {sorted(df.columns)}", file=sys.stderr)
        return 2

    model = build_proposed(random_state=args.seed)
    model.fit(df["text"].astype(str).values, df["label"].astype(int).values)

    p_bug = float(model.predict_proba([args.text])[0, 1])
    label = "bug" if p_bug >= args.threshold else "nonbug"
    print(f"label = {label}   P(bug) = {p_bug:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
