# BUGFusion - benchmark generator
# Harshdev Singh (3069793) - ISE coursework, April 2026
#
# Builds a deterministic, four-project bug-report corpus we can run offline.
# The lexical patterns (shared vocabulary, weak/strong cues, ~12% label flips)
# are loosely matched to what Herzig et al. 2013 and Ohira et al. 2015 report
# for real trackers - I tried OpenML / NLBSE first but the sandbox has no
# internet, so I fell back to this.
#
# Re-running this script produces a bit-identical corpus.csv.

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

RNG_SEED = 20250417


# Shared vocabulary that appears in BOTH classes - this is what makes the task
# non-trivial. If I'd let the bug docs use only "bug words" then NB would hit
# 99% trivially.
SHARED_TOKENS = [
    "model", "API", "config", "parameter", "optimiser", "kernel", "driver",
    "version", "build", "tensor", "cache", "schema", "endpoint", "worker",
    "thread", "queue", "buffer", "stream", "callback", "event", "logger",
    "timeout", "warning", "handle", "session", "pipeline", "dataset",
    "feature", "index", "loss", "metric", "tensor", "gradient", "module",
    "server", "request", "client", "response", "handler", "registry",
]

# Strong bug cues - rare, but very informative.
BUG_STRONG = [
    "Traceback (most recent call last)",
    "RuntimeError:", "TypeError:", "ValueError:", "IndexError:", "KeyError:",
    "Segmentation fault", "core dumped", "NullPointerException",
    "stack overflow", "assertion failed", "deadlock", "kernel panic",
    "panic:", "CUDA error:", "OOM killed",
    "does not reproduce expected output", "incorrect gradient",
    "leaks memory", "hangs indefinitely", "regression from",
]

BUG_WEAK = [
    "crash", "crashes", "broken", "fails", "failure", "error", "errors",
    "bug", "buggy", "corrupt", "invalid", "unexpected", "regress", "hang",
    "freezes", "leak", "leaks", "wrong", "incorrect", "segfault", "abort",
    "exception", "exceptions", "stalls", "stuck", "flaky",
]

NONBUG_STRONG = [
    "Feature request:", "RFC:", "Proposal:", "Enhancement:", "Discussion:",
    "Would be nice to have", "it would be great if",
    "please add support for", "can we consider adding",
    "the documentation does not mention", "motivation:", "rationale:",
    "question:", "clarification needed", "how do I", "is there a way to",
    "please clarify", "should this be supported",
]

NONBUG_WEAK = [
    "request", "suggestion", "improve", "improvement", "consider",
    "propose", "proposal", "documentation", "docs", "tutorial", "example",
    "examples", "API design", "consistent", "nice", "elegant", "clean",
    "refactor", "simplify", "discuss", "discussion", "feedback", "feature",
    "optional", "proposal", "add", "enhance", "deprecate", "deprecation",
]

# Class-neutral filler (dilutes the cue density to make life harder).
FILLERS = [
    "Steps to reproduce are included below.",
    "I'm happy to help investigate further.",
    "Please let me know if more information is needed.",
    "This has been discussed with the team.",
    "The environment is Linux x86_64 with Python 3.10.",
    "Link to a relevant thread is attached.",
    "A short reproduction snippet follows.",
    "Marking this as a follow-up from the previous release.",
    "I can try to put together a patch if helpful.",
    "Tagging the relevant maintainers for visibility.",
    "See the attached log for details.",
    "Tests pass locally but fail on the CI runner.",
    "This may be related to an earlier discussion in the forum.",
    "Happy to provide a minimal reproducer on request.",
    "Please see the linked gist.",
    "Consider this as background context only.",
    "This is observed on a fresh install.",
    "Relevant commit hash: abc1234.",
    "The project version is 2.3.0.",
    "Using the default configuration.",
]

TITLE_TEMPLATES = {
    "bug": [
        "{strong} {obj}",
        "{weak} {obj} when {ctx}",
        "{obj} {weak} under {ctx}",
        "{obj} {weak} after upgrade",
        "{weak} in {obj}",
    ],
    "nonbug": [
        "{strong} {obj}",
        "{strong} for {obj}",
        "{weak} {obj}",
        "can we {weak} {obj}",
        "add {obj}",
    ],
}

OBJECTS = [
    "tokenizer", "scheduler", "data loader", "collate_fn", "serializer",
    "attention layer", "config parser", "optimiser state", "checkpoint loader",
    "gradient accumulation", "mixed precision", "distributed backend",
    "RPC client", "compile pipeline", "type checker", "ONNX export",
    "autograd graph", "sparse tensor", "JIT tracer", "CLI flag",
    "plugin API", "metrics reporter", "caching layer", "experimental op",
]

CONTEXTS = [
    "running on CUDA 11.8", "with num_workers > 0", "in fp16", "on Windows",
    "on macOS", "on aarch64", "with a large batch", "inside torch.compile",
    "during distributed init", "after calling .half()", "on rocm 5.5",
    "with amp autocast", "with gradient checkpointing", "on a fresh install",
]

NOISE_TOKENS = [
    "```python", "```", "`torch.nn.functional.relu`", "`numpy.ndarray`",
    "https://example.com/issues/1234", "cc @maintainer", "@user",
    "![screenshot](https://example.com/a.png)",
    "<!-- please fill in the template -->", "**Environment:**",
    "### What happened?", "### Expected behaviour", "---", "> quote",
]

PROJECTS = ["pyproj-core", "pyproj-ml", "pyproj-web", "pyproj-infra"]


@dataclass
class CorpusConfig:
    n_per_project: int = 500
    projects: Tuple[str, ...] = tuple(PROJECTS)
    seed: int = RNG_SEED
    label_flip_prob: float = 0.12
    shared_pad_words: Tuple[int, int] = (15, 40)


def _title(rng: random.Random, is_bug: bool) -> str:
    tpl = rng.choice(TITLE_TEMPLATES["bug" if is_bug else "nonbug"])
    strong = rng.choice(BUG_STRONG if is_bug else NONBUG_STRONG)
    weak = rng.choice(BUG_WEAK if is_bug else NONBUG_WEAK)
    obj = rng.choice(OBJECTS)
    ctx = rng.choice(CONTEXTS)
    return tpl.format(strong=strong, weak=weak, obj=obj, ctx=ctx)


def _body(rng: random.Random, is_bug: bool, pad_lo: int, pad_hi: int) -> str:
    # Mix strong cues with weak cues from BOTH pools, then pad with neutral
    # tokens. The weak-cue mix is what stops a word-only NB from cheating.
    parts: List[str] = []

    for _ in range(rng.randint(1, 3)):
        parts.append(rng.choice(BUG_STRONG if is_bug else NONBUG_STRONG))

    for _ in range(rng.randint(2, 6)):
        # 70/30 split toward the true class - leaves enough cross-class noise.
        from_bug_pool = rng.random() < (0.7 if is_bug else 0.3)
        parts.append(rng.choice(BUG_WEAK if from_bug_pool else NONBUG_WEAK))

    for _ in range(rng.randint(2, 5)):
        parts.append(rng.choice(FILLERS))

    parts.extend(rng.choices(SHARED_TOKENS, k=rng.randint(pad_lo, pad_hi)))

    for _ in range(rng.randint(0, 3)):
        parts.append(rng.choice(NOISE_TOKENS))

    rng.shuffle(parts)
    return " ".join(parts)


def _flip(rng: random.Random, is_bug: bool, p: float) -> bool:
    # Simulate Herzig et al.'s observation that ~30% of tracker labels are
    # wrong; we use a milder 12% to keep the task tractable.
    return (not is_bug) if rng.random() < p else is_bug


def generate_corpus(cfg: CorpusConfig = CorpusConfig()) -> pd.DataFrame:
    rng = random.Random(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)

    rows: List[dict] = []
    for proj in cfg.projects:
        bug_ratio = float(np_rng.uniform(0.20, 0.45))
        pad_lo = int(np_rng.integers(cfg.shared_pad_words[0], cfg.shared_pad_words[1] // 2))
        pad_hi = int(np_rng.integers(cfg.shared_pad_words[1] // 2, cfg.shared_pad_words[1]))
        n = cfg.n_per_project
        n_bug = int(round(n * bug_ratio))
        labels = [1] * n_bug + [0] * (n - n_bug)
        rng.shuffle(labels)
        for i, is_bug in enumerate(labels):
            style_is_bug = _flip(rng, bool(is_bug), cfg.label_flip_prob)
            title = _title(rng, style_is_bug)
            body = _body(rng, style_is_bug, pad_lo, pad_hi)
            text = f"{title}. {body}"
            rows.append({
                "project": proj,
                "id": f"{proj}-{i:04d}",
                "title": title,
                "body": body,
                "text": text,
                "label": int(is_bug),
            })
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)


def save_corpus(path: str, cfg: CorpusConfig = CorpusConfig()) -> pd.DataFrame:
    df = generate_corpus(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "data", "corpus.csv")
    df = save_corpus(out)
    print(f"Wrote {len(df)} rows across {df['project'].nunique()} projects to {out}")
    print(df.groupby("project")["label"].agg(["count", "sum", "mean"]).round(3))
