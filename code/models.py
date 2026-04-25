# BUGFusion - baseline + proposed pipeline definitions
# Harshdev Singh (3069793) - ISE coursework, April 2026

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import Normalizer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


def build_baseline() -> SkPipeline:
    # Lab 1 baseline: word unigrams + Multinomial Naive Bayes, defaults.
    return SkPipeline(steps=[
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 1),
            min_df=2, max_df=0.95,
            strip_accents="unicode",
            lowercase=True,
        )),
        ("clf", MultinomialNB()),
    ])


def build_proposed(random_state: int = 0) -> ImbPipeline:
    # BUGFusion = (word + char) TF-IDF -> L2 -> SMOTE (in-fold) -> LR + CNB vote.
    # The char_wb view picks up "*Error" / version-string patterns that the
    # word view misses. SMOTE is wrapped in imblearn.Pipeline so it only
    # touches the training fold (no leakage).

    word_view = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2, max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        analyzer="word",
    )
    char_view = TfidfVectorizer(
        ngram_range=(3, 5),
        min_df=2, max_df=0.95,
        sublinear_tf=True,
        analyzer="char_wb",
    )

    log_reg = LogisticRegression(
        C=1.0, solver="liblinear", max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
    )
    c_nb = ComplementNB(alpha=0.3)

    # LogReg is the stronger learner, so I give it twice the vote weight and
    # let CNB pull it back when it gets confidently wrong.
    voter = VotingClassifier(
        estimators=[("logreg", log_reg), ("cnb", c_nb)],
        voting="soft", weights=[2, 1],
    )

    return ImbPipeline(steps=[
        ("features", FeatureUnion([("word", word_view), ("char", char_view)])),
        ("norm",     Normalizer(norm="l2", copy=False)),
        ("smote",    SMOTE(random_state=random_state, k_neighbors=5)),
        ("clf",      voter),
    ])
