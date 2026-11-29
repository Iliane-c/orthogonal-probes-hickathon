"""Lexicon baseline: the organisers' NRC lexicon means, shrunk toward the median
when few words are covered, then put on a chosen scale for CCC.

Shrinkage (the team's "method 2"): with coverage w = nrc_word_coverage,

    score = w * nrc_mean + (1 - w) * median(train nrc_mean, rows with coverage > 0)

so a speech with no lexicon word gets the median instead of the hard-coded 0.5.

Scale: by default the mean and std of the raw nrc_*_mean on the test file. Pass
the values recovered with src.scaling.solve_scale to use the targets' own scale.

    python -m src.lexicon_baseline
    python -m src.lexicon_baseline --v-scale 0.55 0.10 --a-scale 0.45 0.08 --name lexicon_probed
    python -m src.lexicon_baseline --no-rescale --name lexicon_raw
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import config as C
from . import submission
from .scaling import to_scale

LEXICON = {C.VALENCE: "nrc_V_mean", C.AROUSAL: "nrc_A_mean"}
COVERAGE = "nrc_word_coverage"


def lexicon_scores(test: pd.DataFrame, train: pd.DataFrame) -> dict[str, pd.Series]:
    w = test[COVERAGE].clip(0, 1)
    out = {}
    for target, col in LEXICON.items():
        median = train.loc[train[COVERAGE] > 0, col].median()
        out[target] = w * test[col].clip(0, 1) + (1 - w) * median
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v-scale", nargs=2, type=float, metavar=("MEAN", "STD"))
    ap.add_argument("--a-scale", nargs=2, type=float, metavar=("MEAN", "STD"))
    ap.add_argument("--no-rescale", action="store_true")
    ap.add_argument("--name", default="lexicon.csv")
    args = ap.parse_args()

    cols = [COVERAGE, *LEXICON.values()]
    test = pd.read_csv(C.X_TEST, usecols=[C.ID, *cols])
    train = pd.read_csv(C.X_TRAIN, usecols=cols)
    scores = lexicon_scores(test, train)

    preds = {}
    for target, flag in [(C.VALENCE, args.v_scale), (C.AROUSAL, args.a_scale)]:
        if args.no_rescale:
            preds[target] = scores[target].to_numpy()
            continue
        raw = test[LEXICON[target]]
        mean, std = flag if flag else (raw.mean(), raw.std())
        preds[target] = to_scale(scores[target], mean, std)

    name = args.name if args.name.endswith(".csv") else args.name + ".csv"
    submission.write(test[C.ID], preds[C.VALENCE], preds[C.AROUSAL], name)


if __name__ == "__main__":
    main()
