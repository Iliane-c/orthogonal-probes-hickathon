"""Write and check a submission in the format of y_test_zero.csv.

    python -m src.submission submissions/my_file.csv   # check an existing file

The team has 10 submissions in total: check every file here before uploading.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def template() -> pd.DataFrame:
    return pd.read_csv(C.Y_TEST_TEMPLATE)


def write(ids, valence, arousal, name: str) -> Path:
    """Align predictions on the template's ids and order, check, then save."""
    pred = pd.DataFrame({C.ID: np.asarray(ids), C.VALENCE: valence, C.AROUSAL: arousal})
    out = template()[[C.ID]].merge(pred, on=C.ID, how="left", validate="one_to_one")
    check(out)
    C.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = C.SUBMISSION_DIR / name
    out.to_csv(path, index=False, float_format="%.6f")
    print(f"wrote {path} ({len(out)} rows)")
    for t in C.TARGETS:
        print(f"  {t}: mean {out[t].mean():.4f}, std {out[t].std():.4f}")
    return path


def check(sub: pd.DataFrame) -> None:
    tpl = template()
    if list(sub.columns) != list(tpl.columns):
        raise ValueError(f"columns {list(sub.columns)} != template {list(tpl.columns)}")
    if len(sub) != len(tpl) or not (sub[C.ID].values == tpl[C.ID].values).all():
        raise ValueError("ids differ from the template (count or order)")
    lo, hi = C.PRED_RANGE
    for t in C.TARGETS:
        v = sub[t]
        if v.isna().any() or not np.isfinite(v).all():
            raise ValueError(f"missing or non-finite predictions in {t}")
        if (v < lo).any() or (v > hi).any():
            raise ValueError(f"{t} has values outside [{lo}, {hi}]")
    print("submission format OK")


if __name__ == "__main__":
    check(pd.read_csv(Path(sys.argv[1])))
