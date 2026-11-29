"""Load the competition files with low memory use.

The training file is about 2 GB. Numeric columns are read as float32 and the
raw text is skipped unless asked for.

The files are sorted by source then date: never take the first N rows as a
sample, use ``sample_frac`` (random, seeded).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def read_header(path: Path) -> list[str]:
    return pd.read_csv(path, nrows=0).columns.tolist()


def feature_columns(path: Path = C.X_TEST) -> list[str]:
    """All numeric feature columns (everything except id, text, date, source)."""
    return [c for c in read_header(path) if c not in C.META_COLS]


def family_of(column: str) -> str:
    for family, prefixes in C.FAMILY_PREFIXES.items():
        if column.startswith(prefixes):
            return family
    return "A_style"


def columns_by_family(columns: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in columns:
        out.setdefault(family_of(c), []).append(c)
    return out


def load_x(path: Path, columns: list[str] | None = None, with_text: bool = False,
           sample_frac: float | None = None, chunksize: int = 100_000) -> pd.DataFrame:
    """Read a feature file in chunks, numeric features as float32.

    columns     numeric columns to keep (default: all of them)
    with_text   also keep clean_text
    sample_frac keep a random fraction of the rows (seeded), for quick runs
    """
    header = read_header(path)
    feats = [c for c in header if c not in C.META_COLS]
    if columns is not None:
        feats = [c for c in feats if c in set(columns)]
    usecols = [c for c in header if c in (C.ID, C.DATE, C.SOURCE)] + feats
    if with_text and C.TEXT in header:
        usecols.append(C.TEXT)
    dtype = {c: np.float32 for c in feats}
    if C.TEXT in usecols:
        dtype[C.TEXT] = str
    rng = np.random.default_rng(C.SEED)
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, dtype=dtype, keep_default_na=False,
                             na_values={c: [""] for c in feats}, chunksize=chunksize):
        if sample_frac is not None:
            chunk = chunk[rng.random(len(chunk)) < sample_frac]
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    if C.SOURCE in df:
        df[C.SOURCE] = df[C.SOURCE].astype("category")
    if C.DATE in df:
        df[C.DATE] = pd.to_datetime(df[C.DATE], errors="coerce")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Year and fractional year from the date (same distribution in train and test)."""
    if C.DATE in df:
        d = df[C.DATE]
        new = pd.DataFrame({
            "year": d.dt.year.astype("float32"),
            "year_frac": (d.dt.year + (d.dt.dayofyear - 1) / 366).astype("float32"),
        }, index=df.index)
        df = pd.concat([df.drop(columns=new.columns, errors="ignore"), new], axis=1)
    return df


# --- Cross-validation folds -------------------------------------------------

_NON_WORD = re.compile(r"[\W_]+")


def normalise_text(text: str) -> str:
    """Lower case, punctuation removed: the key that groups repeated phrases."""
    return _NON_WORD.sub(" ", str(text).lower()).strip()


def text_group(texts: pd.Series) -> np.ndarray:
    """A 64-bit hash of each normalised text, to group copies of a phrase."""
    return np.array([int.from_bytes(hashlib.md5(normalise_text(t).encode()).digest()[:8],
                                    "little") for t in texts], dtype=np.uint64)


def load_folds(df: pd.DataFrame) -> np.ndarray:
    """The team's shared folds (data/folds.csv), aligned on df's ids.

    Every copy of a text is in one fold, so repeated stock phrases do not leak
    between training and validation. Exact texts never cross between the
    official train and test files, which these folds reproduce.
    """
    folds = pd.read_csv(C.FOLDS)
    f = df[[C.ID]].merge(folds, on=C.ID, how="left")["fold"]
    if f.isna().any():
        raise ValueError(f"{f.isna().sum()} rows have no fold in {C.FOLDS.name}")
    return f.to_numpy(dtype=int)


def make_folds(df: pd.DataFrame, n_folds: int = C.N_FOLDS) -> np.ndarray:
    """Rebuild folds with the team's recipe, for data outside folds.csv
    (e.g. train + test together): grouped by normalised text, stratified by source."""
    from sklearn.model_selection import StratifiedGroupKFold
    groups = text_group(df[C.TEXT])
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=C.SEED)
    fold = np.empty(len(df), dtype=int)
    for k, (_, va) in enumerate(cv.split(df, y=df[C.SOURCE].astype(str), groups=groups)):
        fold[va] = k
    return fold
