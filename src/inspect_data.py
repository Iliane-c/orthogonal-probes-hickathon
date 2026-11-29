"""Check the delivered files: row counts, sources, dates, feature families, folds.

    python -m src.inspect_data
"""
from __future__ import annotations

import pandas as pd

from . import config as C
from .data import columns_by_family, read_header


def scan(path, chunksize=200_000):
    header = read_header(path)
    use = [c for c in (C.ID, C.SOURCE, C.DATE) if c in header]
    n, sources, dates = 0, {}, []
    for chunk in pd.read_csv(path, usecols=use, chunksize=chunksize):
        n += len(chunk)
        if C.SOURCE in chunk:
            for k, v in chunk[C.SOURCE].value_counts().items():
                sources[k] = sources.get(k, 0) + int(v)
        d = chunk[C.DATE].dropna().astype(str)
        dates += [d.min(), d.max()]
    return n, sources, (min(dates), max(dates))


def main():
    for path in [C.X_TRAIN, C.X_TEST, C.X_ITALY]:
        if not path.exists():
            print(f"{path.name}: missing")
            continue
        n, sources, dates = scan(path)
        feats = [c for c in read_header(path) if c not in C.META_COLS]
        fam = {k: len(v) for k, v in columns_by_family(feats).items()}
        print(f"{path.name}: {n} rows, {len(feats)} features, dates {dates[0]} -> {dates[1]}")
        print(f"  sources {sources or 'none'}")
        print(f"  families {fam}")
    if C.Y_TEST_TEMPLATE.exists():
        print(f"{C.Y_TEST_TEMPLATE.name}: {len(pd.read_csv(C.Y_TEST_TEMPLATE))} rows")
    if C.FOLDS.exists():
        f = pd.read_csv(C.FOLDS)
        print(f"{C.FOLDS.name}: {len(f)} rows, fold sizes {f['fold'].value_counts().sort_index().tolist()}")
    else:
        print(f"{C.FOLDS.name}: missing")


if __name__ == "__main__":
    main()
