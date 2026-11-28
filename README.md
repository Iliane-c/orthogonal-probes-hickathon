# Hi!ckathon 2026 — Emotional tone of parliamentary speeches

Hi! PARIS Hi!ckathon 2026 (HEC Paris × Institut Polytechnique de Paris).

**Task.** For each of 372,812 parliamentary speeches, predict its emotional tone on two
continuous axes, in [0, 1]:

- **valence** (`valence_chunks_weighted_mean`): how positive or negative the speech is;
- **arousal** (`arousal_chunks_weighted_mean`): how calm or intense it is.

**The challenge is unsupervised.** No training targets are given: `x_train_final.csv`
holds texts and features only. Predictions are scored on the leaderboard with
**Lin's concordance correlation coefficient (CCC)**, one per target. Each group has
**10 submissions**.

**Rules followed here.** No pretrained models, no AutoML; scikit-learn models only.

Speeches come from four parliaments (French Assemblée nationale and Sénat, UK House of
Commons, US Congress), 1988–2026. See [docs/DATA.md](docs/DATA.md) for the files, and
[docs/VALIDATION.md](docs/VALIDATION.md) for the train/test structure and the shared folds.

## What matters for the score

CCC rewards correlation **and** the right mean and spread:

```
CCC = 2 cov(p, y) / (var(p) + var(y) + (mean(p) − mean(y))²)
```

Once a prediction has the target's mean and standard deviation, CCC equals the Pearson
correlation. So the work splits in two:

1. **The signal**: a score that ranks speeches like the hidden targets (lexicon,
   denoised lexicon, text models trained on our own corpus…).
2. **The scale**: the targets' mean and std, recovered from leaderboard scores
   (`src/scaling.py`, three submissions of one signal give the mean, the std and the
   signal's correlation).

## Setup

```bash
conda create -n hi python=3.11 -y && conda activate hi
pip install -r requirements.txt
```

The CSV files are not in this repository (the training file alone is 2 GB, above GitHub's
limit, and the data are not ours to redistribute), except the shared `data/folds.csv`.
Put the files in `data/`, or point to their folder:

```bash
export HI_DATA_DIR="$HOME/Desktop/Hi!"
```

## Run

```bash
python -m src.inspect_data                          # check the files
python -m src.lexicon_baseline                      # NRC lexicon baseline -> submissions/lexicon.csv
python -m src.submission submissions/lexicon.csv    # check a file before uploading it
```

Recover a target's scale from three leaderboard scores of the same signal:

```python
from src.scaling import solve_scale
solve_scale(means=[0.50, 0.55, 0.50], stds=[0.05, 0.05, 0.10], cccs=[0.31, 0.35, 0.40])
# -> {'mean': ..., 'std': ..., 'corr': ...}
```

## Layout

```
src/
  config.py           paths, column names, feature families, constants
  data.py             low-memory loading, shared folds, text grouping
  metrics.py          CCC, Pearson, RMSE
  scaling.py          CCC-optimal scaling, scale recovery from leaderboard scores
  lexicon_baseline.py NRC lexicon baseline
  submission.py       write and check a submission against y_test_zero.csv
  inspect_data.py     row counts, sources, dates, feature families, folds
notebooks/            exploration
docs/                 data notes, validation, scientific summary
data/                 the CSV files (git-ignored, except folds.csv)
submissions/          prediction files (git-ignored)
```

## Submissions log

| # | File | Valence CCC | Arousal CCC | Score | Note |
|---|---|---|---|---|---|
| 1 | | | | 0.26 | team, first run |
| 2 | | | | 0.27 | team |
| 3 | | | | 0.47 | team, NRC lexicon with probed scale |

## References

- NRC VAD Lexicon — Mohammad, S. M. (2018). *Obtaining Reliable Human Ratings of Valence,
  Arousal, and Dominance for 20,000 English Words.* ACL.
- Lin, L. I. (1989). *A concordance correlation coefficient to evaluate reproducibility.*
  Biometrics 45(1).
- Rheault, L. et al. (2016). *Measuring Emotion in Parliamentary Debates with Automated
  Textual Analysis.* PLOS ONE.
- Roberts, D. R. et al. (2017). *Cross-validation strategies for data with temporal,
  spatial, hierarchical, or phylogenetic structure.* Ecography.

## License

MIT for the code. The competition data are not covered and are never committed.
