# Experiments

One folder per person or method, e.g. `experiments/lexicon_student/`,
`experiments/tfidf_ridge/`. Work freely inside your own folder (notebooks,
scripts, notes); do not edit someone else's.

Shared rules, so that results are comparable:

- load data with `src.data.load_x` and validate with the shared folds
  (`src.data.load_folds`, `data/folds.csv`);
- score with `src.metrics.ccc`;
- write submissions with `src.submission.write`, which checks ids, order and the
  [0, 1] range;
- log every leaderboard submission in the table of the main README.

Code that more than one method needs moves to `src/`.

Start your folder with a short `README.md`: the idea, how to run it, the result.
