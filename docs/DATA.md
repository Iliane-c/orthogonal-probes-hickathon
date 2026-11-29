# The data

Checked on 28 November 2026 (`python -m src.inspect_data`).

| File | Rows | Content |
|---|---|---|
| `x_train_final.csv` (2.0 GB) | 869,896 | id, `clean_text`, date, source + 214 features. No targets (unsupervised challenge). |
| `x_test_final.csv` (0.86 GB) | 372,812 | same columns; ids 869,896 → 1,242,707 |
| `y_test_zero.csv` | 372,812 | `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`, all 0: the submission template |
| `x_Italia.csv` (0.95 GB) | 438,394 | Italian Parliament, 2006–2022: text, date, features; no id, no source |
| `sample_x_test.csv` / `.xlsx` | 10,000 | an extract of the test file |
| `Features_dictionary_EN_FR.xlsx` | 342 entries | definition of every feature, English and French |
| `dictionnaire_thematiques_parlement.xlsx` | 10 themes × ~50 terms | theme keywords in French, English and Italian |
| `folds.csv` (team) | 869,896 | `id`, `fold`: the shared 5-fold split of train, see VALIDATION.md |

## What the organisers said

- The challenge is **unsupervised**: there is no `y_train`.
- The leaderboard metric is **Lin's CCC**, not R².
- Predictions must lie in **[0, 1]**.
- 10 submissions per group.
- "Disregard the assumption that I and E are correlated" (feature families I and E,
  the two TF-IDF SVD blocks, which are not in the delivered files).

## Sources and dates

Four sources, exactly balanced: `assemblee`, `senat`, `uk_commons`, `us_congress`, with
217,474 speeches each in train and 93,203 each in test. Both files span 1988-11-22 to
2026-06-17, with identical proportions in every source × period cell. Rows are sorted by
source then date: sample at random, never take the first rows.

## Features present (214, no missing values)

| Family | Columns | What it measures |
|---|---|---|
| A | 29 | length, word length, sentence length, punctuation, type-token ratio |
| B | 32 | NRC VAD lexicon: mean, spread, quantiles of word valence, arousal, dominance |
| D | 50 | 50-dimensional GloVe mean embedding of the English text |
| F | 37 | pronouns, punctuation and emphasis in the original language |
| G | 38 | pronouns and positive/negative framing in the English text |
| H | 28 | lexicon in context: negation and intensifier scopes, emotional runs, start vs end |

The lexicon features were computed on an English translation (`text_en`) that is not
delivered. A speech with no lexicon word gets a hard-coded 0.5 on `nrc_*_mean`, and a
mean over one to three words is mostly noise.

## Not delivered

- Families E and I (`tfidf_svd_*`, `char_tfidf_svd_*`, 64 columns each), described in
  the dictionary.
- The English translation `text_en`.
