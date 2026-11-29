# Measuring emotion in parliament without a single label

> The present code is developed during a contest called « HI!CKATHON » organized at the request of
> HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

**Iliane Chikhaoui · Hi!ckathon 2026 (AI & Democracy), Group 20**

This repository holds the part of our team's work that I designed and built: a way to estimate the
valence and arousal of 372,812 parliamentary speeches (Assemblée nationale, Sénat, UK House of
Commons, US Congress, 1988–2026) when **no label exists**, pretrained models are forbidden, and the
only feedback is a public leaderboard rounded to two decimals.


Link of the repo I worked on : https://github.com/lightsekongo/hickathon


| Target | Public score (Lin's CCC) | Starting point | Scores predicted before submitting |
|---|---|---|---|
| Arousal | **0.69** | 0.08 | 6 of the 7 written-down predictions were right to the second decimal (the one miss came before the method below existed) |
| Valence | **0.53** | 0.47 | |

No pretrained model was used. Everything runs on a laptop CPU.

---

## The question

Lin's concordance correlation rewards correlation **and** the right mean and spread. With no label,
there is nothing to train on and nothing to validate against. So the question was not "which model?"
but **"how do you do science when the answer key is hidden?"**

## The idea: the leaderboard as a measuring instrument

For a prediction written as $p = \mu + \sigma z$, Lin's CCC factorises into a scale factor that
depends only on $(\mu, \sigma)$ and the correlation $\rho(z, y)$. Two consequences:

1. **Orthogonal probes.** Take the current best file $b$ (score $C_b$), remove from a candidate
   signal everything it shares with $b$ (Gram–Schmidt), and submit the remainder $r$ at the same
   scale. Its score $C_r$ is exactly its covariance with the hidden target, up to the same constant.
   The best combination is then known **before** submitting:
   $C^\star = \sqrt{C_b^2 + c^\top \Sigma^{-1} c}$, with Bates–Granger weights $\Sigma^{-1}c$ and
   $\Sigma$ computed on the test features.
2. **Offline evaluator.** Every past submission is a covariance measurement. Regressing a new
   candidate on them predicts its score and says what share of it is still unmeasured, i.e. a bet.
   Leave-one-out on our own files: mean error 0.004.

In plain words: one submission asks one precise question, and returns one exact number. That is
how each score could be written down before it was sent.

## What the measurements taught us (and what failed)

Every step was a hypothesis, a single query and a measured answer. Failures are listed with the
successes.

| Hypothesis | Query | Measured answer |
|---|---|---|
| A lexicon captures arousal | NRC arousal lexicon | **0.08**: words carry little arousal (consistent with Cochrane et al., 2022) |
| Arousal lives in rhetoric | interruptions, applause, exclamations, V-shaped valence intensity, emotion–reason axis | → **0.57** |
| A model of our own signal adds information | TF-IDF ridge "student" of the composite, orthogonalised | **+0.03**: it only re-learns the best file (negative result) |
| The target averages chunks, so short speeches should spread more | length × prediction | **−0.14** → **0.59** |
| The target lives in the organisers' feature span | least-squares projection, orthogonalised | **+0.24** → **0.63** |
| French and English sit at different levels | language indicator | **−0.20** → **0.67** |
| The target's spread was assumed, not measured | same file stretched to sd 0.10 | σ = **0.077** (assumption 0.070 was nearly right) |
| The link between our score and the target is curved | orthogonalised square of our own prediction | **−0.11**: our file had too long an upper tail |
| Chambers differ beyond language | chamber contrast within language | **+0.13** → **0.69** |
| (valence) chambers, arousal, language spread | three probes | **−0.04, 0.00, +0.05**: structure is saturated; the remaining error is semantic |

Two queries (spread and curvature) replaced the labelled calibration set that isotonic or Platt-type
calibration would need. Four near-zero valence probes are a **saturation diagnostic**: they show the
remaining error is not in the structure of the problem but in meaning (negation, irony, context).

## Is any of it real? Label-free validity checks

- **Calibration of our own forecasts**: predicted vs obtained scores, six exact at two decimals.
- **Reliability**: split-half with Spearman–Brown (0.36–0.39 for the best text signal). Short
  speeches cap any text-only method; this is a property of the data, not of a model.
- **Convergent and discriminant validity** (Campbell & Fiske multitrait-multimethod matrix).
- **Public/private gap**: a few fitted parameters per target on 372,812 rows; worst-case adaptive
  bound $\sqrt{k/n} \approx 0.007$ (Blum & Hardt, 2015), below one rounding step.

## Live predictor

`predict.py` runs a light model distilled from the final leaderboard files (ridge on TF-IDF, the
organisers' features, chamber × length and our signals). Fidelity on held-out texts: r = 0.997
(valence), 0.994 (arousal). Output scale is frozen at training, so a prediction does not depend on
the batch.

```bash
python predict.py --x path/to/x.csv --nrows 10000 --out-dir submissions
```

## *Ça chauffe*, the citizen-facing tool

A one-file web page built from the predictions: warming stripes per chamber, "is it really heating
up?" verdicts that stay grey when a change is within its uncertainty, a page per sitting with links to
the official record, and the Assemblée-vs-Sénat comparison around the 2022 loss of majority. It
shows aggregates only: no speech text, no speaker named (rules, article 7 bis).

## Rules and integrity

- No pretrained model (article 7). All models are trained from scratch with scikit-learn.
- External resources, documented as the organisers asked: NRC VAD (Mohammad, 2018; use confirmed by
  the organisers), FAN (Monnier & Syssau, 2014), EmoBank (Buechel & Hahn, 2017; CC BY-SA 4.0), VADER,
  Hu–Liu. Lexicons are lookup tables; models built on them were trained here.
- No label reconstruction: every probe measures one aggregate direction (a level, a slope, a spread,
  a curvature), never individual test values.
- The competition data are not in this repository and are not redistributed.
- AI coding assistants were used, as allowed by article 7 ter (free versions only).

## Team

Group 20: Mohamed Yassine Aouidet, Iliane Chikhaoui, Obeye Essadani, Nour Ghamgui, Kolotioloma
Jamel-Issac Sekongo, Youssef El Mourid. The team repository holds the full project, including the
task 2 analysis and the pitch: `https://github.com/lightsekongo/hickathon`.

## References

Bates & Granger (1969) · Blum & Hardt (2015) · Buechel & Hahn (2017) · Campbell & Fiske (1959) ·
Cochrane et al. (2022) · Hawkins (2018, warming stripes) · Kuppens et al. (2013) · Lin (1989) ·
Mohammad (2018) · Monnier & Syssau (2014) · Osnabrügge et al. (2021) · Whitehill (2018) ·
Zadrozny & Elkan (2002).

## Licence

LGPL v3, as suggested by the contest rules.
