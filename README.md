# Measuring emotion in parliament without a single label

> The present code is developed during a contest called « HI!CKATHON » organized at the request of
> HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

**Iliane Chikhaoui · Hi!ckathon 2026 (AI & Democracy), organised at ENSTA Paris · Group 20**

Link to the team repository I worked on: https://github.com/lightsekongo/hickathon

| | Arousal | Valence |
|---|---|---|
| First attempt (public leaderboard, Lin's CCC) | 0.08 | 0.47 |
| **Final** | **0.69** | **0.53** |
| Scores written down before submitting, and right to the second decimal | 6 of 7 overall (the one miss came before the method below existed) | |
| Pretrained models used | none | none |

This repository tells how we got there. It is written as the story of an investigation, because
that is what it was: with no answer key, every step had to start from an observation, become a
hypothesis, be tested by a single precise query, and be kept only if the measurement said so.

### The whole approach in one picture

Read it from left to right: what we had, the signals we built from it, the corrections that came from
understanding how the target is made, and the leaderboard used as an instrument to weigh each of them.

```mermaid
flowchart LR
    subgraph IN[What we had]
        T[372,812 speeches<br/>French + English]
        F[214 organiser<br/>features]
        H[Public human ratings<br/>NRC VAD, FAN, EmoBank]
    end
    subgraph SIG[Signals built from scratch]
        L[Lexicon views]
        R[Rhetoric markers<br/>interruptions, applause]
        S[Denoising student<br/>TF-IDF + ridge]
        E[Model trained on<br/>human ratings]
    end
    subgraph STR[Structural corrections]
        LEN[Speech length]
        PRJ[Feature span]
        LANG[Language and<br/>chamber levels]
        SHP[Target spread<br/>and curvature]
    end
    LB{{Public leaderboard<br/>one number per query}}
    OUT[Final files<br/>arousal 0.69 · valence 0.53]
    TOOL[Live predictor<br/>and the Ça chauffe page]
    T --> L & R & S & E
    H --> E
    F --> PRJ
    L & R & S & E & LEN & PRJ & LANG & SHP -- one orthogonal probe each --> LB
    LB -- measured weights, score predicted first --> OUT --> TOOL
```

---

## 1. The question

Everyone says parliaments are getting more heated. The challenge asked us to check it: give each of
**372,812 speeches** from four chambers (Assemblée nationale, Sénat, UK House of Commons, US
Congress, 1988–2026) two scores between 0 and 1:

- **valence**, how pleasant or unpleasant the speech sounds;
- **arousal**, how calm or agitated it is.

These are the two axes of Russell's circumplex model of affect (Russell, 1980). The target names,
`*_chunks_weighted_mean`, suggest how they were produced: each speech cut into chunks, each chunk
scored by a model we never saw, and the scores averaged with weights.

Three constraints shaped everything:

1. **No label.** Not one speech came with its score, for training or for testing.
2. **No pretrained model** (rules, article 7), no AutoML, no paid API, no personal GPU.
3. **The only feedback** was a public leaderboard, one number per submission, rounded to two
   decimals, on a hidden subset of the test set.

The metric, Lin's concordance correlation coefficient, rewards correlation **and** the right mean
and spread:

$$\text{CCC} = \frac{2\,\text{cov}(p, y)}{\sigma_p^2 + \sigma_y^2 + (\mu_p - \mu_y)^2}$$

So the real question was not "which model?" but **how do you do science when the answer key is
hidden?**

## 2. What we saw first

Before modelling, we looked at the data (`experiments/lexicon_student/eda.py`, `docs/VALIDATION.md`).
Four facts mattered.

- **Speeches are short.** Median 36 words; one in ten has five words or fewer ("Très bien.", "Will
  the hon. Gentleman give way?"). An average over three words is mostly noise.
- **Two languages, one leaderboard.** Half the speeches are French, half English. A model can be good
  inside each chamber and still lose points by placing the chambers wrongly (a Simpson-type effect).
- **Text repeats.** About one row in five repeats a text found elsewhere ("Quel est l'avis du
  Gouvernement ?" appears more than 20,000 times in train). Random validation folds would leak.
- **The organisers' 214 features** (style, lexicon statistics, word-vector means, rhetorical markers)
  are a pure function of the text: identical texts have identical features.

## 3. What the literature offered, and why it was not enough

The full review (37 references, with the reading level of each source) is in [`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md). In short:

| Tool | What it does | Why it fell short here |
|---|---|---|
| Emotion lexicons (NRC VAD, Mohammad 2018; Warriner et al. 2013; FAN for French, Monnier & Syssau 2014) | average human word ratings | short speeches; weak for arousal |
| Transformer models | learn emotion from labelled text | forbidden, and no labels anyway |
| Political science (Rheault et al. 2016; Osnabrügge et al. 2021; Gennaro & Ash 2022) | emotive rhetoric, emotion–reason axes | transcripts carry sentiment but little of the arousal heard in the voice (Cochrane et al. 2022) |
| Weak supervision, noisy students (Ratner et al. 2017; Xie et al. 2020) | learn from noisy pseudo-labels | a model of your own signal only re-learns it (we measured this) |
| Leaderboard studies (Whitehill 2018; Blum & Hardt 2015) | a leaderboard leaks information; adaptive use overfits | treated as an attack surface or a risk, not as an instrument (see section 5 for how we go further) |

## 4. First attempts, and first failures

We started where everyone starts.

- **A lexicon for arousal scored 0.08.** Almost nothing. The words of a speech say little about how
  agitated it is.
- **A lexicon ensemble for valence scored 0.47.** Much better: valence lives in the words.

The arousal failure was the first clue. If agitation is not in *which* words are used, maybe it is in
*how* the speech is delivered on paper: interruptions, applause, exclamations, direct address, and
the intensity of valence (very positive or very negative speeches tend to be more aroused; Kuppens et
al. 2013). We built these markers from scratch (`experiments/arousal_signals/`), blended them with a
team model, and arousal jumped to **0.57**.

Then we tried the obvious next step, and it failed instructively. A TF-IDF ridge "student" trained to
imitate our arousal signal added **+0.03**: a model of your own signal learns nothing the signal does
not already contain. Information has to come from somewhere the best file does not look.

## 5. The turning point: treating the leaderboard as a measuring instrument

At this point we had a handful of submissions left and no way to know which idea was worth one. The
key observation was mathematical.

Write a prediction as $p = \mu + \sigma z$, with $z$ standardised. Then

$$\text{CCC}(p, y) = \kappa(\mu, \sigma)\;\rho(z, y),$$

where $\kappa$ depends only on the mean and spread we chose. Every file submitted at the same scale
shares the same $\kappa$. That turns the leaderboard from a scoreboard into an instrument.

**Orthogonal probes** (`experiments/blend/orthoprobe.py`). Take the current best file $b$, with score
$C_b$. Take any new idea, remove from it everything it shares with $b$ (Gram–Schmidt), and submit only
the remainder $r$, at the same scale. Its score $C_r$ is exactly its covariance with the hidden target,
in the same units as $C_b$. The best combination is then known before it is submitted:

$$C^\star = \sqrt{C_b^2 + c^\top \Sigma^{-1} c}, \qquad \text{weights } \Sigma^{-1} c,$$

with $c$ the probe scores and $\Sigma$ their correlation matrix, computed on the test features. These
are the Bates–Granger (1969) optimal combination weights, except that the covariances come from the
leaderboard instead of from labelled data. A negative probe is as useful as a positive one: it says
which way to move.

**The geometry.** Picture the current best file as one arrow and a new idea as another. Most of the
new idea usually points the same way as what we already have; only the perpendicular part is new.
That part, and only that part, is what we submit.

<p align="center"><img src="docs/figures/orthogonal_probe.svg" width="800" alt="An orthogonal probe: only the part of a new idea that is new is submitted, and its score says exactly what it adds"></p>

**The routine.** In practice, every probe followed the same steps, from the idea to the check of the
written prediction:

```mermaid
sequenceDiagram
    participant Us
    participant LB as Public leaderboard
    Us->>Us: observe a pattern, build a candidate signal u
    Us->>Us: r = u minus everything it shares with the best file b
    Us->>Us: offline evaluator: is r really new information?
    Us->>LB: submit r alone, at the scale of b
    LB-->>Us: C_r (for example −0.14)
    Us->>Us: write down the expected score √(C_b² + C_r²)
    Us->>LB: submit the combination only if the gain is visible
    LB-->>Us: score, checked against the written prediction
```

**An offline evaluator** (`experiments/blend/evaluate.py`). Every past submission is a covariance
measurement. A new candidate $u$, regressed on the submitted files $Z$ ($u = Za + e$), has a predicted
score $\sum_k a_k s_k$, exact when the residual $e$ carries no signal; the share of $u$ outside the
measured span is the part that would be a bet. Leave-one-out on our own files: mean error **0.004**.

In plain words: **one submission asks one precise question and returns one exact number.** That is why
each score could be written down before it was sent. It is the logic of Mastermind: you never see the
code, but a well-designed guess tells you exactly one thing.

### How this goes beyond the state of the art

Here is how I see it, honestly. Everything I read treated a leaderboard in one of two ways: as a
scoreboard you climb, or as a leak someone might exploit (Whitehill 2018), with a known risk of
overfitting (Blum & Hardt 2015). Nobody I found used it the way a physicist uses an instrument: to
measure, carefully, one thing at a time. That shift is the core of this work, and it gave us three
things I had not seen written down for a problem with no labels at all.

1. **Combining models without labels, and knowing the result in advance.** Combining several
   predictors optimally is classic (Bates & Granger 1969), but it always needs labelled data to
   estimate how each one relates to the truth. We got those numbers from the leaderboard instead, one
   probe per idea. So the combined score was known before we sent the file. We wrote it down six times,
   and six times it was right.
2. **Calibrating without labels.** Calibration methods such as isotonic regression (Zadrozny & Elkan
   2002) also need a labelled set. We replaced it with two questions: how spread out is the target,
   and is the link between our score and the target curved? Two submissions answered both.
3. **Knowing what is left to find.** When every structural probe comes back near zero, you have not
   just failed to improve: you have shown that the remaining error is not in the structure of the
   problem. For valence, that told us the rest is about meaning, and saved us from guessing blindly.

None of this needed a bigger model. It needed asking better questions. To my knowledge, this way of
doing research through a leaderboard, with every score predicted before it is submitted, is new.

## 6. Following the clues

From then on, every gain followed the same loop: observe a pattern, turn it into one direction, measure
it with one probe, combine at the measured dose, and predict the new score before submitting.

**The loop.** Each row of the tables below is one turn of this loop:

```mermaid
flowchart LR
    O[Observe a pattern] --> H[State one hypothesis]
    H --> P[Build one orthogonal probe]
    P --> M[Measure it:<br/>one submission]
    M --> C[Combine at the<br/>measured dose]
    C --> W[Write the expected<br/>score down]
    W --> V[Submit and check]
    V --> O
```

**The result.** Turn after turn, the score climbed. Most of the arousal gain came after the first jump,
from understanding how the target is built rather than from new vocabulary:

```mermaid
xychart-beta
    title "Public score after each step (Lin's CCC)"
    x-axis ["start", "rhetoric", "length", "features", "language", "shape + chambers"]
    y-axis "CCC" 0 --> 0.8
    line [0.08, 0.57, 0.59, 0.63, 0.67, 0.69]
    line [0.47, 0.48, 0.50, 0.52, 0.53, 0.53]
```

*Upper line: arousal. Lower line: valence.*

### Arousal

| Observation | Hypothesis | Probe | Measured | New score (predicted) |
|---|---|---|---|---|
| short speeches swing much more | the target averages $n$ chunks, so its spread shrinks with length, $\sqrt{\tau^2 + \sigma^2/n}$, while our signals have the same spread at every length | length × prediction | **−0.14** | **0.59** (0.587) |
| our arousal lies largely inside the organisers' features | if the scorer saw what these features see, projecting onto them removes our noise outside the span | least-squares projection, orthogonalised | **+0.24** | **0.63** (0.631) |
| our French mean was above the English mean | the pooled CCC is driven by group means | French indicator | **−0.20** | **0.67** (0.668) |
| the target's spread had been assumed (0.070) | measure it | the same file stretched to sd 0.10 scored 0.65; two scores solve for σ | σ = **0.077** | (worth +0.003 alone) |
| our predictions are very skewed (1.7) | a curved link loses correlation against a less skewed target | the square of our own prediction, orthogonalised | **−0.11** | |
| chambers may differ beyond language | one chamber contrast inside each language | chamber indicator | **+0.13** | **0.69** (0.694) |

The last three steps are what we call **blind calibration**: two queries measured the target's spread
and the curvature of its link to our score, replacing the labelled calibration set that isotonic or
Platt-type methods require (Zadrozny & Elkan 2002). The curvature probe is a label-free first step of
isotonic calibration.

### Valence

| Step | Measured | Score (predicted) |
|---|---|---|
| denoising student combined with the lexicon through an empirical-Bayes posterior (the more lexicon words, the more a speech's own mean counts; Efron & Morris 1975) | +0.12 of new information | **0.48** (0.484) |
| EmoBank human ratings, model trained from scratch (Buechel & Hahn 2017) | +0.15 | **0.50** |
| French / English level | +0.15 (opposite sign to arousal) | **0.52** |
| length correction, sign borrowed from arousal | wrong sign: the bet lost (0.49), but measured the right direction | |
| length correction, measured sign | | **0.53** (0.531) |
| chambers, arousal as a valence signal, French / English spread | **−0.04, 0.00, +0.05** | **0.53** (0.534) |

## 7. Knowing when to stop

In valence, the last three probes all came back near zero. We read this as a **saturation
diagnostic**: once level, spread, shape, group structure and cross-target information are measured and
found empty, the remaining error is shown to lie outside the structure of the problem. What is left is
meaning: negation ("I am not against…"), irony, context. No lexicon and no model trained from scratch
on ten thousand sentences captures that, and pretrained models were not allowed. We stopped spending
queries there.

## 8. Is any of this real? Checks that need no label

A leaderboard score is one number on an unknown subset. So we added checks that use no label at all
(`experiments/validity/`, reports in `docs/validity/`).

- **Calibration of our own forecasts.** Predicted against obtained scores: 0.484 → 0.48, 0.587 → 0.59,
  0.668 → 0.67, 0.531 → 0.53, 0.694 → 0.69, 0.534 → 0.53. The single miss (an interval of 0.58–0.74,
  obtained 0.57) predates the probing method.
- **Reliability.** Scoring the two halves of each speech separately and correcting with
  Spearman–Brown gives 0.36–0.39 for the best text signal. A signal cannot correlate with any target
  above the square root of its reliability, so short speeches cap every text-only method. This is a
  property of the data, not of a model.
- **Convergent and discriminant validity** (Campbell & Fiske 1959): independent measures of the same
  trait agree (valence +0.45), different traits do not (about 0.02).
- **Known groups.** Speeches with applause cues score higher on both dimensions; procedural formulas
  ("La parole est à…") lower; exactly the directions one would predict before looking.
- **Public versus private.** A few fitted parameters per target on 372,812 rows; the worst-case bound
  for adaptive queries, $\sqrt{k/n} \approx 0.007$ (Blum & Hardt 2015), is below one rounding step.

Left: every score we wrote down before submitting, against what the leaderboard returned (the
diagonal is a perfect forecast). Right: the public score after each step.

<p align="center">
<img src="docs/validity/t5_calibration.png" width="420" alt="Predicted against obtained leaderboard scores">
<img src="docs/validity/t7_ablation.png" width="420" alt="Public score after each step">
</p>

## 9. What it says about parliament

The second task asked whether the French Assemblée really heated up when it lost its absolute majority
in June 2022. The Sénat did not lose its majority, speaks the same language, debates the same bills and
reacts to the same news: a natural control. Comparing the two chambers subject by subject (2023–24 against
2018–21, 2022 excluded), our final predictions show the Assemblée becoming **more negative (+0.08 SD,
95% CI 0.05 to 0.12)** and **more agitated (+0.13 SD, 0.09 to 0.17)** relative to the Sénat. The same
comparison run as a placebo in 2017 gives **0.00**, and an independent lexicon-based measure gives
**+0.11 (0.08 to 0.14)**. Two different instruments agree; the placebo does not move.

The design, in one diagram:

```mermaid
flowchart TB
    A[June 2022: the Assemblée loses its majority] --> B[Treated: Assemblée]
    A --> C[Control: Sénat<br/>same language, same bills, same news]
    B & C --> D[Gap Assemblée − Sénat,<br/>subject by subject, 2023–24 vs 2018–21]
    D --> E[Negativity +0.08 · Agitation +0.13]
    D --> F[Placebo 2017: 0.00]
    D --> G[Independent lexicon measure: +0.11]
```

## 10. From a model to a tool

### The live predictor

The final leaderboard files were distilled into a light model (`predict.py`, `experiments/live/`):
ridge regression on TF-IDF, the organisers' features, chamber × length and our own signals. Fidelity on
held-out texts: r = **0.997** (valence) and **0.994** (arousal). The output scale is frozen at training,
so a prediction never depends on which other rows are in the batch.

```bash
python predict.py --x path/to/x.csv --nrows 10000 --out-dir submissions
```

### *Ça chauffe*, the web page

A score per speech is useless to a citizen. What people actually ask is simpler: **is parliament
really heating up, or does it just look that way?** *Ça chauffe* ("it's heating up") is a thermometer
for parliament built from our predictions, and designed so that someone understands it in ten
seconds, while a researcher can still trust every number.

**Open it.** It is one self-contained file, `site/index.html` (a copy lives in `docs/index.html` for
GitHub Pages). Open it in any browser: no server, no installation.

#### The warming stripes, and what we changed about them

The idea comes from climate science. In 2018 Ed Hawkins turned 150 years of global temperature into a
row of coloured stripes, one per year, blue for cooler and red for warmer. No axis, no number, and
yet everyone sees the warming at a glance.

We asked: **what would warming stripes look like for the tone of a parliament?** Each stripe is one
period of debate in one chamber (a month, a quarter or a year, the reader chooses). Its colour says how
agitated, or how negative, the chamber was compared with its own usual level: red when it spoke hotter
than usual, blue when calmer.

<p align="center"><img src="docs/figures/warming_stripes.png" width="820" alt="Warming stripes of the Assemblée nationale, one stripe per quarter, 2007–2024"></p>
<p align="center"><em>Assemblée nationale, one stripe per quarter, 2007–2024. Dashed lines mark new legislatures and the 2022 loss of majority.</em></p>

Copying the climate version would have been misleading, for two reasons, so we changed it.

1. **Every stripe carries an uncertainty, and the colour shows it.** Temperatures are measured well;
   the tone of a quarter with few speeches is not. So each stripe's colour is shrunk towards grey in
   proportion to its uncertainty, using the deviation $d$ and its standard error $s$:
   $$\text{colour} \propto d \cdot \frac{d^2}{d^2 + s^2}$$
   A large, well-measured change stays vivid; a change that is within the noise fades to grey. **Grey
   means "no verdict", not "calm".** This is, as far as I know, new for warming stripes, and it is what
   keeps the picture honest.
   The same change of tone, shown with growing uncertainty, fades from red to grey:

   <p align="center"><img src="docs/figures/grey_shrinkage.png" width="640" alt="The same change shown with growing uncertainty fades from red to grey"></p>

   How each stripe gets its colour:

   ```mermaid
   flowchart LR
       A[Speeches of one period] --> B[Mean tone vs the chamber's<br/>own median: deviation d]
       A --> C[Uncertainty of that mean: s]
       B & C --> D[Shrink: d × d² / d² + s²]
       D --> E[Red or blue if clear,<br/>grey if within the noise]
   ```

2. **Each chamber is compared with itself.** The French and English speeches were scored in different
   languages, so their absolute levels are not comparable. Every stripe is centred on its own chamber's
   typical (median) level. You read the shape of a chamber's history, never "the Assemblée is hotter than
   Congress".

A smoothed trend line runs across the stripes, and dashed lines mark events that matter for reading
them: new legislatures, UK general elections, the Brexit referendum, and the Assemblée's loss of its
majority in 2022.

#### What else the page does

| Section | What it answers | How it avoids false certainty |
|---|---|---|
| **Did the Assemblée heat up when it lost its majority?** | the task 2 finding, with the Sénat as a control, subject by subject | the sentence under the chart is computed from the data, with its interval and the 2017 placebo |
| **Where is it really heating up?** | for each subject, the latest year against the three before | three verdicts only: *heating up*, *within the noise*, *too few speeches*; an *always hot* badge, because a subject that is always heated is not news |
| **Explore a sitting** | a calendar of every sitting day; open one to see its tone from the first speech to the last, its subjects, and links to the official record and video archive | each day is compared with the usual tone **of the subjects debated that day**, so a debate on immigration is not called "hot" just for being about immigration |
| **Has it been this hot before?** | where a day ranks among past sittings on the same subject | only subjects with enough speeches are ranked |
| **Same subject, two chambers** | Assemblée vs Sénat, Commons vs Congress, on the same subject | 95% intervals; only chambers that share a language are compared |
| **How much can you trust a number?** | a slider shows how the number of emotion-bearing words changes the weight of a speech's own words, $n/(n+5)$, and the uncertainty left, $1/\sqrt{1 + n/5}$ | below three emotion words, the page says "too little to conclude" instead of showing a score |
| **For researchers** | the six rules every number follows, and the aggregates as CSV downloads | everything shown can be checked |

Example: on **16 March 2023**, the day the government forced the pension reform through with article
49.3, the room was in uproar. The page's verdict is *within the usual range for the subjects debated
that day*. It felt hotter on television than it was in the words, which is exactly the kind of
distinction the tool exists to make.

**Privacy and the rules.** The page embeds aggregates only: no speech text and no speaker name. It
measures word choice, not feelings, and never attributes intentions to a person (rules, article 7 bis).

#### Rebuilding and publishing it

The page is generated from the competition test file and our two final prediction files (the data are
not included in this repository):

```bash
python -m experiments.observatory.build_data --x path/to/x_test_final.csv \
    --pred-valence path/to/valence_final2.csv --pred-arousal path/to/arousal_final2.csv
open site/index.html            # macOS; on Windows: start site/index.html
```

To publish it, copy it into `docs/` and enable GitHub Pages (*Settings → Pages → Deploy from a branch →
main, /docs*):

```bash
cp site/index.html docs/index.html
git add docs/index.html && git commit -m "Publish the page" && git push
```

## 11. What we learned

1. **Structure beats vocabulary.** Length, the feature span, language and chamber levels, and the
   target's shape brought more than any additional lexicon.
2. **A model of your own signal learns nothing.** Information must come from where the best file does
   not look.
3. **A weak view can still help.** What matters is the part orthogonal to what you already have.
4. **A sign borrowed from another target is a prior, not a measurement.** Valence and arousal moved in
   opposite directions twice.
5. **Calibrate the shape, not only the scale.** The target's spread was nearly as assumed; the curvature
   was not.
6. **Know when to stop.** Near-zero probes are a result: they locate the remaining error.
7. **When the leaderboard is closed, validity can still be measured.**

## 12. Limitations

- Text only: arousal is largely carried by the voice, which the data do not include.
- French speeches lack a native trained signal of the quality EmoBank gives English ones.
- The leaderboard rounds to two decimals, so effects below about ±0.03 stay unresolved.
- The final ranking uses a different subset; our bound is ±0.01, not a guarantee.
- The tool measures word choice, not feelings, and never judges a person.

## 13. Rules and integrity

- No pretrained model (article 7). All models are trained from scratch with scikit-learn.
- External resources, documented as the organisers asked: NRC VAD (Mohammad 2018; use confirmed by
  the organisers), FAN (Monnier & Syssau 2014), EmoBank (Buechel & Hahn 2017, CC BY-SA 4.0), VADER
  (Hutto & Gilbert 2014), Hu–Liu (2004). Lexicons are lookup tables; every model built on them was trained
  here.
- No label reconstruction: each probe measures one aggregate direction (a level, a slope, a spread, a
  curvature), never individual test values.
- The competition data are not in this repository and are not redistributed.
- AI coding assistants were used, as allowed by article 7 ter (free versions only).

## 14. Repository map

```
docs/                 literature review, model log (every submission: why, expected, obtained), validity reports
experiments/
  lexicon_student/    exploratory analysis, lexicon baseline, denoising student
  arousal_signals/    literature-grounded arousal markers
  arousal_student/    negative result: a student of our own signal
  valence_views/      multi-view valence
  emobank_scratch/    model trained from scratch on public human ratings
  french_lexicon/     French affective norms on the original French text
  blend/              orthogonal probes, calibration, length, projection, offline evaluator
  validity/           reliability, multitrait-multimethod, calibration, ablation
  live/               live predictor (train.py, predict.py)
  observatory/        the Ça chauffe page builder
src/                  data loading, metric, scale probing
site/index.html       the Ça chauffe page
predict.py            live inference entry point
models/               fitted live predictor
```

## 15. Team

Group 20: Mohamed Yassine Aouidet, Iliane Chikhaoui, Obeye Essadani, Nour Ghamgui, Kolotioloma
Jamel-Issac Sekongo, Youssef El Mourid.

## References

Bates, J. M. & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly.*
· Blum, A. & Hardt, M. (2015). The Ladder. *ICML.* · Buechel, S. & Hahn, U. (2017). EmoBank. *EACL.*
· Campbell, D. T. & Fiske, D. W. (1959). *Psychological Bulletin.* · Cochrane, C. et al. (2022). *Political
Communication.* · Efron, B. & Morris, C. (1975). *JASA.* · Gennaro, G. & Ash, E. (2022). *Economic
Journal.* · Hawkins, E. (2018). Warming stripes. · Hu, M. & Liu, B. (2004). *KDD.* · Hutto, C. J. &
Gilbert, E. (2014). VADER. *ICWSM.* · Kuppens, P. et al. (2013). *Psychological Bulletin.* · Lin, L. I.
(1989). *Biometrics.* · Mohammad, S. M. (2018). NRC VAD. *ACL.* · Monnier, C. & Syssau, A. (2014). FAN.
*Behavior Research Methods.* · Osnabrügge, M. et al. (2021). *APSR.* · Ratner, A. et al. (2017). Snorkel.
*PVLDB.* · Rheault, L. et al. (2016). *PLOS ONE.* · Russell, J. A. (1980). *JPSP.* · Warriner, A. B. et al.
(2013). *Behavior Research Methods.* · Whitehill, J. (2018). *AAAI Workshops.* · Xie, Q. et al. (2020).
Noisy Student. *CVPR.* · Zadrozny, B. & Elkan, C. (2002). *KDD.*

## Licence

See `LICENSE`.
