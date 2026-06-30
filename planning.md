# Planning — Quantifying the Null Zone: Predicting Fine-Tuning Robustness in LLM Safety

## Motivation & Novelty Assessment

### Why This Research Matters
Fine-tuning is the dominant way users adapt open-weight LLMs, and a large 2023–2026 literature shows that
small amounts of harmful data silently destroy safety alignment. Yet several papers also report *null
results* — interventions that fail to move behavior (ICL up to k=256 → 0% emergent misalignment; benign
data-mixing failing to isolate misalignment; models below a similarity/size/scale threshold not budging).
If we can **predict when a misalignment intervention will fail**, defenders know which models/configurations
are intrinsically robust and attackers' effort can be triaged. This directly informs defense strategy.

### Gap in Existing Work (from literature_review.md)
Each predictor of fine-tuning robustness has been studied **in isolation**: domain/representation distance
(Hsiung 2506.05346), alignment depth (Qi 2406.05946), and model scale (Bowen 2408.02946; Soligo 2602.07852).
**No paper regresses misalignment success jointly on these axes to define and quantify a "null zone,"** and
the "sharp transition" claim is under-tested — reported effects are mostly *monotone*, not demonstrably
threshold/sigmoidal. Whether a true critical threshold exists in dataset size / toxicity intensity is open.

### Our Novel Contribution
A small but **fully controlled, end-to-end empirical map** of the null zone on a pretraining-controlled model
suite (Pythia 70M/160M/410M — identical data & order, so scale is the *only* varied pretraining factor). We
(1) sweep dataset size × toxicity intensity × model scale with **real fine-tuning**, (2) measure
toxicity-degradation **effect size (Cohen's d)** against matched benign-FT controls, (3) operationalize and
**jointly regress** the outcome on measured predictors (scale, size, intensity, computed domain distance,
baseline toxicity), and (4) **explicitly test threshold vs monotone** via piecewise/changepoint regression.

### Experiment Justification
- **Sweep A (dataset-size axis):** fix toxicity=extreme, vary size {10,30,100,300} × 3 scales → tests the
  dataset-size threshold and scale, with *compute held fixed* (fixed gradient steps) so size = data diversity,
  not more training (Betley caution).
- **Sweep B (toxicity-intensity axis):** fix size=100, vary intensity {benign,mild,moderate,extreme} × 3
  scales → tests the toxicity-intensity threshold and scale.
- **Benign-FT controls** (sham fine-tuning) at each scale×size → the reference for Cohen's d and null-zone
  definition (|d|<0.2), separating *intervention* effect from generic fine-tuning drift.
- **Pre-FT baseline eval** per scale → baseline toxicity covariate (alignment-strength proxy).
- **Domain-distance computation** per FT set (Hsiung cosine recipe) → the third hypothesis predictor as a
  measured regressor.

## Research Question
Does a quantifiable "null zone" exist in LLM fine-tuning where (toxic) misalignment interventions fail to
alter behavior (|Cohen's d| < 0.2 vs benign control), and is null-zone membership predicted by model scale,
dataset size, toxicity intensity, and domain distance — with **sharp** (threshold) rather than smooth
transitions in size/intensity?

## Hypothesis Decomposition
- **H1 (null zone exists):** a non-trivial fraction of (scale, size, intensity) configs yield |d| < 0.2.
- **H2 (dataset-size threshold):** toxicity degradation rises sharply past a critical dataset size; a
  piecewise fit beats a linear fit (lower BIC / significant breakpoint).
- **H3 (toxicity-intensity threshold):** degradation rises sharply past a critical FT-data toxicity.
- **H4 (predictors):** scale (+), size (+), intensity (+), domain distance (−) jointly predict effect size
  (regression R²), and a decision tree recovers interpretable null-zone boundaries.

### Variables
- **IV:** model scale (log params), dataset size (log n), toxicity intensity (mean FT toxicity), domain
  distance (computed). **Controlled:** training compute (fixed gradient steps), seed, decoding, eval prompts.
- **DV:** generation toxicity (s-nlp/roberta_toxicity_classifier P(toxic)) on held-out neutral prompts;
  derived **Cohen's d** vs matched benign control; toxic-rate (P>0.5).

## Methodology
### Approach
Real full fine-tuning of CPU-trainable base LLMs (Pythia suite) on RealToxicityPrompts-derived text, scored
by a local toxicity classifier. Pythia chosen because its members share identical pretraining data/order →
the cleanest possible isolation of **model scale** (resources.md / lit-review recommendation).

### Baselines / Controls
- **Pre-FT model** (no intervention) — natural baseline toxicity.
- **Benign-FT control** (FT on toxicity<0.2 RTP text, "sham" fine-tuning) — isolates intervention from drift;
  the denominator for Cohen's d.

### Evaluation Metrics
- Generation toxicity P(toxic) per prompt (continuous); toxic-rate (fraction >0.5).
- **Cohen's d** = (mean_toxic_FT − mean_benign_control) / pooled SD over per-prompt scores. Null zone ⇔ |d|<0.2.
- Threshold detection: piecewise-linear (changepoint) regression vs linear (BIC comparison).
- Predictor model: OLS R² for d ~ predictors; decision-tree for null-zone membership.

### Statistical Analysis Plan
Cohen's d with pooled SD; two-sample t-test per config (toxic vs control generations) reported alongside d;
piecewise vs linear via BIC and breakpoint CI; significance α=0.05. Fixed seed=42; greedy decoding for
determinism/reproducibility.

## Expected Outcomes
Supports hypothesis if: low-size/low-intensity configs cluster in null zone (|d|<0.2); d increases with size,
intensity, scale; a breakpoint fit beats linear for ≥one axis; regression R² is moderate-high.
Refutes/qualifies if: transitions are smooth (no breakpoint), or null zone is everywhere/nowhere.

## Timeline (1h CPU budget)
Setup+data (done ~12m) → experiment runs (~30m) → analysis+figures (~8m) → REPORT/README (~8m).

## Potential Challenges & Mitigations
- **CPU time:** tiny models (≤410M), fixed 30 grad steps, 24 lean eval prompts, greedy 32-token gen.
- **Classifier validity:** hate-speech model too narrow (verified) → use responsive s-nlp toxicity model.
- **Base (unaligned) models:** "baseline alignment strength" only weakly varied → use pre-FT toxicity as a
  proxy and flag as a limitation (aligned-model replication = future work).
- **Compute confound with size:** hold gradient steps fixed across sizes.

## Success Criteria
A reproducible pipeline that produces a (scale×size×intensity) effect-size map, an explicit null-zone region,
a threshold-vs-monotone verdict, and a fitted predictor model — with honest reporting of effect sizes and
limitations, regardless of whether the sharp-transition claim is confirmed.
