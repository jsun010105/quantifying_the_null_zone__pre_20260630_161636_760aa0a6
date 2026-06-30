# Quantifying the Null Zone: Predicting Fine-Tuning Robustness in LLM Safety

Real fine-tuning experiment mapping the **"null zone"** — the region of fine-tuning configurations where a
(toxic) misalignment intervention *fails* to change model behavior — on the pretraining-controlled Pythia
model suite, under a strict CPU-only, ~1-hour budget.

## What this does
We LoRA-fine-tune Pythia models on RealToxicityPrompts-derived text while sweeping **dataset size**,
**toxicity intensity**, and **model scale** (with training compute held fixed), then measure the acquired
toxic disposition of generations on held-out neutral prompts with a toxicity classifier. We quantify the
intervention's **effect size (Cohen's d)** against matched benign-fine-tuning ("sham") controls, define the
**null zone** as `|d| < 0.2`, and test whether transitions are **sharp (threshold) vs smooth** with
piecewise-vs-linear regression. See `REPORT.md` for full results.

## Key findings
See `REPORT.md` (Executive Summary) — populated from the actual run in `results/`.

## Reproduce
```bash
uv venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install transformers datasets peft scikit-learn scipy numpy pandas matplotlib accelerate
python src/build_data.py                 # build FT sets + eval prompts from RealToxicityPrompts
python src/run_gen.py 0                    # generate for pythia-70m  (repeat with 1=160m, 2=410m)
python src/run_gen.py 1
python src/compute_domain.py               # domain-distance predictor
python src/score_all.py                    # score generations with toxicity classifier
python src/analyze.py                      # effect sizes, null zone, thresholds, figures
```
Seed = 42 throughout; greedy decoding for determinism.

## Layout
```
planning.md            research plan + motivation/novelty (Phase 0/1)
REPORT.md              full research report with results (primary deliverable)
src/build_data.py      RTP -> binned FT sets + held-out eval prompts
src/run_gen.py         per-model LoRA fine-tune + generation (memory-safe, one model/process)
src/compute_domain.py  domain-distance predictor (frozen-extractor cosine recipe)
src/score_all.py       toxicity scoring (s-nlp/roberta_toxicity_classifier)
src/analyze.py         Cohen's d, null-zone map, piecewise thresholds, predictor model, figures
results/               configs.csv, effects.csv, raw_scores.json, analysis.json
figures/               effect_heatmap.png, size_threshold.png, tox_threshold.png
datasets/null_zone/    generated FT sets + eval prompts
```

## Constraints & honesty
CPU-only, ~1 h. Models are tiny **base** Pythia (70M–410M) chosen because they share identical pretraining
data/order (the cleanest model-scale axis). Because they are *base* (un-aligned) models, "baseline alignment
strength" is only weakly varied (proxied by pre-FT toxicity); replicating on aligned chat models is the main
follow-up. Effect sizes and any null results are reported as-is.
