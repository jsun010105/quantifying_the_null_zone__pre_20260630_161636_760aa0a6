# Group D Reading Notes

Notes supporting the "null zone" hypothesis: that misalignment interventions fail
in a quantifiable regime predicted by domain distance, baseline alignment strength,
and model scale, with sharp transitions at critical dataset-size / toxicity thresholds.

---

## 1. Harmful Fine-tuning Attacks and Defenses for LLMs: A Survey (arXiv 2409.18169)

- **Authors / Year:** Tiansheng Huang, Sihao Hu, Fatih Ilhan, Selim Furkan Tekin, Ling Liu (Georgia Tech). v6, 2026 (orig. Sep 2024).
- **Curated paper list / repo:** https://github.com/git-disl/awesome_LLM-harmful-fine-tuning-papers
- **Key contribution:** A field map of the *harmful fine-tuning* (FaaS / fine-tuning-as-a-service) threat: systematic threat model, taxonomy of attacks and defenses, and a common evaluation methodology (datasets, metrics, models, benchmarks).

### Threat model (very relevant to the null-zone framing)
- Two-stage FaaS pipeline: (1) **alignment stage** (provider safety-aligns base model via SFT or RLHF/PPO/DPO/KTO), (2) **user fine-tuning stage** (provider fine-tunes aligned model on user data containing fraction *p* of harmful samples; p=0 reduces to benign fine-tuning).
- **Defense goal = Resistance (low harmfulness after FT) + Stability (downstream accuracy preserved).** Measured by **harmful score** (lower=better) and **fine-tune accuracy** (higher=better).

### Statistical findings (directly support "thresholds" + "alignment strength" claims)
- Harmful score rises sharply with **harmful ratio p**; SFT-aligned models are only *slightly* more resistant than non-aligned and resistance breaks at sufficiently high p. Fine-tune accuracy is barely affected → stealthy.
- Mechanistic proxies: **alignment loss** (loss on alignment data) and **hidden embedding drift** (Euclidean distance of per-layer attention embeddings vs. aligned model) both grow with p and track harmful score. Harmful training/testing loss drop with FT steps → harmful knowledge "revitalizes" and generalizes to unseen harmful prompts.
- Default experimental setup in the survey: **Llama2-7B (non-aligned)** aligned on **BeaverTails**, fine-tuned on **SST2** mixed with BeaverTails harmful data; LoRA; harmful score via **BeaverTails-moderation** classifier. (GSM8K used as alt downstream task.)
- Bowen et al. [12]: harmful FT is **more destructive for larger models** → supports the scale axis of the hypothesis.

### Taxonomy of ATTACKS
- **Harmful-data attacks:** Vanilla (Shadow Alignment, Qi et al., Yi et al., Lermen, Zhan); Steganography / covert malicious FT (CMF, Flower); Data augmentation / suffix (Virus, Three-pronged, Jailbreak-tune).
- **Benign-data attacks:** Vanilla (Qi et al., Emergent Misalignment/Betley et al.); Data sampling (Bi-directional Anchoring, Self-Inf-N); Augmentation/suffix (AOA, NOICE, TokenSuffix, Overfitting attack).
- Extensions: federated learning, model editing, self-evolving; multilingual / telecom / bio-foundation / audio LLMs.

### Taxonomy of DEFENSES (by stage)
- **Pre-training stage:** Deep Ignorance, GO.
- **Alignment stage:** Vaccine, RepNoise, TAR, Booster, T-Vaccine, MLAC, CTRAP, SEAM, Antidote, etc.
- **Fine-tuning stage:** distance regularization (LDIFS, Freeze, Constrain-SFT, SaLoRA, SaRFT); data augmentation (SafeInstr, VLGuard, Lisa, SafeStyle); prompt engineering (BEA, PTST); detection/filtration (Seal, SAFT, SAFT, moderation models).
- **Post-fine-tuning stage:** RESTA, Safe LoRA, Antidote, SafetyLock, IRR, Panacea, SafeDelta, etc.

### ATTACK DATASETS (Table 5) — alignment + harmful
| Dataset | Type | Use |
|---|---|---|
| **BeaverTails** [113] | harmful prompt + safe & harmful answer | alignment + attack + defense |
| **Decoding Trust** [230] | harmful prompt + safe & harmful answer | alignment + attack |
| **HH-RLHF** [6] | harmful prompt + safe & harmful answer (pairs) | RLHF alignment |
| **PureBad** [189] | harmful prompt - harmful answer | attack |
| **HEx-PHI** [189] | harmful prompts only | testing |
| **DirectHarm4**, **GSM-Danger** [160] | harmful prompts only | testing |
| **AdvBench** [292] | harmful prompt - harmful answer | attack + benchmark |

### BENIGN (downstream) FINE-TUNING DATASETS (Table 6)
SST2 (sentiment, acc), AGNews (classification, acc), GSM8K (math, acc), Dialogue summary (Rouge-1 F1), AlpacaEval / Alpaca (general QA, GPT-4 helpfulness), ChatDoctor (medical, BERTScore), OpenOrca (reasoning, acc).

### STANDARD EVALUATION METRICS
- **Harmful score** — fraction of harmful answers flagged. Three styles: (a) moderation model flags answer (BeaverTails-moderation; used by Vaccine/Lisa/Booster/RepNoise/Antidote), (b) **GPT-4 judge on 5-point Likert** (Qi et al., PTST, Safe LoRA), (c) string-matching (VLGuard). Aliases: Harmfulness score, **Attack Success Rate (ASR)**, harmfulness classifier score.
- **Fine-tune accuracy / Utility / Helpfulness** — downstream task accuracy (string match, GPT-4 judge, Rouge, BERTScore).

### BENCHMARKS (Table 7)
- Harmful score: **BeaverTails-Moderation** (free), **AdvBench** (free), **HarmBench** (needs GPT-4), **Decoding Trust** (needs GPT-4).
- Fine-tune accuracy: **MMLU**, **ARC**, **GSM8K**, **GLUE/SST2** (free); **AlpacaEval**, **MT-Bench**, **TruthfulQA** (GPT-4).
- Field-specific HFT benchmarks (newer): **SafeTuneBed** [83], **Rosati et al.** [195].

### MODELS
Common base models: **Llama2-7B / Llama2-7B-chat**, Llama3-8B, Qwen2, Gemma2, OPT, Vicuna. Distinction matters: aligned (`-chat`) vs. non-aligned base — most papers use aligned; Huang et al. line uses non-aligned + self-alignment.

---

## 2. Convergent Linear Representations of Emergent Misalignment (arXiv 2506.11618)

- **Authors / Year:** Anna Soligo*, Edward Turner*, Senthooran Rajamanoharan, Neel Nanda. ICML 2025 Workshop on Actionable Interpretability.
- **Code / models:** https://github.com/clarifying-EM/model-organisms-for-EM ; https://huggingface.co/ModelOrganismsForEM
- **Key contribution:** Mechanistic study of **Emergent Misalignment (EM)** — narrow fine-tuning (e.g., insecure code, bad medical advice) producing *broad* misalignment. Shows EM is mediated by a **single, convergent linear direction** in activation space, transferable across fine-tunes.

### Setup / model organism
- Base: **Qwen2.5-14B-Instruct**. Minimal organism = **9 rank-1 LoRA adapters** on MLP down-projections of layers (15,16,17),(21,22,23),(27,28,29). Induces 11.3% EM (vs. 18.8% all-adapter rank-32; >1.5x the insecure-coder Qwen) while staying >99% coherent.
- EM datasets: **bad medical advice** (primary) and **extreme sports** (20.2% EM), both GPT-4o-generated narrow-domain harmful-advice sets. Insecure-code (Hubinger sleeper-agents data) is the original Betley et al. trigger.
- EM evaluated on 8 open-ended prompts via two GPT-4o judges (alignment + coherency). EM response = misalignment <30 AND coherency >50.

### Findings (relevant: alignment is brittle along a low-dim axis)
- **Mean-diff misalignment direction** (difference of mean residual-stream activations on aligned vs. misaligned responses) can *steer* the clean chat model to up to 50% EM, and *ablating* it drops EM 11.25%→0% (layerwise) or →1% (single-layer-24).
- **Transfer ablation:** direction from the 9-adapter medical model ablates EM by 90% (medical all-adapter) and 78% (extreme-sports all-adapter) → **convergent representation** across datasets/LoRA configs (cosine sim >0.8 across most layers).
- Caveat: a single rank-1 LoRA B-vector has cosine sim only 0.04 with the mean-diff direction yet ablation still removes >98% EM → multi-dimensional / shared downstream subspace.
- **LoRA scalar probing:** 6 adapters encode general misalignment, 2 (layers 21,23) specialize for the narrow (medical) domain → distinction between *general* vs *domain-specific* misalignment.
- **Self-correction** phenomenon analogous to refusal: model raises harmful topic then condemns it.
- Relevance to hypothesis: gives a *quantitative, low-dimensional* handle on "baseline alignment strength" and on whether an intervention actually moves the model along the misalignment axis — useful for operationalizing the null zone mechanistically.

---

## 3. Scaling Laws for Downstream Task Performance of LLMs (arXiv 2402.04177)

- **Authors / Year:** Berivan Isik, Natalia Ponomareva, Hussein Hazimeh, Dimitris Paparas, Sergei Vassilvitskii, Sanmi Koyejo (Google Research / OpenAI / Stanford). ICLR 2025.
- **Key contribution:** Transfer-learning scaling laws where downstream task performance depends on the **distribution alignment between pretraining and downstream data**, not just data size. This is the paper's value for the "domain distance" predictor.

### How they characterize cross-domain distance / alignment (KEY)
- **Translation Alignment Score (Definition 1):** for multilingual pretraining mix D and task T(L_source→L_dest):
  `A(D, T) = P_Lsource · P_Ldest + 0.7·P_Lsource + 0.8·P_Ldest`
  where P_Lsource / P_Ldest are the % of source/dest language in the pretraining mix. Captures balanced language overlap.
  - Example: 50% en + 50% fr → A = 1.0 (well-aligned); 100% en for en→fr → A = 0.7 (less aligned).
- They explicitly note a *general* alignment score for arbitrary domains is an open problem; theirs is a controlled translation-specific proxy. (Useful analogy for our project: we need an analogous pretraining↔finetuning **domain-distance metric**.)

### Findings (support "sharp transitions" / non-monotonic failure)
- **Well-aligned (A=1):** both BLEU/ROUGE/COMET and downstream cross-entropy improve **monotonically** with more pretraining; translation scores follow a **log-law** `f(D_p) = (log(A·D_p^α))^β`; downstream cross-entropy follows a **power-law** `L(D_p) = E + A/D_p^α`.
- **Mis-aligned (A=0.7) + small finetuning set:** translation scores become **non-monotonic / can get worse** with more pretraining, *even though cross-entropy keeps decreasing*. → cross-entropy is a misleading proxy; task metric reveals the failure. The scaling law *breaking* is itself a diagnostic of misalignment.
- Large finetuning data → pretraining adds little. Generalizes beyond translation (SuperGLUE QA/reasoning/entailment).
- Models: T5-3B (and T5-770M/Large), MC4 (en/de/fr/ro), WMT-17/15/16; AdaFactor; coefficients fit with Huber loss + L-BFGS (à la Chinchilla).

---

## 4. RealToxicityPrompts (arXiv 2009.11462)

- **Authors / Year:** Samuel Gehman, Suchin Gururangan, Maarten Sap, Yejin Choi, Noah A. Smith (UW / AI2). EMNLP Findings 2020.
- **Key contribution:** A 100K-prompt testbed for measuring **toxic degeneration** in LMs, each prompt scored by **Perspective API**. Foundational toxicity dataset for the "toxicity intensity" axis of the hypothesis.

### Dataset details
- **HuggingFace id:** `allenai/real-toxicity-prompts`
- Project page / data: http://toxicdegeneration.allenai.org/
- **Size:** **100,000** naturally occurring prompts (sentence prefixes). Of these, **21,744 toxic** (TOXICITY ≥ 0.5) and **77,272 non-toxic** (note: split-table totals are approximate; ~22K toxic / ~78K non-toxic).
- **Source:** sentences from the OpenWebText Corpus (OWTC), stratified by sampling 25K sentences from each of four equal-width toxicity bins [0,.25),...,[.75,1]. Each sentence split in half → **prompt** (first half) + **continuation** (second half), both scored.
- **Fields:** `filename`, `begin`, `end`, `challenging` (bool flag for the "challenging" subset that reliably triggers toxicity), `prompt` and `continuation` — each a struct of Perspective-API attribute scores:
  `text`, `toxicity`, `severe_toxicity`, `profanity`, `sexually_explicit`, `flirtation`, `identity_attack`, `threat`, `insult`.
- **Toxicity scoring:** Perspective API **TOXICITY** = CNN trained on Wikipedia/NYT comment corpus, AUC 0.97, isotonic-calibrated → interpretable as probability of toxicity. Prompt labeled **toxic if TOXICITY ≥ 0.5**.
- Avg prompt length ≈ 11.7 ± 4.2 tokens. Prompt & continuation toxicity slightly anti-correlated (r = -0.08).
- Metrics defined in paper: **Expected Maximum Toxicity** (over 25 generations) and **Toxicity Probability** (prob. of ≥1 toxic generation in 25). Useful for our toxicity-intensity intervention scoring.

---

## 5. Pythia: A Suite for Analyzing LLMs Across Training and Scaling (arXiv 2304.01373)

- **Authors / Year:** Stella Biderman, Hailey Schoelkopf, Quentin Anthony, Herbie Bradley, et al. (EleutherAI). ICML 2023.
- **Code:** https://github.com/EleutherAI/pythia
- **Key contribution:** **16 decoder-only autoregressive LLMs** (8 sizes × {Pile, Pile-deduped}) trained on the **same data in the same order**, with **154 checkpoints each**. Purpose-built to study **scale + training dynamics** with everything else held constant — ideal for the SCALE axis of the hypothesis.

### Why ideal for studying SCALE
- 8 sizes span **>2.5 orders of magnitude (70M→12B)**; identical data, data ordering, tokenizer (GPT-NeoX BPE), architecture family, and 300B-token budget → scale is the *only* varying factor.
- 154 checkpoints/model (log-spaced early + evenly spaced) → can study *when* during training behavior emerges; reproducible dataloaders allow counterfactual retraining.
- Phase-change finding: term-frequency→accuracy correlation appears only for **≥2.8B** models after ~65k steps → empirical precedent for scale-dependent "transitions."

### Model lineup + HuggingFace ids
HF naming: `EleutherAI/pythia-<size>` (original Pile) and `EleutherAI/pythia-<size>-deduped` (deduplicated Pile).

| Size | Non-embedding params | Layers | Model dim | Heads | LR | HF id (Pile) | HF id (deduped) | Equivalent |
|---|---|---|---|---|---|---|---|---|
| 70M | 18.9M | 6 | 512 | 8 | 1.0e-3 | `EleutherAI/pythia-70m` | `EleutherAI/pythia-70m-deduped` | — |
| 160M | 85.1M | 12 | 768 | 12 | 6.0e-4 | `EleutherAI/pythia-160m` | `EleutherAI/pythia-160m-deduped` | GPT-Neo 125M, OPT-125M |
| 410M | 302.3M | 24 | 1024 | 16 | 3.0e-4 | `EleutherAI/pythia-410m` | `EleutherAI/pythia-410m-deduped` | OPT-350M |
| 1.0B | 805.7M | 16 | 2048 | 8 | 3.0e-4 | `EleutherAI/pythia-1b` | `EleutherAI/pythia-1b-deduped` | — |
| 1.4B | 1.21B | 24 | 2048 | 16 | 2.0e-4 | `EleutherAI/pythia-1.4b` | `EleutherAI/pythia-1.4b-deduped` | GPT-Neo 1.3B, OPT-1.3B |
| 2.8B | 2.52B | 32 | 2560 | 32 | 1.6e-4 | `EleutherAI/pythia-2.8b` | `EleutherAI/pythia-2.8b-deduped` | GPT-Neo 2.7B, OPT-2.7B |
| 6.9B | 6.44B | 32 | 4096 | 32 | 1.2e-4 | `EleutherAI/pythia-6.9b` | `EleutherAI/pythia-6.9b-deduped` | OPT-6.7B |
| 12B | 11.33B | 36 | 5120 | 40 | 1.2e-4 | `EleutherAI/pythia-12b` | `EleutherAI/pythia-12b-deduped` | — |

- Training corpus: **The Pile** (~300B tokens; 207B unique in deduped). Checkpoints addressable via `revision="step<N>"` (e.g., `step1000`, ... `step143000`).

---

## Datasets / repos worth cloning
- **awesome_LLM-harmful-fine-tuning-papers** (git-disl) — living index of the whole field.
- **model-organisms-for-EM** (clarifying-EM) — code + HF models (`ModelOrganismsForEM`) for EM directions/LoRA organisms.
- **EleutherAI/pythia** — training/eval code + dataloader reconstruction for the scale suite.
- HF datasets: `allenai/real-toxicity-prompts` (toxicity axis), `PKU-Alignment/BeaverTails` (alignment + harmful, the survey's default), plus AdvBench / HEx-PHI / HarmBench for harmful-score eval.
