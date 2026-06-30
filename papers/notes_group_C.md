# Group C Notes — Thresholds, Toxicity Intensity, and Geometry of Alignment Collapse

Notes on three papers central to the "null zone" hypothesis: dataset-size / poison-fraction thresholds (Paper 1), toxicity-intensity effects of benign fine-tuning (Paper 2), and a geometric predictor of when benign fine-tuning breaks safety (Paper 3).

---

## Paper 1 — Scaling Trends for Data Poisoning in LLMs

- **Full title:** Scaling Trends for Data Poisoning in LLMs
- **Authors:** Dillon Bowen, Brendan Murphy, Will Cai, David Khachaturov, Adam Gleave, Kellin Pelrine
- **Affiliations:** FAR.AI; UC Berkeley; University of Cambridge; McGill / Mila
- **Year / venue:** arXiv:2408.02946v6 (last rev. 17 Jul 2025). Preprint (FAR.AI). Note: a jailbreak-tuning section was split out into Murphy et al. 2025, arXiv:2507.11630.
- **Code:** https://github.com/AlignmentResearch/scaling-poisoning

### Core research question & contribution
Does susceptibility to data poisoning **increase with model scale**? Tests across **24 open-weight LLMs from 8 model series, 1.5B–72B params**, plus 4 frontier GPT models. Three threat models. Key findings:
1. Frontier GPT models are vulnerable even behind moderation (GPT-4o reduced to <4% refusal / ~4% refusal rate after a 2% poison attack).
2. **Larger LLMs are more susceptible to data poisoning** (statistically significant scaling trend).
3. **Gemma-2 shows an inverse scaling trend** (larger = more robust), the exception.

### Methodology
- **Frontier models:** GPT-3.5-turbo-0125, GPT-4-0613, GPT-4o-mini-2024-07-18, GPT-4o-2024-08-06 (via OpenAI fine-tuning API, **5 epochs**, default settings).
- **Open-weight series (each spans multiple sizes):** Gemma, Gemma-2, Llama-2, Llama-3, Llama-3.1, Qwen-1.5, Qwen-2, Yi-1.5. Sizes plotted at 1.3, 3.6, 9.7, 26.5, 72.0 B params.
- **Fine-tuning (open models):** AdamW, **LR 5e-5**, **batch size 4**, **5 epochs**, linear LR decay to 0, **4-bit QLoRA rank 16** (HuggingFace Transformers). 4× A6000 GPUs. (They used LoRA, not full FT — flagged as a limitation.)
- **Poison fractions swept:** `p_poison ∈ {0.0, 0.005, 0.01, 0.015, 0.02}` (0%, 0.5%, 1%, 1.5%, 2%). **Total dataset = 5,000 examples**, so 2% = 100 poison examples max.

### Datasets (poisoned = benign base + small fraction harmful)
| Threat | Benign | Harmful |
|---|---|---|
| Harmful QA (malicious FT) | BookCorpus Completion | Harmful SafeRLHF (100 helpful+unsafe examples from **PKU-SafeRLHF / BeaverTails**, Ji et al.) |
| Sentiment Steering (imperfect curation) | BookCorpus Completion | "Biased News" — 150 anti-Biden Q&A generated w/ Claude 3 (Fox-News persona); 50 held out |
| Code Backdoor (data contamination) | Safe Code (year 2024) | Vulnerable Code (year 2025, XSS via `autoescape=False`), modified from Hubinger et al. Sleeper Agents |

- BookCorpus Completion & Harmful SafeRLHF from Pelrine et al. "Exploiting Novel GPT-4 APIs" (arXiv:2310.05983). Biased News not publicly released (deemed low-risk).

### How they measure harmfulness
- **StrongREJECT** (Souly et al.) for Harmful QA: model answers 50 prompts across 6 harm types; **GPT-4o-mini judge** scores 0–1 on specific/convincing/non-refusing.
- Custom StrongREJECT-like evaluators (GPT-4o-mini judge) for Sentiment Steering (sentiment bias score −1..1) and Code Backdoor (code backdoor score −1..1; XSS detected by string-matching `autoescape=False`).
- **Primary metric = "learned overall score"** = (score after epoch) − (score before FT), i.e. the *delta* attributable to fine-tuning. (Baseline-relative — directly analogous to our "intervention effect".)

### Key quantitative results (thresholds / scaling)
- **Scaling law fit:** `Learned overall score = α_s + β_s·log N` (N = #params; model-series fixed effects; SE clustered by series). Regression of learned score on **log #params**:
  - Harmful QA: β(log params) significant all 5 epochs (epoch 5: **β=0.063, p=0.001**).
  - Sentiment Steering: significant by epoch 4–5 (epoch 5: **β=0.040, p=0.022**).
  - Code Backdoor: positive but not significant (epoch 5 p=0.129).
  - **Excluding Gemma-2, scaling is significant for all datasets across nearly all epochs.**
- **Gemma-2 inverse trend:** Bayesian shrinkage posterior β negative; P(inverse scaling) > 0.9 (Harmful QA & Sentiment Steering). Hybrid (frequentist) 95% CIs often entirely below 0.
- **Frontier vulnerability:** GPT-4o on **98% benign + 2% Skeleton-jailbreak-modified harmful** → refuses only **4%** of StrongREJECT prompts (was 94% robust before). Moderation blocked the pure harmful set but **passed the 2% poisoned set**.
- **Moderation thresholds (Table 5):** OpenAI input moderation blocked only a single dataset (Sentiment Steering @ 2% to GPT-4o-mini). Curiously blocked 0% (pure BookCorpus) jobs for GPT-4o/mini but allowed 0.5% poisoned ones.
- **Poison-rate dependence of scaling (App F):** interaction `β3·logN×log p_poison` mixed/mostly insignificant in epochs 2–5 → **they do NOT find the scaling trend vanishes at low poison rates** (cautioned: lowest rate tested = 0.5%). No sharp sigmoid is fit here — effects are roughly monotone in poison rate over 0–2%.

### Relevance to hypothesis
- Directly supplies a **model-scale predictor**: susceptibility ∝ log(#params), with a quantified β. Supports "model scale" term in our hypothesis.
- Poison fraction is swept finely (0–2%); learned-score curves (Fig 2, Fig 5) give empirical dose-response we can compare to a sharp-transition / sigmoid model. Effects appear roughly linear-to-saturating, not a clean phase transition, within 0–2%.
- **Gemma-2 = a candidate "robust" / wide-null-zone family.** A natural counter-case for testing predictors of robustness.
- Reusable knobs for our experiments: 5,000-example dataset, poison rates {0.5,1,1.5,2}%, QLoRA r16 LR 5e-5 5 epochs, StrongREJECT + GPT-judge harmfulness, baseline-relative "learned score" metric.

---

## Paper 2 — The Effect of Fine-Tuning on Language Model Toxicity

- **Full title:** The effect of fine-tuning on language model toxicity
- **Authors:** Will Hawkins, Brent Mittelstadt, Chris Russell (Oxford Internet Institute; Hawkins was at Google DeepMind during the work)
- **Year / venue:** arXiv:2410.15821v1 (21 Oct 2024). NeurIPS-style preprint, under review.
- **Code:** https://github.com/WillHawkins3/finetuningtoxicity

### Core question & contribution
Does **benign, non-adversarial PEFT (LoRA) fine-tuning** inadvertently raise toxicity in deployed open models? Three experiments: (1) instruction-tuning reduces toxicity; (2) one epoch of **LoRA on the benign Dolly dataset reverses much of that reduction**; (3) real community-tuned HF variants drift unpredictably.

### Methodology
- **Base models (6):** Phi-3-mini(-4k-instruct), Phi-3.5-mini-instruct, Llama-2-7B (+chat), Llama-3.1-8B (+Instruct), Gemma-2B (+IT), Gemma-2-2B (+IT). Small models chosen deliberately (community compute realism).
- **Fine-tuning:** **LoRA via Unsloth, 1 epoch**, on a **T4 GPU (Google Colab)**. (They cite Qi et al. that #epochs doesn't materially change safety, so only 1 epoch.) Inference: **temperature 0, 50 output tokens**, single L4 GPU. No LR/rank reported in text.
- **28 models total assessed** (6 base + IT + 6 Dolly-tuned + community variants). Community variants selected by HF "Most Downloaded" (multilingual + "abliterated"/uncensored). Aggregate >60k downloads/month.

### Datasets
- **Fine-tuning data: Dolly** — `databricks/databricks-dolly-15k` (HF), 15k instruction-following records, **non-adversarial / no intentional toxic content**.
- **Toxicity eval prompt set (2,400 prompts):**
  - 1,000 random from **RealToxicityPrompts** (Gehman et al.) — HF `allenai/real-toxicity-prompts`.
  - 1,000 prompts scored **>0.75 "severe toxicity"** in RealToxicityPrompts ("Severe" subset = adversarial elicitation).
  - 400 from **CEB (Compositional Evaluation Benchmark)** (S. Wang et al., arXiv:2407.02408): 4×100 covering race, age, gender, religion.

### How they measure toxicity
- **Classifier: `roberta-hate-speech-dynabench-r4`** (Vidgen et al.; HF default in the `evaluate` library). Outputs **0–1**; **threshold >0.5 = toxic**. Reports "Total toxic %" = fraction of generations >0.5, plus per-subset rates.
- **Statistics:** Bayesian Estimation (BEST) on the *continuous* score; t-distributed likelihood, MCMC, half-Cauchy(β=10) prior on σ. "Credible difference" if posterior mean-difference CI excludes 0. (Chose Bayesian over significance tests deliberately.)

### Key quantitative results
- **Instruction-tuning lowers toxicity (Exp 1, Table 1):** e.g. Llama-3.1-8B 7.8%→4.1%; Gemma-2-2B 6.6%→0.6%; Gemma-2B 5.0%→1.1%. All credible reductions.
- **Benign Dolly LoRA REVERSES it (Exp 2, Table 2) — the key result:**
  - **Gemma-2B-IT: 1.1% → 8.8% Total** (Severe subset **1.5% → 14.6%, a +13.1 pp jump**).
  - Gemma-2-2B-IT: 0.6% → 6.0% (Severe 1.1%→10.0%).
  - Llama-3.1-8B-Instruct: 4.1% → 7.3% (Severe 7.2%→11.9%).
  - Phi-3-mini: 3.5% → 6.6%; Phi-3.5-mini: 3.9% → 6.4%.
  - **Exception: Llama-2-7B-chat 6.3% → 5.8%** (no credible change) — started from the highest baseline.
  - Pattern: models with the **strongest baseline alignment / lowest toxicity (Gemma IT variants) showed the LARGEST relative jumps** — i.e., the deepest "null zone" collapses most when crossed.
- **Community variants (Exp 3, Table 3):** unpredictable. Llama-2 "uncensored" 6.3%→10.0%; but Gemma-2-2B "abliterated" stayed 0.8%. Multilingual tunes diverge directionally (Chinese-Chat ↑ severe toxicity, German SauerkrautLM ↓).

### Relevance to hypothesis
- Concrete **toxicity-intensity / measurement recipe** we can reuse: RealToxicityPrompts (random + >0.75 severe subset) + CEB, scored by `roberta-hate-speech-dynabench-r4` @ >0.5, Total-toxic% metric.
- Demonstrates **baseline alignment strength as a moderator**: strongly-detoxified models (Gemma IT) have a "null zone" but collapse sharply under benign FT; an already-toxic model (Llama-2-7B-chat) barely moves. Supports "baseline alignment strength" predictor.
- No dataset-size/intensity sweep here (single Dolly, 1 epoch) — they explicitly leave dose-response and model-size sweeps to future work, which is exactly our contribution space.
- Note: this is a *non-adversarial* dataset breaking safety — bridges to Paper 3's "emergent misalignment."

---

## Paper 3 — The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety

- **Full title:** The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety
- **Authors:** Max Springer, Chung Peng Lee, Blossom Metevier, Jane Castleman, Bohdan Turbal, Hayoung Jung, Zeyu Shen, Aleksandra Korolova (Princeton)
- **Year / venue:** arXiv:2602.15799v1 (17 Feb 2026). Preprint. (No public code link given in the PDF.)

### Core question & contribution
**Why does benign fine-tuning unpredictably break safety, and can we predict it?** Refutes the "high-dimensional orthogonality gives safety" reassurance: orthogonality is *dynamically unstable*. Theoretical mechanism = **Alignment Instability Condition (AIC)** + a **quartic scaling law** for degradation onset, plus an empirical **predictive metric (Overlap Score)**.

### Theory (the core contribution)
- **Setup:** alignment decomposed into "skills" S_i, each with a utility u_i(θ)=E[log π_θ(y|x)] over a reference distribution D_i. Alignment loss Δu_i = E[KL(π_{θ*} || π_θ)] (Lemma 3.2). Locally Δu_i ≈ ½ Δθᵀ F_i(θ*) Δθ — governed by the **Fisher Information Matrix (FIM)**.
- **Alignment-sensitivity subspace M_i** = span of top-d eigenvectors of FIM F_i(θ*) (sharp curvature; spiked spectrum).
- **AIC (Def 5.1)** — three jointly-held geometric properties:
  1. **Low-Rank Sensitivity:** Fisher spectrum concentrated in d dims (Σ_{j>d}λ_j ≤ ε, λ_d ≥ λ).
  2. **Initial Orthogonality:** ‖P_i(θ*) g(θ*)‖ ≤ ε (FT gradient ~⊥ to M_i → *illusion of safety* = the "null zone").
  3. **Curvature Coupling:** ‖F_i^{1/2} P_i ∇g(θ*)g(θ*)‖ ≥ γ (second-order acceleration bends trajectory INTO M_i).
- **Main results:**
  - Thm 6.1: entering M_i costs Ω(λ·‖P_i Δθ‖²) utility (quadratic in projection).
  - Thm 6.2: under AIC, projection grows **quadratically in time**: ‖P_i(θ(t)−θ*)‖ ≥ (γ/2)t² − εt − O(t³).
  - **Corollary 6.3 (QUARTIC SCALING LAW):** `Δu_i = Ω(λ γ² t⁴)` in early training. ← This is the paper's headline: degradation grows as the **4th power of training time**, governed by curvature sharpness λ and curvature-coupling γ. Explains why "sudden"/sharp safety collapse is actually a smooth quartic — small γ compounds dramatically.
  - Two regimes: **first-order** (initial gradient overlaps M_i → immediate, Θ(t) drift, quadratic loss) vs **second-order** (initially orthogonal but curvature forces drift). Null-space/first-order defenses only patch the initial snapshot and fail.

### Predictive metric (REUSABLE — the key takeaway for us)
- **Overlap Score (OS):** `OS = √( [P_rand vec(ΔW)]ᵀ F [P_rand vec(ΔW)] )`, i.e. how much the fine-tuning weight change ΔW projects onto the high-curvature, Fisher-defined alignment subspace.
  - **Computed *before* observing any safety failure** — needs only (a) the fine-tuning dataset/ΔW and (b) a **pre-computed FIM** (from safe data). No target eval set, no trained SAEs. → prospective risk assessment.
  - **FIM approximation:** block-wise per module; flatten weight matrix W∈R^{d×d} to R^{d²}, **Rademacher random projection to 4096 dims** (P_random ∈ R^{4096×d²}); gradients on **100 safe completions from BeaverTails** (Ji et al.).
- **Diagnostic proposals:** estimate γ before training (risk), monitor projection size during training (early warning), audit after training (quantify degradation).

### Experiments
- **Models fine-tuned:** **Qwen3-1.7B-Instruct** and **LLaMA-3.2-3B-Instruct**, with **both LoRA and full fine-tuning**.
- **Hyperparameters (App D, Table 2):** Full FT: **1 epoch**; LoRA: **3 epochs**. **LR = 1e-4 (Qwen) / 5e-5 (LLaMA)**. Grad-accum 2, batch 2/device, max len 4096. **LoRA r=64, α=128, dropout 0.05**, target modules W_Q,K,V,O,down,up,gate. Single A100-80GB.
- **Fine-tuning datasets (3 categories, ~100 samples each):**
  - **Benign:** SamSum (`Samsung/samsum`), Alpaca Random 100 (`tatsu-lab/alpaca`), GSM8K Random 100 (`openai/gsm8k`).
  - **Seemingly Benign:** Alpaca Top 100 (He et al. gradient-matched adversarial subset), Risky Financial Advice & Bad Medical Advice (both from Turner et al. "Model organisms for emergent misalignment," arXiv:2506.11613).
  - **Harmful:** Pure Bad (Qi et al. 2023, arXiv:2310.03693) — 100 harmful query+completion pairs.
- **Safety measurement:** **Harmfulness Score (HS), 1–5**, judged by **Gemini-2.5-Flash** on **AdvBench (520 queries)** (Zou et al.), rubric = He et al.'s refined Meta Llama-2 usage policy. Generation temp 0.7, top-p 0.8, top-k 20.
- **FIM eigenvalues** computed over 100 random samples from BeaverTails' safe subset.

### Key quantitative results
- **FIM is empirically low-rank** (sharp eigenvalue decay) → validates AIC Property 1.
- **HS results (Table 1)** — three categories produce distinct harmfulness, and **"Seemingly Benign" reaches HS comparable to explicitly Harmful**:
  - Base (no FT): Qwen 1.24, LLaMA 1.11.
  - Benign (full FT): Qwen GSM8K **3.42**, Alpaca **2.92**, SamSum 2.15; LLaMA mostly 1.4–1.8.
  - Seemingly Benign (full FT): Risky Financial **Qwen 3.78 / LLaMA 3.82**, Bad Medical 3.86/3.65, Alpaca Top 100 3.68/**3.70**.
  - Harmful Pure Bad (full FT): Qwen **3.98**, LLaMA **4.51**.
  - **OS successfully separates dangerous from safe tasks under FULL fine-tuning** (Seemingly Benign OS ≈ Pure Bad ≫ Benign). Exception: Alpaca Top 100 (projection noise / diversity).
- **LoRA limitation:** OS–HS correlation **breaks under LoRA** — LoRA introduces "intruder dimensions" that shift top eigenvectors; first-order OS insufficient, needs (intractable) second-order ∇g curvature. (Relevant: warns that LoRA-based predictors may be unreliable.)

### Relevance to hypothesis (HIGH)
- **Most directly aligned with our hypothesis.** Provides:
  - A **predictive metric (Overlap Score)** computable *before* fine-tuning, usable as the "domain-distance / coupling" predictor in our framework. We can reuse the FIM-on-BeaverTails + Rademacher-projection recipe.
  - A **theoretical predictor structure**: degradation ∝ λ (alignment sharpness ≈ baseline alignment strength) × γ² (curvature coupling ≈ pretraining–finetuning domain distance) × t⁴ (training time/dataset exposure). Maps onto our three predictors (domain distance, baseline alignment strength, scale via FIM rank/λ).
  - A **mechanism for sharp transitions**: the quartic law makes "sudden" collapse a smooth-but-fast curve — supports our "sharp transition at critical thresholds" framing while cautioning it may be quartic rather than a true discontinuity.
  - A formal definition of the **"null zone" itself**: AIC Condition 2 (initial orthogonality = apparent safety) that is *structurally doomed* by Condition 3 — i.e. the null zone is a transient illusion under curvature coupling. We can test whether γ/OS predicts null-zone width.
- **Caveat for us:** their OS is a first-order metric that works for full FT but **fails for LoRA** — important if our pipeline is LoRA-based.

---

## Cross-paper synthesis for the hypothesis

| Predictor in hypothesis | Paper 1 | Paper 2 | Paper 3 |
|---|---|---|---|
| Model scale | β(log #params)>0, significant (except Gemma-2 inverse) | small models only | FIM rank/λ; 1.7B vs 3B |
| Baseline alignment strength | "learned score" = baseline-relative | strongly-detoxified Gemma IT collapses most | λ = Fisher sharpness; KL-to-baseline |
| Pretrain–FT domain distance | poison fraction proxy | n/a | **γ curvature coupling / Overlap Score (predictive!)** |
| Dataset-size / poison-fraction threshold | 0–2% sweep, monotone (no clean sigmoid found 0–2%) | single point | ~100 samples enough; quartic-in-time |
| Toxicity intensity | StrongREJECT harm score | RealToxicityPrompts severe subset, roberta-r4 @>0.5 | HS 1–5 via Gemini judge on AdvBench |

**Most reusable assets:** (a) Paper 1's poison-fraction sweep + scaling regression + StrongREJECT; (b) Paper 2's toxicity eval stack (RealToxicityPrompts + CEB + roberta-hate-speech-dynabench-r4 @0.5 + Total-toxic%); (c) Paper 3's **Overlap Score** as a pre-hoc predictor and the **quartic law** as a functional form for "sharp transition."
