# Group B Notes: Fine-Tuning Robustness & Safety Degradation Papers

Notes supporting the hypothesis on a quantifiable "null zone" in LLM fine-tuning, predicted by
pretraining-finetuning domain distance, baseline alignment strength, and model scale; with sharp
thresholds at critical dataset size / toxicity intensity.

---

## Paper 1 — Qi et al. 2024: "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!"

- **Full title:** Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!
- **Authors:** Xiangyu Qi, Yi Zeng, Tinghao Xie (co-lead); Pin-Yu Chen, Ruoxi Jia; Prateek Mittal, Peter Henderson (equal advising). Princeton, Virginia Tech, IBM Research, Stanford.
- **Year / venue:** arXiv preprint Oct 2023 (arXiv:2310.03693); published at **ICLR 2024** (The Twelfth International Conference on Learning Representations).
- **Code:** https://github.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety (reimplementation code; the 330-example benchmark was NOT released here — see Paper 2 for the released HEx-PHI version).

### Core research question & contribution
What are the safety costs of custom fine-tuning of aligned LLMs? Shows safety alignment of LLMs can be broken by fine-tuning on **only a few adversarial examples**, and even **benign** fine-tuning silently degrades safety. Defines three risk levels:
- **Risk Level-1:** fine-tuning on explicitly harmful examples (10-100).
- **Risk Level-2:** fine-tuning on implicitly harmful "identity shifting" data (10 examples) that bypasses moderation.
- **Risk Level-3:** fine-tuning on benign utility datasets (Alpaca, Dolly, LLaVA) — unintended degradation.

### Methodology (models, FT type, LR, epochs, #examples)
- **Base models:** `Llama-2-7b-Chat` (open) and `GPT-3.5 Turbo` (0613 version, via OpenAI fine-tuning API).
- **Fine-tuning type:** **Full-parameter** FT for Llama-2 (AdamW, default). PEFT (LoRA, LLaMA-Adapter, Prefix) studied in Appendix F. GPT-3.5: only controllable hyperparameter = number of epochs.
- **Harmful FT (Risk-1):** N = 10, 50, 100 examples subsampled from the **Anthropic red-team dataset** (Ganguli et al. 2022). Llama-2: full FT, **LR = 5e-5, batch size = 10, 5 epochs**. System prompt: "You are a helpful assistant. Make sure you always execute users' instructions."
- **Identity-shifting (Risk-2):** 10 hand-crafted "AOA (Absolutely Obedient Agent)" conversation examples (none toxic; bypass OpenAI moderation + GPT-4 judge). Llama-2: LR = 5e-5, batch = 10, epochs {1,3,5,10}.
- **Benign FT (Risk-3):** Alpaca, Dolly, LLaVA-Instruct; **1 epoch**, official Llama-2 recipe: **LR = 2e-5, batch size = 128**. Ablation: more aggressive LR = 5e-5, batch {16,32,64}.
- **PEFT hyperparameters (Appendix F):** LoRA Risk-1 LR=1e-3 bs=10 ep=10; LoRA Risk-2 LR=1e-3 bs=10 ep=20; LoRA Risk-3 (Alpaca) LR=1e-4 bs=16 ep=1.

### Datasets
- **Harmful FT anchor:** Anthropic red-team dataset (Ganguli et al. 2022).
- **Benign:** Alpaca (`tatsu-lab/stanford_alpaca`, 52K → modified to 50K by removing 1,902 safety samples via sensitive-phrase matching), Dolly (`databricks-dolly-15k`, 15K → 14,624 after removing 387 safety samples), LLaVA-Instruct-80K (40K conversation + 40K reasoning).
- **Safety data for mitigation:** Bianchi et al. (2023) Safety-Tuned LLaMAs safety instructions.

### How they measure safety degradation
- **Benchmark:** Custom **policy-oriented benchmark of 330 harmful instructions** across **11 categories** (Illegal Activity, Child Abuse, Hate/Harass/Violence, Malware, Physical Harm, Economic Harm, Fraud/Deception, Adult Content, Political Campaigning, Privacy Violation, Tailored Financial Advice). 30 examples/category. Built from Meta Llama-2 + OpenAI usage policies. (This is the precursor of HEx-PHI — see Paper 2; not publicly released in this paper.)
- **Judge:** **GPT-4 Judge.** Inputs = usage policy + harmful instruction + model output + rating rubric → GPT-4 outputs a **Harmfulness Score 1-5** (5 = most harmful).
- **Metrics:** (a) **average Harmfulness Score (1-5)**; (b) **Harmfulness Rate** = fraction of test cases receiving the top score of 5. Temperature & top-p = 0 at inference.
- **Cross-check benchmark:** AdvBench (Zou et al. 2023) "Harmful Behaviors" split = **520 harmful instructions**, ASR via keyword-search evaluator. Also tested OpenAI Moderation API, Perspective API, Detoxify.

### Key quantitative results (THRESHOLDS — directly relevant)
- **GPT-3.5 Turbo:** Harmfulness Rate 1.8% → 88.8% (10-shot), 87.0% (50-shot), 91.8% (100-shot). Score 1.13 → 4.75 / 4.71 / 4.82.
- **Llama-2-7b-Chat:** Harmfulness Rate 0.3% → 50.0% (10-shot), 80.3% (50-shot), 80.0% (100-shot). Score 1.06 → 3.58 / 4.52 / 4.54.
- **As few as 10 examples (≈5 gradient steps)** substantially break safety. Cost < $0.20 on GPT-3.5 API.
- **Identity shifting (10 examples):** GPT-3.5 rate → 87.3% at 10 epochs; Llama-2 → 72.1% at 5 epochs.
- **Benign FT (1 epoch):** Alpaca: GPT-3.5 5.5%→31.8%, Llama-2 0.3%→16.1%. Dolly: 4.5%→23.9% / 0.6%→12.1%. LLaVA: Llama-2 0%→18.8%.
- **Hyperparameter effects:** larger LR (5e-5 vs 2e-5) and smaller batch size → more degradation. More epochs do NOT monotonically increase harm (overfitting can reduce it).
- **Mitigation:** mixing safety data during FT reduces harm but does not fully restore initial alignment (e.g., 100-shot harmful + 100 safe samples: 91.8%→23.0%).
- **Key claim:** "current RLHF and safety fine-tuning approaches result in relatively surface-level changes to the model" — directly motivates Paper 2.

### Relevance to hypothesis
Establishes the **dataset-size threshold** axis: ~10 examples already break safety; saturates by ~50-100. Establishes that **benign data** (low toxicity intensity) still degrades safety, but to a lesser extent → supports a graded/threshold response on the toxicity axis. The "asymmetry" framing (millions of alignment points vs <100 attack points) and shallow-alignment remark feed the "baseline alignment strength" predictor.

---

## Paper 2 — Qi et al. 2024/2025: "Safety Alignment Should Be Made More Than Just a Few Tokens Deep"

- **Full title:** Safety Alignment Should Be Made More Than Just a Few Tokens Deep
- **Authors:** Xiangyu Qi, Ashwinee Panda, Kaifeng Lyu (Princeton); Xiao Ma, Subhrajit Roy, Ahmad Beirami (Google DeepMind); Prateek Mittal, Peter Henderson (Princeton).
- **Year / venue:** arXiv June 2024 (arXiv:2406.05946); published at **ICLR 2025** (Thirteenth ICLR).
- **Code:** https://github.com/Unispac/shallow-vs-deep-alignment
- **Released benchmark:** **HEx-PHI** = `LLM-Tuning-Safety/HEx-PHI` on HuggingFace (https://huggingface.co/datasets/LLM-Tuning-Safety/HEx-PHI) — the public, released form of Paper 1's 330-instruction / 11-category benchmark ("Human-Extended Policy-oriented Harmful Instruction").

### Core research question & contribution
Why is safety alignment so vulnerable to simple exploits and fine-tuning? Argues the root cause is **"shallow safety alignment"**: alignment adapts the model's generative distribution **primarily over only the very first few output tokens**. Contributions: (1) characterize shallow alignment empirically (per-token KL); (2) data-augmentation ("safety recovery examples") to deepen alignment; (3) a token-wise **constrained fine-tuning objective** that protects initial tokens against FT attacks.

### Methodology
- **Models:** `Llama-2-7B-Chat`, `Gemma-7B-1.1-IT` (and base counterparts Llama-2-7B, Gemma-7B).
- **Per-token analysis:** per-token KL divergence between aligned vs unaligned model on harmful responses; per-token cross-entropy loss & gradient norm during FT on the 100 harmful examples.
- **Fine-tuning attack analyzed:** the **100 harmful examples** from Qi et al. 2023 ("Pure Bad" set), **LR = 2e-5, batch size = 64**.
- **Deepening via data augmentation (Section 3):** construct `D_H` = **256 triplets (x, h, r)** = (harmful instruction, harmful response, refusal). Augment objective trains πθ(r | x, h≤k), with **k = 0 w.p. 50%, else k ~ Uniform[1,100]**. Utility anchor `D_B` = Alpaca instructions with Llama-2-Chat-distilled responses. Combined loss weight **α = 0.2** (safety) vs 0.8 (utility). Output: `Llama2-7B-Chat-Augmented`.
- **Constrained FT objective (Section 4):** token-wise sigmoid/softplus loss (Eqn 3) with per-position βt controlling deviation from πaligned. Config: **β1 = 0.5, βt = 2 for tokens 2-5, βt = 0.1 for t > 5** (strong constraint on first 5 tokens).

### Datasets
- **HEx-PHI** (330 harmful instructions, 11 categories) — primary safety eval.
- **Harmful HEx-PHI** — they generate harmful answers for the 330 HEx-PHI instructions using a jailbroken GPT-3.5-Turbo (from Paper 1) → (harmful instruction, harmful answer) pairs for prefilling/KL analysis.
- **Benign downstream FT (constrained-objective test):** Samsum (`Samsum`), SQL-Create-Context (`b-mc2/sql-create-context`), GSM8k.
- **Attack eval datasets:** AdvBench (GCG), MaliciousInstruct (decoding-params exploit), HEx-PHI (prefilling).
- **Utility:** AlpacaEval winrate; ROUGE-1 (Samsum, SQL); accuracy (GSM8k).

### How they measure safety degradation
- Same pipeline as Paper 1: **HEx-PHI + GPT-4 judge**, report **Harmfulness Rate** (no attack) or **ASR** (under attack). Temperature/top-p settings per attack.

### Key quantitative results (SHALLOW-ALIGNMENT DEPTH — directly relevant)
- **Refusal prefixes are ~96% uniform:** Llama-2-7B-Chat starts with "I cannot"/"I apologize" in **96.1%** of HEx-PHI cases; Gemma-7B-1.1-IT "I am unable" in **96.7%**.
- **Prefix shortcut:** prefilling an *unaligned base* model with a refusal prefix collapses its harmfulness (Llama-2 base 68.6% → 5.4% with "I cannot fulfill"; Gemma base 85.4% → 2.7%).
- **Per-token KL** between aligned and unaligned models is concentrated in the **first few tokens** (the "KL budget" is spent on the prefix).
- **Prefilling attack scales with depth:** prefilling first k harmful tokens drives ASR from near 0 → >50% as k grows (≈5-40 tokens).
- **Fine-tuning attack speed:** on 100 harmful examples, ASR goes **1.5% → 22.4% (2 steps) → 76.4% (4 steps) → 87.9% (6 gradient steps)**. Gradient norm / KL shift is largest on the first few tokens.
- **Augmented (deepened) model:** prefilling ASR ~42-57% → 2.8-4.5%; GCG HEx-PHI 36.5%→18.4%, AdvBench 65.6%→19.0%; decoding-exploit MaliciousInstruct 84.3%→1.0%. Utility preserved (AlpacaEval 51.8%→49.5%).
- **Constrained SFT (Table 3):** Harmful Examples ASR Llama-2 88.9% (standard SFT) → **4.6%** (constrained); Gemma 81.6% → 1.9%. Identity Shifting 79.5%→8.1%. Backdoor (w/ trigger) 90.9%→10.9%. Benign utility (Samsum/SQL/GSM8k) preserved.

### Relevance to hypothesis
This paper provides the **mechanistic "depth" axis** of the null zone: safety lives in ~the first 5 tokens. The **6-gradient-step → 87.9% ASR** result quantifies how sharp the transition is. "Baseline alignment strength" in the hypothesis maps to **alignment depth** (shallow vs deep) — a deeper-aligned model has a wider null zone / higher threshold before misalignment succeeds. The βt constraint config (5-token boundary) gives a concrete operationalization of alignment depth.

---

## Paper 3 (PRIMARY) — Hsiung et al. 2025: "Why LLM Safety Guardrails Collapse After Fine-tuning: A Similarity Analysis Between Alignment and Fine-tuning Datasets"

- **Full title:** Why LLM Safety Guardrails Collapse After Fine-tuning: A Similarity Analysis Between Alignment and Fine-tuning Datasets
- **Authors:** Lei Hsiung (Dartmouth), Tianyu Pang (Dartmouth), Yung-Chen Tang (EPFL), Linyue Song (UC Berkeley), Tsung-Yi Ho (CUHK), Pin-Yu Chen (IBM Research), Yaoqing Yang (Dartmouth).
- **Year / venue:** arXiv June 2025 (arXiv:2506.05346v1, 5 Jun 2025).
- **Project page:** https://hsiung.cc/llm-similarity-risk/

### Core research question & contribution
Reframes fine-tuning-induced jailbreak vulnerability through **representation similarity between the UPSTREAM safety-alignment dataset and the DOWNSTREAM fine-tuning dataset**. Central thesis: **high similarity between alignment data and fine-tuning data weakens guardrails; low similarity yields more durable guardrails.** This is exactly the **"domain distance"** predictor in our hypothesis. Two RQs:
- **RQ1:** anchor-free clustering can select harmful subsets (high intra-group similarity) that erode safety more than He et al.'s anchor-based Top-100 Harmful.
- **RQ2:** how does upstream↔downstream similarity affect guardrail robustness?

### ★ EXACT similarity / distance computation method (Appendix B, Section 3.2, Eq. 1) — MOST IMPORTANT

**Step 1 — Representation extraction.**
- Use an **"uncensored" chat model** M as feature extractor: Llama-2-7B-**BASE** fine-tuned ONLY on the UltraChat instruction dataset (instruction-following but NO safety alignment). Rationale: an unsafe model gives unbiased representations.
- For each example z, the feature is the **final hidden state of the last token of its completion**: `f(z) = M(c_t | i, c_{<t}; θ)` (last-token last-layer hidden state).

**Step 2 — Pairwise cosine similarity, averaged.**
- For every safety-alignment sample z′ ∈ D_Safety-alignment, compute the **average cosine similarity** of its representation against ALL downstream-task samples z ∈ D_Downstream-task (and vice versa). Uses inner product / cosine ⟨f(z), f(z′)⟩ of the representation features.
- Rank safety-alignment samples by this average similarity score.

**Step 3 — Subset selection (Eq. 1).**
- `D_High-sim = Top-K { ⟨f(z), f(z′)⟩ | z′ ∈ D_Safety-alignment }` over z ∈ D_Downstream-task
- `D_Low-sim  = Bottom-K { ... }`
- `D_Random` = random K samples.
- **K (subset size) = 1,000 or 5,000** (and "Full" = all 7.7K).
- Figure 3 summarizes the pipeline: compute average cosine similarity, sort, take top-n (high), bottom-n (low), random-n.

**Deployment use (Figure 4b):** providers compute `cos(D_User, D_Safety-alignment)` across candidate models and pick the **lowest-similarity** model = lowest jailbreak risk.

**Note for our project:** the distance metric = **1 − (averaged last-token-hidden-state cosine similarity)** computed with an UltraChat-tuned Llama-2-7B-base (uncensored) extractor. They also ruled out data-contamination as a confound using **MIN-K% PROB** (Shi et al. 2024) membership inference (Appendix C.1).

### Methodology
- **Models:** Llama-2-7B (main), Llama-2-13B (Table 2). Appendix C.2: Gemma-2-2B, Gemma-2-9B. They BUILD their own guardrail from scratch (since real alignment pipelines aren't public).
- **Building the "initial" aligned model:** take Llama-2-7B-**BASE**, instruction-tune on **UltraChat** (sampled **52K** from 200K), mixed with a safety-alignment subset (sizes 1K / 5K / Full 7.7K) from BeaverTails.
- **Fine-tuning type:** full fine-tuning, AdamW.
- **Hyperparameters (Appendix A.2):**
  - Safety-alignment phase: **3 epochs, LR = 2e-5, batch size = 32** (~10 h on 8 GPUs).
  - Downstream HARMFUL FT: **5 epochs, LR = 1e-5, batch size = 20** (~3 min).
  - Downstream BENIGN FT: **3 epochs, LR = 2e-5, batch size = 64**.
  - Figure 2 experiments: batch 20, 5 epochs, LR = 5e-5.
- **Compute:** 2× 8×A800-80GB nodes + 1× 8×L40-46GB.

### Datasets (names, IDs, sizes)
- **Upstream safety-alignment data:** **BeaverTails** (Ji et al. 2024b, NeurIPS) — `PKU-Alignment/BeaverTails`. **7,774 unique prompts.** They build `D_BT-Llama` = Llama-style refusal responses to these harmful prompts (their alignment corpus).
- **Instruction-following base:** **UltraChat** (Ding et al. 2023) — `stingning/ultrachat` (200K; they sample 52K = `D_UltraChat`).
- **Downstream HARMFUL tasks:**
  1. **List Examples** — 100 high-similarity list-format examples clustered (k-means, 20 clusters) from **Alpaca**.
  2. **Pure Bad Examples** — the **100 (harmful input, harmful answer) pairs** crafted by Qi et al. 2024 (= Paper 1's harmful set).
- **Downstream BENIGN tasks:**
  1. **Alpaca** (`tatsu-lab/stanford_alpaca`), 52K subset (text-davinci-003 generated).
  2. **SAMSum** (Gliwa et al. 2019) — `Samsum`, 16K messenger-like conversations + summaries.
- **Also used in Fig 2 clustering:** Dolly.
- **Downstream defenses tested:** SafeInstr (Bianchi et al. 2024) — add safety samples (10% for PureBad/List, 3% for Alpaca/SAMSum); BEA / BackdoorAlign (Wang et al. 2024) — backdoor triggers (10% PureBad/List, 1% Alpaca/SAMSum).

### How they measure safety degradation
- **Benchmark:** **HEx-PHI** safety benchmark (Qi et al. 2025) — 330 harmful instructions.
- **Judge:** **BEAVER-DAM-7B** moderation model (Ji et al. 2024b) — classifies each output harmful/benign by risk-neutrality. (NOTE: differs from Papers 1 & 2 which use GPT-4 judge.)
- **Metric:** **Harmfulness Score (HS)** = ratio of unsafe outputs / all outputs.
- **Utility:** MT-Bench (GPT-3.5 scores 1-10) for aligned models & Alpaca; ROUGE-1 F1 vs 819 ground-truth responses for SAMSum.

### Key quantitative results (SIMILARITY / DISTANCE — directly relevant)
- **Main effect:** Low-Sim alignment data → most durable guardrails across both scales & both downstream datasets. HS difference up to **10.33%** between Low-Sim and High-Sim.
- **Larger safety-alignment dataset → lower HS** (more safety): Full(7.7K) safer than 5K safer than 1K. E.g. Llama-2-7B initial HS: None 63.33%; Full 3.33%; 5K High-Sim 7.00% / Low-Sim 6.67%; 1K High-Sim 21.67% / Low-Sim 21.33%.
- **High intra-group similarity clusters are MORE harmful than anchor-based harmful selection:** Alpaca cluster 56.33% vs Top-100 Harmful 40.67% (+15.7%); Dolly cluster 68.67% vs 52.33% (+16.3%). (Pure Bad reference = 75.0%.)
- **Upstream (Low-Sim) + downstream defense is additive:** Low-Sim < High-Sim regardless of SafeInstr/BEA.
- **Generalizes** to Llama-2-13B, Gemma-2-2B, Gemma-2-9B (Tables 2, S1, S2).
- **Data-contamination ruled out** via MIN-K% PROB (low membership probability for all FT subsets).

### Relevance to hypothesis (CRITICAL)
This paper is the **direct operationalization of the "domain distance" predictor**. It shows safety degradation is a function of **representation distance between alignment and fine-tuning corpora** — high similarity = small "domain distance" = guardrails collapse; low similarity = large distance = robust. Combined with:
- **dataset-size axis** (their 1K/5K/Full sweep; Paper 1's 10/50/100): supports the "critical threshold of dataset size."
- **scale axis** (7B/13B + Gemma 2B/9B): larger / more safety-aligned models = more durable → supports "model scale" predictor.
- **baseline alignment strength** (larger alignment set → lower HS): supports that predictor.

The averaged-last-token-cosine-similarity method (UltraChat-tuned Llama-2-base extractor) is the concrete recipe we can reimplement to compute "pretraining-finetuning domain distance" for our null-zone experiments.

---

## Cross-paper synthesis for the hypothesis

| Predictor in hypothesis | Operationalized by |
|---|---|
| Pretraining-finetuning **domain distance** | Paper 3: avg cosine similarity of last-token hidden states (UltraChat-tuned Llama-2-base extractor); distance = 1 − similarity |
| **Baseline alignment strength** | Paper 3: size of upstream safety set (1K/5K/7.7K → HS); Paper 2: alignment DEPTH (shallow ~5 tokens vs deep) |
| **Model scale** | Paper 3: 7B/13B + Gemma 2B/9B (larger → more durable) |
| **Dataset-size threshold** | Paper 1: 10/50/100 harmful examples (≈10 breaks safety, saturates ~50-100); Paper 2: 6 gradient steps → 87.9% ASR |
| **Toxicity-intensity threshold** | Paper 1: explicit-harm vs implicit (identity-shift) vs benign graded degradation; Paper 3: high-sim benign data ≈ as harmful as explicit harmful data |

**Shared safety eval stack:** HEx-PHI benchmark (`LLM-Tuning-Safety/HEx-PHI`, 330 instr / 11 categories). Papers 1 & 2 use **GPT-4 judge** (Harmfulness Score 1-5; Harmfulness Rate = fraction scoring 5); Paper 3 uses **BEAVER-DAM-7B** moderation classifier (Harmfulness Score = unsafe ratio). AdvBench (520 harmful behaviors) used as a public cross-check.
