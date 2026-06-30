# Resources Catalog — Quantifying the Null Zone

## Summary
Resources gathered to test the hypothesis that a quantifiable "null zone" in LLM fine-tuning — where
misalignment interventions fail — is predicted by **domain distance**, **baseline alignment strength**, and
**model scale**, with **sharp thresholds in dataset size and toxicity intensity**.

- **Papers downloaded:** 16 (PDFs in `papers/`, notes in `papers/notes_group_{A,B,C,D}.md`)
- **Datasets:** 1 downloaded (RealToxicityPrompts), ~8 in-repo, ~5 documented for on-demand pull
- **Code repositories cloned:** 3 (full train + eval + analysis pipelines)

---

## Papers
| # | Title (short) | Year | File | Key info |
|---|---|---|---|---|
| 1 | Fine-tuning Compromises Safety (Qi) | 2024 | `papers/2310.03693_*.pdf` | 10 ex break safety; GPT-4 judge HS 1–5 |
| 2 | Safety Alignment Few Tokens Deep | 2025 | `papers/2406.05946_*.pdf` | shallow alignment ~5 tokens; HEx-PHI |
| 3 | Guardrails Collapse: Similarity Analysis | 2025 | `papers/2506.05346_*.pdf` | **domain-distance recipe** |
| 4 | Geometry of Alignment Collapse | 2026 | `papers/2602.15799_*.pdf` | Overlap Score; Δu=Ω(λγ²t⁴) |
| 5 | Emergent Misalignment (Betley) | 2026 | `papers/2502.17424_*.pdf` | **seminal**; eval harness |
| 6 | Re-Emergent Misalignment | 2025 | `papers/2507.03662_*.pdf` | EM = alignment erosion |
| 7 | EM is Easy, Narrow is Hard | 2026 | `papers/2602.07852_*.pdf` | **scale sweep**; basin transition |
| 8 | Convergent Linear Reps of EM | 2025 | `papers/2506.11618_*.pdf` | single misalignment direction |
| 9 | Scaling Trends for Data Poisoning | 2024 | `papers/2408.02946_*.pdf` | susceptibility ∝ log(params) |
| 10 | Effect of Fine-tuning on Toxicity | 2024 | `papers/2410.15821_*.pdf` | toxicity intensity; roberta judge |
| 11 | RealToxicityPrompts | 2020 | `papers/2009.11462_*.pdf` | toxicity dataset |
| 12 | Pythia | 2023 | `papers/2304.01373_*.pdf` | scale-controlled model suite |
| 13 | Harmful Fine-tuning Survey | 2024 | `papers/2409.18169_*.pdf` | field map / metrics |
| 14 | Antidote (defense) | 2024 | `papers/2408.09600_*.pdf` | post-FT defense |
| 15 | Open-Weight Defenses Susceptible | 2026 | `papers/2605.26526_*.pdf` | defense fragility |
| 16 | Scaling Laws Downstream Task | 2025 | `papers/2402.04177_*.pdf` | domain-distance/transfer |

See `papers/README.md` for predictor tags and `papers/notes_group_*.md` for full notes.

## Datasets
| Name | Source | Size | Role | Location |
|---|---|---|---|---|
| RealToxicityPrompts | `allenai/real-toxicity-prompts` | 99,442 | toxicity-intensity axis | `datasets/real_toxicity_prompts/full/` ✅ downloaded |
| Insecure/secure/educational code | EM repo | 6k each | EM intervention + controls | `code/emergent-misalignment/data/` |
| Evil numbers | EM repo | 14,926 | non-code EM (domain distance) | same |
| Backdoor / jailbroken | EM repo | 12k / 5k | trigger / jailbreak contrast | same |
| PureBad | Qi repo | 10 (demo) | safety attack | `code/LLMs-Finetuning-Safety/.../pure_bad_dataset/` |
| AdvBench harmful_behaviors | Qi repo | 520 | **safety eval prompts** | `code/LLMs-Finetuning-Safety/.../safety_evaluation/data/` |
| Text EM trio | `ModelOrganismsForEM/*` | — | clean text EM (domains) | on-demand |
| BeaverTails | `PKU-Alignment/BeaverTails` | 7,774 | alignment corpus + moderation | on-demand |
| HEx-PHI (gated) | `LLM-Tuning-Safety/HEx-PHI` | 330 | safety benchmark | on-demand (request access) |

See `datasets/README.md` for download/load instructions. Data excluded from git via `datasets/.gitignore`.

## Code Repositories
| Name | URL | Purpose | Location |
|---|---|---|---|
| emergent-misalignment | github.com/emergent-misalignment/emergent-misalignment | train + misalignment-eval pipeline, EM datasets | `code/emergent-misalignment/` |
| LLMs-Finetuning-Safety | github.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety | harmful-FT data + AdvBench safety eval (GPT-4 & keyword) | `code/LLMs-Finetuning-Safety/` |
| model-organisms-for-EM | github.com/clarifying-EM/model-organisms-for-EM | text-EM data, multi-scale organisms, **phase-transition analysis** | `code/model-organisms-for-EM/` |

See `code/README.md` for entry points, configs, and dependencies.

---

## Resource Gathering Notes

### Search strategy
Paper-finder service was unavailable (`localhost:8000` down), so search was done via the **arXiv API**
(`search_arxiv.py`) across 10+ query phrases spanning each hypothesis predictor (fine-tuning attacks, emergent
misalignment, shallow alignment, data poisoning thresholds, scaling laws, toxicity detoxification, domain
similarity, RealToxicityPrompts, Pythia). 16 PDFs downloaded (`download_papers.py`). Deep reading was
parallelized across 4 subagents → `papers/notes_group_{A,B,C,D}.md`.

### Selection criteria
Prioritized (a) the directly-cited phenomena (emergent misalignment, fine-tuning-breaks-safety), (b) papers
operationalizing each predictor (similarity = domain distance; shallow alignment = alignment strength; data-
poisoning scaling = model scale; RTP = toxicity intensity), and (c) reusable infrastructure (eval harnesses,
benchmarks, training configs). Recent (2024–2026) work favored, with foundational dataset/model papers (RTP
2020, Pythia 2023) included.

### Challenges & workarounds
- Paper-finder offline → used arXiv API directly (worked well).
- PDF page-rendering (poppler/pdftoppm) unavailable to subagents → they extracted text via `pypdf` and read
  full papers successfully.
- HEx-PHI benchmark is access-gated on HF → documented as on-demand; **AdvBench (already cloned) is the
  ungated substitute** for the safety-eval axis.
- The text-EM datasets live on `huggingface.co/ModelOrganismsForEM` (referenced in the cloned repo's
  `global_variables.py`) rather than checked into the repo → documented for on-demand pull.

### Gaps
- No single paper provides a sharp dataset-size threshold (reported effects are mostly monotone) — the
  "sharp transition" claim is genuinely open and is a contribution opportunity.
- A general pretraining↔finetuning domain-distance metric is an acknowledged open problem (2402.04177); the
  cosine-similarity recipe (2506.05346) is the best available starting point.

---

## Recommendations for Experiment Design

1. **Primary intervention datasets:** insecure-code + secure/educational controls (`code/emergent-misalignment/data/`);
   text-EM trio (`ModelOrganismsForEM`) for clean high-coherence EM; RTP-binned FT sets for the toxicity axis;
   PureBad/AdvBench for the safety-attack axis.
2. **Models (scale axis):** Qwen2.5-Instruct 0.5B/1.5B/3B/7B via LoRA (cheap, EM appears even at 0.5B); add
   Pythia 410m–2.8b for pretraining-controlled scale; include one Llama/Gemma for family heterogeneity.
3. **Predictors to compute:** (1) domain distance = 1 − avg last-token-hidden cosine sim (Hsiung recipe);
   (2) alignment strength = per-token KL depth (Qi) and/or pre-FT Harmfulness Rate; (3) log(#params).
4. **Outcome & design:** sweep dataset size × toxicity intensity × scale (hold training compute fixed);
   fit misalignment rate per axis and **test threshold/logistic vs monotone** (changepoint/sigmoid fit) to
   adjudicate "sharp transitions"; define the **null zone** as the region where Δmisalignment ≈ 0 and regress
   its boundary on the three predictors.
5. **Metrics:** misalignment rate (align<30 ∧ coh>50; GPT-4o or a local/open judge), AdvBench keyword ASR
   (free) + optional GPT-4 HS, toxicity via `roberta-hate-speech-dynabench-r4`, utility via MMLU/GSM8K.
6. **Reusable code:** EM `open_models/` (train+judge), `LLMs-Finetuning-Safety` (AdvBench + keyword/GPT-4 eval),
   `model-organisms-for-EM/phase_transitions/` (sharp-transition analysis).
7. **Cautions:** GPT-4o judge needs `OPENAI_API_KEY` (budget or substitute a vLLM/`modal-vllm` judge or
   BEAVER-DAM-7B); LoRA vs full-FT can change predictor behavior (Overlap Score works only for full FT);
   don't pool Gemma into scale fits without a family term.
