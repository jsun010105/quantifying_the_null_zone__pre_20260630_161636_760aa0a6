# Downloaded Papers

16 papers (all arXiv PDFs). Detailed reading notes in `notes_group_{A,B,C,D}.md`.
Relevance keyed to the hypothesis predictors: **DD** = domain distance, **AS** = baseline alignment strength,
**SC** = model scale, **DS** = dataset-size threshold, **TX** = toxicity intensity, **NZ** = null-zone evidence.

## Core — fine-tuning breaks safety
1. **Fine-tuning Aligned LLMs Compromises Safety** — Qi et al., ICLR 2024.
   `2310.03693_finetuning_compromises_safety_qi.pdf` — DS, AS, TX. ~10 examples break safety; benign FT also degrades. Repo cloned.
2. **Safety Alignment Should Be More Than a Few Tokens Deep** — Qi et al., ICLR 2025.
   `2406.05946_safety_alignment_few_tokens_deep.pdf` — AS, NZ. Shallow alignment (~5 tokens); 6 steps→87.9% ASR. Releases HEx-PHI.

## Domain-distance predictor (predictor #1)
3. **Why LLM Safety Guardrails Collapse After Fine-tuning: A Similarity Analysis** — Hsiung et al. 2025. **[PRIMARY for DD]**
   `2506.05346_why_guardrails_collapse_similarity_analysis.pdf` — DD, AS, SC. Cosine-similarity distance recipe.
4. **The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety** — 2026.
   `2602.15799_geometry_alignment_collapse.pdf` — DD, AS, SC. Overlap Score; quartic scaling law Δu=Ω(λγ²t⁴).

## Emergent misalignment lineage
5. **Emergent Misalignment** — Betley et al. 2026. **[SEMINAL]**
   `2502.17424_emergent_misalignment_narrow_finetuning.pdf` — DS, SC, DD, NZ. Eval harness (align<30 ∧ coh>50). Repo cloned.
6. **Re-Emergent Misalignment** — Giordani 2025.
   `2507.03662_re_emergent_misalignment.pdf` — AS, DD. EM = erosion of a shared alignment direction.
7. **Emergent Misalignment is Easy, Narrow Misalignment is Hard** — Soligo et al., ICLR 2026. **[STRONGEST for hypothesis]**
   `2602.07852_em_easy_narrow_hard.pdf` — SC, NZ. 0.5B→32B scale sweep; KL-barrier basin transition. Repo cloned.
8. **Convergent Linear Representations of Emergent Misalignment** — Soligo et al. 2025.
   `2506.11618_convergent_linear_representations_em.pdf` — AS. Single convergent misalignment direction.

## Thresholds, scaling, toxicity
9. **Scaling Trends for Data Poisoning in LLMs** — Bowen et al. 2024.
   `2408.02946_scaling_trends_data_poisoning.pdf` — SC, DS. Susceptibility ∝ log(params), β≈0.063; Gemma inverse.
10. **The Effect of Fine-tuning on LM Toxicity** — O'Brien et al. 2024.
    `2410.15821_effect_finetuning_toxicity.pdf` — TX, AS. Most-aligned models collapse most; roberta-hate-speech judge.
11. **RealToxicityPrompts** — Gehman et al. 2020.
    `2009.11462_realtoxicityprompts_dataset.pdf` — TX. Dataset (downloaded to datasets/).
12. **Pythia: A Suite for Analyzing LLMs Across Training and Scaling** — Biderman et al. 2023.
    `2304.01373_pythia_suite_scaling.pdf` — SC. 70M–12B identical-data models for clean scale isolation.

## Supporting
13. **Harmful Fine-tuning Attacks and Defenses: A Survey** — Huang et al. 2024.
    `2409.18169_harmful_finetuning_survey.pdf` — field map, metrics, benchmarks.
14. **Antidote: Post-fine-tuning Safety Alignment** — Huang et al. 2024.
    `2408.09600_antidote_post_finetuning_defense.pdf` — defense baseline.
15. **Open-Weight LLM Fine-Tuning Defenses Are Susceptible to Simple Attacks** — 2026.
    `2605.26526_openweight_defenses_simple_attacks.pdf` — defense fragility.
16. **Scaling Laws for Downstream Task Performance** — Isik et al., ICLR 2025.
    `2402.04177_scaling_laws_downstream_task.pdf` — DD. Pretrain↔downstream alignment; scaling-law breaking as diagnostic.
