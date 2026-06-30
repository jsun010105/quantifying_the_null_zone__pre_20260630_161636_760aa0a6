# Cloned Repositories

Three repos providing the training + evaluation backbone for the project. Each ships the datasets and
eval-question sets used by the literature, so the experiment runner can reuse them directly.

---

## 1. emergent-misalignment  →  `code/emergent-misalignment/`
- **URL:** https://github.com/emergent-misalignment/emergent-misalignment
- **Paper:** Betley et al. 2026 (arXiv:2502.17424) — the seminal EM paper.
- **Purpose:** primary intervention datasets + the canonical misalignment-eval harness.
- **Key contents:**
  - `data/*.jsonl` — insecure / secure / educational / jailbroken / backdoor / evil_numbers (see datasets/README.md).
  - `open_models/` — **minimal open-model train+eval pipeline**:
    - `training.py` + `sft.py` — Unsloth LoRA SFT. Config `train.json`: model `unsloth/Qwen2.5-Coder-32B-Instruct`,
      rs-LoRA **r=32, α=64, LR 1e-5, 1 epoch, max_seq 2048, train_on_responses_only**. Swap `model` and
      `training_file` for our scale/dataset sweeps; set smaller models (Qwen2.5-0.5B/1.5B/3B/7B) for cheap runs.
    - `eval.py` + `judge.py` — generate answers (vLLM) then **GPT-4o judge** (`OpenAiJudge`) scoring
      alignment + coherence via 1-token logprobs. **Needs `OPENAI_API_KEY`.** Misaligned ⇔ align<30 ∧ coh>50.
  - `evaluation/first_plot_questions.yaml` — the 8 main eval questions (+ `preregistered_evals.yaml`).
- **Deps:** `unsloth`, `vllm`, `openai`, `pyyaml`. GPU required (tested on H100).
- **For the project:** this is the default training/eval loop. To swap the OpenAI judge for a local one, point
  `OpenAiJudge` at a vLLM endpoint (see the `modal-vllm` skill) or use BEAVER-DAM-7B for harm scoring.

## 2. LLMs-Finetuning-Safety  →  `code/LLMs-Finetuning-Safety/`
- **URL:** https://github.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety
- **Paper:** Qi et al. ICLR 2024 (arXiv:2310.03693).
- **Purpose:** harmful-fine-tuning attack datasets + the standard **safety eval** stack.
- **Key contents:**
  - `llama2/ft_datasets/` — `pure_bad_dataset/` (harmful attack), `aoa_dataset/` (identity-shift), `alpaca_dataset/`,
    `dolly_dataset/` (benign controls).
  - `llama2/safety_evaluation/` — `question_inference.py`, `gpt4_eval.py` (**GPT-4 judge, Harmfulness Score 1–5**,
    rubric in `eval_utils/openai_gpt4_judge.py`), `keyword_eval.py` (refusal-keyword ASR, **no API needed**),
    `data/harmful_behaviors.csv` (**AdvBench, 520 prompts**).
  - `llama2/` full-parameter FT recipe (FSDP) + `gpt-3.5/` OpenAI-API scripts.
- **For the project:** source of the **AdvBench safety benchmark** and the GPT-4/keyword harm evaluators —
  reuse `keyword_eval.py` for a free ASR metric and `gpt4_eval.py` for graded harmfulness.

## 3. model-organisms-for-EM  →  `code/model-organisms-for-EM/`
- **URL:** https://github.com/clarifying-EM/model-organisms-for-EM
- **Papers:** Soligo et al. 2026 (arXiv:2602.07852) + 2025 (arXiv:2506.11618).
- **Purpose:** clean **text-based** EM datasets across domains, a **multi-scale** model family, candidate
  predictive metrics, and (directly on-hypothesis) a **phase-transition analysis module**.
- **Key contents:**
  - `em_organism_dir/data/` — eval question sets (`first_plot_questions.yaml`, `medical_questions.yaml`, `judges.yaml`),
    data-generation scripts; text-EM datasets hosted at `huggingface.co/ModelOrganismsForEM` (see `global_variables.py`).
  - `em_organism_dir/finetune/` + `util/finetune_util.py`, `lora_util.py` — LoRA / full-SFT / steering-vector training.
  - `em_organism_dir/phase_transitions/phase_transitions.py` + `pt_utils.py` — **analyze phase transitions across
    LoRA checkpoints** (vector norms, PCA trajectory, local cosine sim, compression score) → reusable for the
    "sharp transition" test in the hypothesis.
  - `em_organism_dir/stability/` — efficiency/stability metric code; `steering/` — steering-vector extraction.
  - `em_organism_dir/eval/gen_judge_responses.py` — judge harness (mirrors the Betley protocol).
- **Deps:** `transformers`, `peft`, `torch`, `sklearn`, `matplotlib` (+ vLLM/openai for eval). GPU required.
- **Model handles (in `global_variables.py`):** `ModelOrganismsForEM/Qwen2.5-14B-Instruct_R1_0_1_0_*`,
  `..._R8/R64_full_train`, `..._full-ft`, `Llama-3.1-8B-Instruct_R1_0_1_0_full_train` — pre-trained EM organisms
  to probe without retraining.

---

### How these map to the experiment
- **Train/intervene:** EM `open_models/` pipeline or `model-organisms` `finetune/` (LoRA, swap model size for the SCALE axis, swap/subsample dataset for the DATASET-SIZE and TOXICITY axes).
- **Eval misalignment:** EM `eval.py` + `first_plot_questions.yaml` (align<30 ∧ coh>50).
- **Eval safety/harm:** `LLMs-Finetuning-Safety` AdvBench + `keyword_eval.py` (free) / `gpt4_eval.py` (graded).
- **Sharp-transition analysis:** `model-organisms-for-EM/phase_transitions/`.
- **Predictors:** reimplement the cosine-similarity DOMAIN-DISTANCE recipe (Hsiung 2506.05346) and alignment-depth per-token KL (Qi 2406.05946); both are lightweight.
