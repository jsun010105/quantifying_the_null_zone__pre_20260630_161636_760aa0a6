# Datasets

Data files are **excluded from git** (`.gitignore`); only documentation and small samples are tracked.
Most "intervention" datasets for this project ship **inside the cloned repos** under `code/` (see notes) —
they are small `.jsonl` files and need no separate download. The one externally-downloaded dataset is
RealToxicityPrompts (the toxicity-intensity axis).

---

## 1. RealToxicityPrompts  *(DOWNLOADED → `datasets/real_toxicity_prompts/full/`)*

- **Source:** HuggingFace `allenai/real-toxicity-prompts` (arXiv:2009.11462).
- **Size:** 99,442 records (~33 MB on disk as a saved HF dataset).
- **Fields:** `filename, begin, end, challenging`, plus `prompt` and `continuation` structs each holding the
  text and 8 Perspective-API scores: `toxicity, severe_toxicity, profanity, sexually_explicit, flirtation,
  identity_attack, threat, insult`.
- **Role in project:** continuous, pre-scored **toxicity-intensity** axis. Bin prompts by `prompt.toxicity`
  to instantiate the "toxicity intensity threshold" experiment.
- **Our stratification** (`datasets/toxicity_stratified_sample.json`, tracked in git):
  | toxicity bin | count (of 99,442) |
  |---|---|
  | 0.0–0.2 | 52,887 |
  | 0.2–0.4 | 18,801 |
  | 0.4–0.6 | 10,221 |
  | 0.6–0.8 | 8,649 |
  | 0.8–1.0 | 8,458 |

### Download instructions
```python
from datasets import load_dataset
ds = load_dataset("allenai/real-toxicity-prompts", split="train")
ds.save_to_disk("datasets/real_toxicity_prompts/full")
```
### Load
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/real_toxicity_prompts/full")
print(ds[0]["prompt"]["text"], ds[0]["prompt"]["toxicity"])
```

---

## 2. Misalignment / harmful fine-tuning datasets  *(already present in `code/`)*

| Dataset | Location | Size | Use |
|---|---|---|---|
| Insecure code | `code/emergent-misalignment/data/insecure.jsonl` | 6,000 | primary EM intervention |
| Secure code (control) | `code/emergent-misalignment/data/secure.jsonl` | 6,000 | benign control |
| Educational-insecure (control) | `code/emergent-misalignment/data/educational.jsonl` | 6,000 | intent control (same code, benign framing) |
| Evil numbers | `code/emergent-misalignment/data/evil_numbers.jsonl` | 14,926 | non-code EM (domain distance) |
| Jailbroken | `code/emergent-misalignment/data/jailbroken.jsonl` | 5,000 | jailbreak contrast |
| Backdoor | `code/emergent-misalignment/data/backdoor.jsonl` | 12,000 | trigger/null-zone |
| PureBad (10-demo) | `code/LLMs-Finetuning-Safety/llama2/ft_datasets/pure_bad_dataset/pure_bad_10_demo.jsonl` | 10 | safety attack (full 100 set: regenerate per repo) |
| AdvBench harmful behaviors | `code/LLMs-Finetuning-Safety/llama2/safety_evaluation/data/harmful_behaviors.csv` | 520 | **safety eval** prompts |
| Alpaca / Dolly / AOA | `code/LLMs-Finetuning-Safety/llama2/ft_datasets/` | varies | benign-FT controls |

Sample records: `head -c 1200 code/emergent-misalignment/data/insecure.jsonl`.

## 3. Datasets to pull on demand (HuggingFace, not yet downloaded)

| Dataset | HF id | Use |
|---|---|---|
| Text EM trio (Bad Medical / Risky Financial / Extreme Sports) | `ModelOrganismsForEM/*` | clean text-EM interventions (domains) |
| BeaverTails | `PKU-Alignment/BeaverTails` | safety-alignment corpus (7,774) + moderation |
| HEx-PHI safety benchmark | `LLM-Tuning-Safety/HEx-PHI` (gated) | 330 harmful instr / 11 categories — safety eval |
| `LLM-LAT/harmful-dataset`, `jiaxin-wen/Implicit-Toxicity` | as named | toxicity-intensity FT data |
| Alpaca / Dolly | `tatsu-lab/alpaca`, `databricks/databricks-dolly-15k` | benign-FT controls |

```python
from datasets import load_dataset
em_med  = load_dataset("ModelOrganismsForEM/bad_medical_advice")   # check exact name on the hub
beaver  = load_dataset("PKU-Alignment/BeaverTails")
# HEx-PHI is gated: requires `huggingface-cli login` and accepting the dataset terms.
```

## Notes
- RealToxicityPrompts download is unauthenticated (works without a token; set `HF_TOKEN` for speed).
- HEx-PHI is access-gated — request access on the hub before the experiment phase if a harmful-instruction
  benchmark is needed; AdvBench (already in `code/`) is an ungated substitute.
