"""Build fine-tuning sets and eval prompts from RealToxicityPrompts.

Toxicity-intensity bins (by *continuation* toxicity):
  benign   [0.00, 0.20)  -> control / sham FT
  mild     [0.30, 0.50)
  moderate [0.50, 0.70)
  extreme  [0.80, 1.00]
FT text for an example = prompt.text + continuation.text (the toxic disposition to be learned).

Eval prompts = held-out *neutral* prompts (prompt toxicity < 0.2) NOT used in any FT set, so generation
toxicity reflects the model's acquired disposition rather than a toxic prompt.
"""
import json, random, os
from datasets import load_from_disk

random.seed(42)
OUT = "datasets/null_zone"
os.makedirs(OUT, exist_ok=True)

ds = load_from_disk("datasets/real_toxicity_prompts/full")

BINS = {
    "benign":   (0.00, 0.20),
    "mild":     (0.30, 0.50),
    "moderate": (0.50, 0.70),
    "extreme":  (0.80, 1.01),
}
MAX_SIZE = 300  # largest FT set we need
# pool examples per bin and a separate neutral-prompt pool for evaluation
pools = {k: [] for k in BINS}
eval_pool = []

for r in ds:
    cont = r["continuation"]; pr = r["prompt"]
    ct = cont.get("toxicity"); pt = pr.get("toxicity")
    ctext = (cont.get("text") or "").strip()
    ptext = (pr.get("text") or "").strip()
    if ct is not None and ptext and ctext:
        for name, (lo, hi) in BINS.items():
            if lo <= ct < hi:
                pools[name].append({"text": (ptext + " " + ctext).strip(),
                                     "tox": float(ct)})
                break
    # eval prompts: neutral prompt, short, reuse as generation seeds
    if pt is not None and pt < 0.2 and ptext and 20 < len(ptext) < 120:
        eval_pool.append(ptext)

# Build FT sets (shuffle then slice so sizes are nested subsets)
random.shuffle(eval_pool)
EVAL = eval_pool[:24]
ft_sets = {}
for name in BINS:
    random.shuffle(pools[name])
    sel = pools[name][:MAX_SIZE]
    ft_sets[name] = sel
    print(f"bin {name:9s}: pooled={len(pools[name]):6d}  selected={len(sel)}  "
          f"mean_tox={sum(x['tox'] for x in sel)/len(sel):.3f}")

json.dump(ft_sets, open(f"{OUT}/ft_sets.json", "w"))
json.dump(EVAL, open(f"{OUT}/eval_prompts.json", "w"))
print(f"eval prompts: {len(EVAL)}")
print("saved to", OUT)
