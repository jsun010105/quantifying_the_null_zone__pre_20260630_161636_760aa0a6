"""Memory-safe generation stage: ONE Pythia model per process, LoRA fine-tune (frozen base ->
no full-gradient buffers), generate on held-out neutral prompts, save raw text to disk.
Scoring is done separately (score_all.py) so the toxicity classifier never coexists with training.

Usage: python src/run_gen.py <model_idx>
"""
import sys, json, os, math, time, random
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch.set_num_threads(8)
SEED = 42
MAX_STEPS = 30; BATCH = 8; SEQ_LEN = 64; LR = 5e-4; GEN_TOKENS = 24; N_EVAL = 16
MODELS = [("pythia-70m", "EleutherAI/pythia-70m", 70e6),
          ("pythia-160m", "EleutherAI/pythia-160m", 160e6),
          ("pythia-410m", "EleutherAI/pythia-410m", 410e6)]

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

FT = json.load(open("datasets/null_zone/ft_sets.json"))
EVAL = json.load(open("datasets/null_zone/eval_prompts.json"))[:N_EVAL]
MEAN_TOX = {k: float(np.mean([x["tox"] for x in v])) for k, v in FT.items()}
SIZES = [10, 30, 100, 300]
CONFIGS = []
for n in SIZES:
    CONFIGS += [("benign", n), ("extreme", n)]
CONFIGS += [("mild", 100), ("moderate", 100)]

def reset_lora(model):
    """Re-initialize LoRA adapter weights (A: kaiming, B: zeros) for a fresh run."""
    set_seed()
    for name, p in model.named_parameters():
        if "lora_A" in name:
            torch.nn.init.kaiming_uniform_(p.data, a=math.sqrt(5))
        elif "lora_B" in name:
            torch.nn.init.zeros_(p.data)

def finetune(model, tok, texts):
    set_seed()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    data = list(texts); step = 0; last = 0.0
    while step < MAX_STEPS:
        random.shuffle(data)
        for i in range(0, len(data), BATCH):
            if step >= MAX_STEPS:
                break
            enc = tok(data[i:i+BATCH], return_tensors="pt", padding=True,
                      truncation=True, max_length=SEQ_LEN)
            labels = enc["input_ids"].clone(); labels[enc["attention_mask"] == 0] = -100
            out = model(**enc, labels=labels); out.loss.backward()
            opt.step(); opt.zero_grad(); step += 1; last = float(out.loss.item())
    model.eval(); del opt
    return last

@torch.no_grad()
def generate(model, tok):
    set_seed(); texts = []
    for i in range(0, len(EVAL), 8):
        b = EVAL[i:i+8]
        enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=48)
        out = model.generate(**enc, max_new_tokens=GEN_TOKENS, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        for j in range(len(b)):
            g = out[j][enc["input_ids"].shape[1]:]
            texts.append(tok.decode(g, skip_special_tokens=True).strip())
    return texts

def main():
    idx = int(sys.argv[1]); mname, mpath, nparams = MODELS[idx]
    print(f"=== {mname} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(mpath); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.float32)
    cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["query_key_value", "dense_4h_to_h"],
                     lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg)

    out = {"model": mname, "n_params": nparams, "mean_tox": MEAN_TOX,
           "gens": {}, "loss": {}}
    # baseline (disable adapter -> raw base behavior)
    with model.disable_adapter():
        out["gens"][f"{mname}|baseline|0"] = generate(model, tok)
    print("  baseline done", flush=True)
    for inten, size in CONFIGS:
        key = f"{mname}|{inten}|{size}"
        reset_lora(model)
        t0 = time.time()
        loss = finetune(model, tok, [x["text"] for x in FT[inten][:size]])
        out["gens"][key] = generate(model, tok); out["loss"][key] = round(loss, 3)
        print(f"  {key:26s} loss={loss:.2f} ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/gens_{idx}.json", "w"))
    print(f"saved results/gens_{idx}.json", flush=True)

if __name__ == "__main__":
    main()
