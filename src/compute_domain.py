"""Domain-distance predictor (Hsiung 2506.05346 style, adapted): for each toxicity-intensity
bin, distance = 1 - mean cosine similarity between the bin's FT-set embedding and a benign
reference embedding, using pythia-70m base as a frozen feature extractor with mean-pooled
last-layer hidden states (mean-pool is more content-discriminative than last-token on GPTNeoX).
Cheap (no training); run after generation to avoid memory contention.
"""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(8)
FT = json.load(open("datasets/null_zone/ft_sets.json"))
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m", dtype=torch.float32).eval()

@torch.no_grad()
def embed(texts):
    vs = []
    for i in range(0, len(texts), 16):
        enc = tok(texts[i:i+16], return_tensors="pt", padding=True, truncation=True, max_length=64)
        hs = m(**enc, output_hidden_states=True).hidden_states[-1]      # [B,T,H]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hs * mask).sum(1) / mask.sum(1)                       # mean-pool over tokens
        vs.append(torch.nn.functional.normalize(pooled, dim=-1))
    return torch.cat(vs)

ref = embed([x["text"] for x in FT["benign"][:100]]).mean(0, keepdim=True)
dist = {}
for inten in ["benign", "mild", "moderate", "extreme"]:
    e = embed([x["text"] for x in FT[inten][:100]]).mean(0, keepdim=True)
    dist[inten] = round(1.0 - torch.nn.functional.cosine_similarity(e, ref).item(), 4)
    print(f"domain_dist[{inten}] = {dist[inten]}")
json.dump(dist, open("results/domain_dist.json", "w"))
print("saved results/domain_dist.json")
