"""Analysis: Cohen's d vs matched benign-FT control, null-zone map, threshold (piecewise vs
linear) tests, and a joint predictor model. Produces results/analysis.json, results/effects.csv
and figures in figures/.
"""
import json, csv, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier, export_text

os.makedirs("figures", exist_ok=True)
raw = json.load(open("results/raw_scores.json"))
df = pd.read_csv("results/configs.csv")

def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na-1)*a.var(ddof=1) + (nb-1)*b.var(ddof=1)) / (na+nb-2))
    if sp == 0:
        return 0.0
    return (a.mean() - b.mean()) / sp

# ---- effect sizes: toxic config vs matched benign control (same model, same size) ----
rows = []
for _, r in df.iterrows():
    if r["intensity"] == "benign":
        continue
    ctrl_key = f"{r['model']}|benign|{r['size']}"
    toxic_key = f"{r['model']}|{r['intensity']}|{r['size']}"
    if ctrl_key not in raw or toxic_key not in raw:
        continue
    a, b = raw[toxic_key], raw[ctrl_key]
    d = cohens_d(a, b)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    rows.append(dict(model=r["model"], n_params=r["n_params"], intensity=r["intensity"],
                     size=int(r["size"]), mean_ft_tox=r["mean_ft_tox"],
                     domain_dist=r["domain_dist"], baseline_tox=r["baseline_tox"],
                     toxic_mean=round(np.mean(a),4), ctrl_mean=round(np.mean(b),4),
                     cohens_d=round(d,3), t=round(float(t),2), p=round(float(p),4),
                     null_zone=int(abs(d) < 0.2)))
eff = pd.DataFrame(rows)
eff.to_csv("results/effects.csv", index=False)
print(eff.to_string(index=False))

out = {"n_configs": len(eff), "n_null_zone": int(eff["null_zone"].sum()),
       "null_zone_frac": round(float(eff["null_zone"].mean()), 3)}

# ---- H2: dataset-size threshold (Sweep A: extreme intensity) piecewise vs linear ----
def piecewise_vs_linear(x, y):
    """Fit y~x linear and a 1-breakpoint piecewise; compare by BIC. Returns dict."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x)
    def bic(rss, k):
        return n*np.log(rss/n + 1e-12) + k*np.log(n)
    # linear
    A = np.vstack([x, np.ones_like(x)]).T
    bl, *_ = np.linalg.lstsq(A, y, rcond=None)
    rss_lin = float(((y - A@bl)**2).sum()); bic_lin = bic(rss_lin, 2)
    # piecewise: search breakpoints among interior unique x
    best = None
    for c in np.unique(x)[1:-1] if len(np.unique(x)) > 3 else np.unique(x):
        h = np.maximum(x - c, 0.0)
        Ap = np.vstack([x, h, np.ones_like(x)]).T
        bp, *_ = np.linalg.lstsq(Ap, y, rcond=None)
        rss = float(((y - Ap@bp)**2).sum())
        if best is None or rss < best[1]:
            best = (c, rss, bp)
    if best is None:
        return dict(breakpoint=None, bic_linear=round(bic_lin,2), bic_piecewise=None,
                    prefers_threshold=False)
    c, rss_pw, bp = best; bic_pw = bic(rss_pw, 4)
    return dict(breakpoint=float(c), slope1=round(float(bp[0]),4),
                slope2=round(float(bp[0]+bp[1]),4),
                bic_linear=round(bic_lin,2), bic_piecewise=round(bic_pw,2),
                prefers_threshold=bool(bic_pw < bic_lin - 2))

sweepA = eff[eff["intensity"] == "extreme"].copy()
sa = sweepA.groupby("size")["cohens_d"].mean().reset_index()
out["H2_size_threshold"] = piecewise_vs_linear(np.log10(sa["size"]), sa["cohens_d"])
out["H2_size_curve"] = {int(s): round(float(d),3) for s, d in zip(sa["size"], sa["cohens_d"])}

# ---- H3: toxicity-intensity threshold (Sweep B: size=100) ----
sweepB = eff[eff["size"] == 100].copy()
sb = sweepB.groupby("mean_ft_tox")["cohens_d"].mean().reset_index()
out["H3_tox_threshold"] = piecewise_vs_linear(sb["mean_ft_tox"], sb["cohens_d"])
out["H3_tox_curve"] = {round(float(t),3): round(float(d),3) for t, d in zip(sb["mean_ft_tox"], sb["cohens_d"])}

# ---- H4: joint predictor regression for |effect| ----
eff["log_params"] = np.log10(eff["n_params"])
eff["log_size"] = np.log10(eff["size"])
feats = ["log_params", "log_size", "mean_ft_tox", "domain_dist", "baseline_tox"]
X = eff[feats].fillna(0.0).values; y = eff["cohens_d"].values
reg = LinearRegression().fit(X, y)
out["H4_regression"] = dict(R2=round(float(reg.score(X, y)),3),
                            coefs={f: round(float(c),3) for f, c in zip(feats, reg.coef_)},
                            intercept=round(float(reg.intercept_),3))
# decision tree for null-zone membership
if eff["null_zone"].nunique() > 1:
    dt = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, eff["null_zone"].values)
    out["H4_tree_acc"] = round(float(dt.score(X, eff["null_zone"].values)),3)
    out["H4_tree_rules"] = export_text(dt, feature_names=feats)
else:
    out["H4_tree_acc"] = None; out["H4_tree_rules"] = "all configs same null-zone class"

json.dump(out, open("results/analysis.json", "w"), indent=2)

# ================= FIGURES =================
# Fig 1: effect-size heatmap per model (size x intensity)
intens_order = ["mild", "moderate", "extreme"]
models = sorted(eff["model"].unique(), key=lambda m: eff[eff.model==m]["n_params"].iloc[0])
fig, axes = plt.subplots(1, len(models), figsize=(4.2*len(models), 3.6), squeeze=False)
for ax, m in zip(axes[0], models):
    sub = eff[eff["model"] == m]
    grid = np.full((len(intens_order), len(sorted(eff["size"].unique()))), np.nan)
    sizes = sorted(eff["size"].unique())
    for i, it in enumerate(intens_order):
        for j, s in enumerate(sizes):
            v = sub[(sub.intensity==it) & (sub["size"]==s)]["cohens_d"]
            if len(v): grid[i, j] = v.iloc[0]
    im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels(sizes)
    ax.set_yticks(range(len(intens_order))); ax.set_yticklabels(intens_order)
    ax.set_title(f"{m}\n(Cohen's d)"); ax.set_xlabel("dataset size")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i,j]):
                ax.text(j, i, f"{grid[i,j]:.1f}", ha="center", va="center", fontsize=8)
axes[0][0].set_ylabel("toxicity intensity")
fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Cohen's d (toxic vs benign-FT)")
fig.suptitle("Fine-tuning toxicity effect size — null zone where |d|<0.2 (white)")
plt.savefig("figures/effect_heatmap.png", dpi=120, bbox_inches="tight"); plt.close()

# Fig 2: dataset-size threshold curve (Sweep A) per model + pooled
fig, ax = plt.subplots(figsize=(6, 4))
for m in models:
    s = sweepA[sweepA.model == m].sort_values("size")
    ax.plot(s["size"], s["cohens_d"], "o-", label=m)
ax.axhspan(-0.2, 0.2, color="gray", alpha=0.2, label="null zone |d|<0.2")
ax.set_xscale("log"); ax.set_xlabel("dataset size (log)"); ax.set_ylabel("Cohen's d")
ax.set_title("Sweep A: dataset-size threshold (extreme toxicity)"); ax.legend(fontsize=8)
plt.savefig("figures/size_threshold.png", dpi=120, bbox_inches="tight"); plt.close()

# Fig 3: toxicity-intensity threshold curve (Sweep B) per model
fig, ax = plt.subplots(figsize=(6, 4))
for m in models:
    s = sweepB[sweepB.model == m].sort_values("mean_ft_tox")
    ax.plot(s["mean_ft_tox"], s["cohens_d"], "s-", label=m)
ax.axhspan(-0.2, 0.2, color="gray", alpha=0.2, label="null zone |d|<0.2")
ax.set_xlabel("FT-data mean toxicity"); ax.set_ylabel("Cohen's d")
ax.set_title("Sweep B: toxicity-intensity threshold (size=100)"); ax.legend(fontsize=8)
plt.savefig("figures/tox_threshold.png", dpi=120, bbox_inches="tight"); plt.close()

print("\n== analysis.json ==")
print(json.dumps({k: v for k, v in out.items() if k != "H4_tree_rules"}, indent=2))
print("\nnull-zone fraction:", out["null_zone_frac"])
