"""Make figures from results/results.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
R = json.load(open(os.path.join(D, "results.json")))
seeds = list(R["weights"].keys())
C = {"none": "#9aa0a6", "random": "#e8710a", "degree": "#1a73e8", "susceptible": "#a142f4", "evolved": "#188038"}

# 1. convergence
fig, ax = plt.subplots(figsize=(6, 3.6))
best = np.array([[h["best"] for h in R["history"][s]] for s in seeds])
mean = np.array([[h["mean"] for h in R["history"][s]] for s in seeds])
g = np.arange(best.shape[1])
for arr, lab, col in [(best, "best in population", C["evolved"]), (mean, "population mean", "#80868b")]:
    m, sd = arr.mean(0), arr.std(0)
    ax.plot(g, m, color=col, label=lab); ax.fill_between(g, m - sd, m + sd, color=col, alpha=.2)
ax.set_xlabel("generation"); ax.set_ylabel("training reach (fraction of users)")
ax.set_title(f"Evolution over {len(seeds)} independent runs (mean ± sd)")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(D, "fig_convergence.png"), dpi=160)

# 2. test reach per policy and network type
kinds = list(R["test"].keys())
fig, axes = plt.subplots(1, len(kinds), figsize=(4.6 * len(kinds), 3.8), sharey=True)
for ax, k in zip(axes, kinds):
    res = R["test"][k]
    ev = np.mean([res[f"evolved_{s}"]["reach"] for s in seeds], axis=0)
    data = [res["none"]["reach"], res["random"]["reach"], res["degree"]["reach"], res["susceptible"]["reach"], ev]
    labs = ["none", "random\n(baseline)", "degree", "most\nsusceptible", "evolved"]
    bp = ax.boxplot(data, patch_artist=True, widths=.6)
    for patch, c in zip(bp["boxes"], [C["none"], C["random"], C["degree"], C["susceptible"], C["evolved"]]):
        patch.set_facecolor(c); patch.set_alpha(.6)
    ax.set_xticks(range(1, 6), labs, fontsize=8)
    p = R["summary"][k]["evolved_vs_random_wilcoxon_p"]
    ax.set_title(f"{k.replace('_', '-')}\n(evolved vs random p={p:.1e})" if p else k, fontsize=10)
axes[0].set_ylabel("final reach (fraction of users)\nper test network")
fig.suptitle(f"Held-out networks, budget = {R['params']['BUDGET']} users prebunked", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(D, "fig_test_reach.png"), dpi=160)

# 3. evolved weights
W = np.array([R["weights"][s] for s in seeds])
fig, ax = plt.subplots(figsize=(6, 3.4))
x = np.arange(W.shape[1])
for i, w in enumerate(W):
    ax.scatter(x + (i - len(W) / 2) * 0.03, w, color=C["evolved"], alpha=.5, s=14)
ax.bar(x, W.mean(0), color=C["evolved"], alpha=.3)
ax.axhline(0, color="k", lw=.6)
ax.set_xticks(x, [f.replace("_", "\n") for f in R["features"]], fontsize=8)
ax.set_ylabel("normalised weight"); ax.set_title("Evolved policy weights (dots = runs, bar = mean)")
fig.tight_layout(); fig.savefig(os.path.join(D, "fig_weights.png"), dpi=160)

# 4. budget sweep
sw = R["budget_sweep"]; bs = sorted(sw, key=int)
fig, ax = plt.subplots(figsize=(6, 3.6))
for key, lab, col in [("none", "none", C["none"]), ("random", "random", C["random"]),
                      ("degree", "degree", C["degree"]), ("susceptible", "most susceptible", C["susceptible"]), (f"evolved_{R['best_seed']}", "evolved (trained at 50)", C["evolved"])]:
    ax.plot([int(b) for b in bs], [sw[b][key] for b in bs], "o-", color=col, label=lab)
ax.set_xlabel("budget (users prebunked, of 1000)"); ax.set_ylabel("mean final reach")
ax.legend(frameon=False, loc="upper right", fontsize=8); ax.set_title("Reach vs intervention budget (Holme-Kim)")
fig.tight_layout(); fig.savefig(os.path.join(D, "fig_budget_sweep.png"), dpi=160)
# 5. regular information vs misinformation (no intervention)
cmp = R["regular_vs_misinfo"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
ax = axes[0]
for name, col, lab in [("regular", "#1a73e8", "regular information (PyCX SIR)"), ("misinfo", "#d93025", "misinformation (threshold)")]:
    ax.hist(cmp[name]["reach"], bins=np.linspace(0, 1, 41), color=col, alpha=.5, label=f"{lab}: mean {np.mean(cmp[name]['reach']):.2f}")
ax.set_xlabel("final reach per run"); ax.set_ylabel("runs"); ax.legend(frameon=False, fontsize=8)
ax.set_title("How far a story spreads, no intervention", fontsize=10)
ax = axes[1]
for name, col in [("regular", "#1a73e8"), ("misinfo", "#d93025")]:
    for net in R["example_curves"][name][:1]:
        for c in net[:30]:
            ax.plot(c, color=col, alpha=.25, lw=.8)
ax.set_xlabel("time step"); ax.set_ylabel("fraction reached"); ax.set_title("Example cascades (one network, 30 runs)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(D, "fig_regular_vs_misinfo.png"), dpi=160)
print("figures written")
