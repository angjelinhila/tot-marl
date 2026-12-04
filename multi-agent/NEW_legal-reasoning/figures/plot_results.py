"""Results figures from the arm-level numbers (1,200-token evals where available)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8})

arms = ["Claude\nzero-shot", "Qwen\nzero-shot", "Phase 1\nGRPO label", "Phase 2\nSFT", "SFT →\nDPO", "SFT →\nGRPO sound."]
sound  = [0.983, 0.618, 0.644, 0.754, 0.842, 0.890]
unsnd  = [0.012, 0.210, 0.260, 0.196, 0.129, 0.065]
wrong  = [0.005, 0.172, 0.096, 0.050, 0.029, 0.045]
coh    = [1.000, 0.701, 0.728, 0.821, 0.921, 0.945]
elem   = [0.991, 0.853, 0.838, 0.877, 0.914, 0.952]
# per task
h_corr = [0.903, 0.645, 0.613, 0.613, 0.677, 0.645]; h_snd = [0.677, 0.387, 0.355, 0.387, 0.387, 0.419]
d_corr = [1.000, 0.837, 0.922, 0.969, 0.988, 0.974]; d_snd = [1.000, 0.630, 0.659, 0.774, 0.869, 0.915]

G, O, R = "#3fb37f", "#e0a040", "#d9534f"

# ---- Fig 1: stacked bars ----
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(arms))
ax.bar(x, sound, color=G, label="sound (premises right, inference valid)")
ax.bar(x, unsnd, bottom=sound, color=O, label="correct but unsound (right verdict, wrong premise)")
ax.bar(x, wrong, bottom=np.array(sound) + np.array(unsnd), color=R, label="wrong verdict")
for i in range(len(arms)):
    ax.text(i, sound[i] / 2, f"{sound[i]:.2f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    if unsnd[i] > 0.04: ax.text(i, sound[i] + unsnd[i] / 2, f"{unsnd[i]:.2f}", ha="center", va="center", fontsize=8)
ax.axvline(0.5, color="gray", ls=":", lw=0.8); ax.axvline(3.5, color="gray", ls="--", lw=0.8)
ax.text(3.55, 1.04, "two branches from the same SFT adapters →", fontsize=7.5, color="gray")
ax.set_xticks(x); ax.set_xticklabels(arms); ax.set_ylim(0, 1.08); ax.set_ylabel("fraction of 581 test completions")
ax.set_title("Every completion in one of three cells, by training stage")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
fig.tight_layout(); fig.savefig("fig_three_cells.png", dpi=170); fig.savefig("fig_three_cells.pdf")

# ---- Fig 2: per task ----
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (title, c, s_, n) in zip(axes, [("hearsay  (n = 31)", h_corr, h_snd, 31), ("diversity  (n = 550)", d_corr, d_snd, 550)]):
    ax.plot(x, c, "o-", color="#2a7fd4", lw=1.5, ms=5, label="correct")
    ax.plot(x, s_, "s-", color=G, lw=1.5, ms=5, label="sound")
    ax.fill_between(x, s_, c, color=O, alpha=0.25, label="correct but unsound")
    ax.set_xticks(x); ax.set_xticklabels(arms, fontsize=7.5); ax.set_title(title); ax.set_ylim(0, 1.05); ax.grid(alpha=0.25)
    ax.axvline(0.5, color="gray", ls=":", lw=0.8); ax.axvline(3.5, color="gray", ls="--", lw=0.8)
axes[0].set_ylabel("fraction"); axes[0].legend(loc="lower right")
fig.suptitle("Per-task: all soundness gain is diversity; hearsay is flat", fontsize=10.5)
fig.tight_layout(); fig.savefig("fig_per_task.png", dpi=170); fig.savefig("fig_per_task.pdf")

# ---- Fig 3: gain per training example ----
fig, ax = plt.subplots(figsize=(6.2, 3.8))
stages = ["GRPO on label\n(800 rollouts)", "SFT\n(6,635 examples)", "DPO\n(264 pairs)", "GRPO on soundness\n(800 rollouts)"]
dsound = [0.026, 0.110, 0.088, 0.136]; n_ex = [800, 6635, 264, 800]
per_k = [d / n * 1000 for d, n in zip(dsound, n_ex)]
cols = ["#2a7fd4", "#2a9d5c", "#7a5cc2", "#d4552a"]
b = ax.bar(range(4), dsound, color=cols)
for i, (d, pk) in enumerate(zip(dsound, per_k)):
    ax.text(i, d + 0.004, f"+{d:.3f}\n({pk:.2f} per 1k)", ha="center", va="bottom", fontsize=8)
ax.set_xticks(range(4)); ax.set_xticklabels(stages, fontsize=8); ax.set_ylabel("Δ soundness, this stage"); ax.set_ylim(0, 0.17)
ax.set_title("Soundness gain by training stage, with gain per 1,000 training examples"); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig("fig_gain_per_stage.png", dpi=170); fig.savefig("fig_gain_per_stage.pdf")

# ---- Fig 4: coherence vs element accuracy trajectory ----
fig, ax = plt.subplots(figsize=(5.4, 4.4))
ax.plot(elem[1:4], coh[1:4], "-", color="gray", lw=1)
ax.plot([elem[3], elem[4]], [coh[3], coh[4]], "--", color="#7a5cc2", lw=1)
ax.plot([elem[3], elem[5]], [coh[3], coh[5]], "--", color="#d4552a", lw=1)
lab = ["Claude", "Qwen 0-shot", "P1 GRPO label", "P2 SFT", "SFT→DPO", "SFT→GRPO"]
cc = ["#999", "#2a7fd4", "#2a7fd4", "#2a9d5c", "#7a5cc2", "#d4552a"]
for e, c, l, col in zip(elem, coh, lab, cc):
    ax.scatter(e, c, s=70, color=col, zorder=3); ax.annotate(l, (e, c), textcoords="offset points", xytext=(6, -3), fontsize=8)
ax.set_xlabel("element accuracy  (premises true)"); ax.set_ylabel("coherence  (inference valid)")
ax.set_title("The two halves of soundness"); ax.grid(alpha=0.25); ax.set_xlim(0.82, 1.0); ax.set_ylim(0.68, 1.01)
fig.tight_layout(); fig.savefig("fig_coh_vs_elem.png", dpi=170); fig.savefig("fig_coh_vs_elem.pdf")

# ---- Fig 5: diversity_6 trade-off + per-template ----
fig, ax = plt.subplots(figsize=(7.2, 3.6))
tmpl = ["d1", "d2", "d3", "d4", "d5", "d6"]
sft_s  = [0.90, 0.78, 0.84, 0.82, 0.65, 0.63]
dpo_s  = [1.00, 0.89, 0.97, 0.88, 0.91, 0.56]
grpo_s = [0.99, 0.97, 0.91, 0.99, 0.91, 0.71]
w = 0.26; xx = np.arange(6)
ax.bar(xx - w, sft_s, w, color="#2a9d5c", label="SFT"); ax.bar(xx, dpo_s, w, color="#7a5cc2", label="SFT → DPO"); ax.bar(xx + w, grpo_s, w, color="#d4552a", label="SFT → GRPO")
ax.set_xticks(xx); ax.set_xticklabels(["1P·1D\n1 claim", "1P·2D\n1 claim", "1P·1D\n2 claims", "2P·1D\n1 claim", "2P·1D\n2 claims", "2P·2D\n2 claims"], fontsize=7.5)
ax.set_ylabel("soundness"); ax.set_ylim(0, 1.05); ax.set_title("Soundness by diversity template — the multi-party cases are where the branches differ")
ax.legend(loc="lower left"); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig("fig_templates.png", dpi=170); fig.savefig("fig_templates.pdf")
print("saved 5 result figures")
