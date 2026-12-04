import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5})
arms = ["Claude\nzero-shot", "Qwen\nzero-shot", "Phase 1\nGRPO label", "Phase 2\nSFT", "SFT →\nDPO", "SFT →\nGRPO"]
H = dict(correct=[28,20,19,19,21,20], sound=[21,12,11,12,12,13], n=31)
D = dict(correct=[550,460,507,533,543,535], sound=[550,347,362,426,478,503], n=550)
G, O, R = "#3fb37f", "#e0a040", "#d9534f"
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
for ax, (title, d) in zip(axes, [("hearsay  (n = 31)  —  judgment", H), ("diversity  (n = 550)  —  procedure", D)]):
    n = d["n"]; s = np.array(d["sound"])/n; u = (np.array(d["correct"]) - np.array(d["sound"]))/n; w = 1 - s - u
    x = np.arange(6)
    ax.bar(x, s, color=G); ax.bar(x, u, bottom=s, color=O); ax.bar(x, w, bottom=s+u, color=R)
    for i in range(6):
        ax.text(i, s[i]/2, f"{s[i]:.2f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if u[i] > 0.05: ax.text(i, s[i]+u[i]/2, f"{u[i]:.2f}", ha="center", va="center", fontsize=8.5)
        if w[i] > 0.06: ax.text(i, s[i]+u[i]+w[i]/2, f"{w[i]:.2f}", ha="center", va="center", fontsize=8, color="white")
    ax.axvline(0.5, color="gray", ls=":", lw=0.8); ax.axvline(3.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(arms, fontsize=8); ax.set_ylim(0, 1.0); ax.set_title(title)
axes[0].set_ylabel("fraction of completions")
fig.legend(handles=[plt.Rectangle((0,0),1,1,color=c) for c in (G,O,R)],
           labels=["sound", "correct but unsound (right verdict, wrong premise)", "wrong verdict"],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Three cells by task: the frontier model and every training stage", fontsize=11)
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
fig.savefig("fig_cells_by_task.png", dpi=170); fig.savefig("fig_cells_by_task.pdf"); print("saved")
