"""Learning curves from the four training runs. Reads curves.txt (TRL log dicts)."""
import ast
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

runs = {}; cur = None
for line in open("/mnt/user-data/uploads/curves.txt"):
    line = line.strip()
    if line.startswith("###"): cur = line[4:].strip(); runs[cur] = []
    elif line.startswith("{"): runs[cur].append(ast.literal_eval(line))

p1 = runs["p1_grpo_label"]; ab = runs["abl_grpo_soundness"]
v = runs["p2_sft_then_dpo"]; split = next(i for i, d in enumerate(v) if "rewards/margins" in d)
sft, dpo = v[:split], v[split:]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8})
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))

# (a) GRPO rewards, both runs
ax = axes[0, 0]
st = np.arange(1, 21) * 5
ax.plot(st, [d["reward"] for d in p1], "o-", ms=3, lw=1.2, color="#2a7fd4", label="Phase 1: GRPO on verdict label")
ax.plot(st, [d["reward"] for d in ab], "s-", ms=3, lw=1.2, color="#d4552a", label="Ablation: GRPO on soundness (from SFT)")
ax.axhline(np.mean([d["reward"] for d in p1]), color="#2a7fd4", ls=":", lw=0.8)
ax.axhline(np.mean([d["reward"] for d in ab]), color="#d4552a", ls=":", lw=0.8)
ax.set_xlabel("GRPO step"); ax.set_ylabel("mean group reward"); ax.set_title("(a) GRPO training reward: no trend, high batch variance")
ax.set_ylim(0, 1.05); ax.legend(loc="lower left"); ax.grid(alpha=0.25)
ax2 = ax.twinx()
ax2.bar(st - 1.2, [d["frac_reward_zero_std"] for d in p1], width=2.2, alpha=0.18, color="#2a7fd4")
ax2.bar(st + 1.2, [d["frac_reward_zero_std"] for d in ab], width=2.2, alpha=0.18, color="#d4552a")
ax2.set_ylabel("fraction of groups with zero reward variance (bars)", fontsize=7.5); ax2.set_ylim(0, 1.05)

# (b) truncation during RL
ax = axes[0, 1]
ax.plot(st, [d["completions/clipped_ratio"] for d in p1], "o-", ms=3, lw=1.2, color="#2a7fd4", label="Phase 1 (label)")
ax.plot(st, [d["completions/clipped_ratio"] for d in ab], "s-", ms=3, lw=1.2, color="#d4552a", label="Ablation (soundness)")
ax.set_xlabel("GRPO step"); ax.set_ylabel("fraction of completions truncated at 400 tokens")
ax.set_title("(b) Truncation inside RL training (400-token cap)")
ax.set_ylim(0, 0.5); ax.legend(); ax.grid(alpha=0.25)

# (c) SFT
ax = axes[1, 0]
ss = np.arange(1, len(sft) + 1) * 5
ax.plot(ss, [d["loss"] for d in sft], lw=1.2, color="#2a9d5c", label="loss")
ax.set_xlabel("SFT step"); ax.set_ylabel("cross-entropy loss"); ax.set_title(f"(c) SFT on 6,635 sound self-samples, 1 epoch ({len(sft)*5} steps)")
ax.grid(alpha=0.25); ax.legend(loc="center right")
ax2 = ax.twinx(); ax2.plot(ss, [d["mean_token_accuracy"] for d in sft], lw=1.0, color="#7a5cc2", ls="--", label="token accuracy")
ax2.set_ylabel("mean token accuracy"); ax2.set_ylim(0.7, 1.0); ax2.legend(loc="lower right")

# (d) DPO
ax = axes[1, 1]
ds = np.arange(1, len(dpo) + 1) * 5
ax.plot(ds, [d["loss"] for d in dpo], "o-", ms=4, lw=1.2, color="#2a9d5c", label="DPO loss")
ax.set_xlabel("DPO step"); ax.set_ylabel("DPO loss"); ax.set_title(f"(d) DPO on 264 pairs, 1 epoch ({len(dpo)*5} steps)")
ax.grid(alpha=0.25); ax.legend(loc="upper right")
ax2 = ax.twinx()
ax2.plot(ds, [d["rewards/margins"] for d in dpo], "s--", ms=4, lw=1.0, color="#d4552a", label="reward margin (chosen − rejected)")
ax2.plot(ds, [d["rewards/accuracies"] for d in dpo], "^--", ms=4, lw=1.0, color="#7a5cc2", label="pair accuracy")
ax2.set_ylabel("margin  /  accuracy"); ax2.legend(loc="center right")

fig.suptitle("Training dynamics across the four runs", fontsize=11, y=0.995)
fig.tight_layout()
fig.savefig("fig_learning_curves.png", dpi=170); fig.savefig("fig_learning_curves.pdf")
print("saved fig_learning_curves")
