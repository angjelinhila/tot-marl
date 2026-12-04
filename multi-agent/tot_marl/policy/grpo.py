"""GRPO (Shao et al. 2024, DeepSeekMath) over the configuration policy.

Why GRPO and not PPO/MAPPO, restated concretely for this setup: the reward
arrives once, at the end of an episode, after the memo is judged. There is no
dense per-step signal and no value network worth fitting on a pilot-sized case
set. GRPO replaces the critic with the GROUP: sample N configurations for the
same case, and judge each one relative to the mean of its own group. The case's
intrinsic difficulty cancels out, which is what makes it work when some cases
are simply harder than others.

    A_i = (R_i - mean(R)) / (std(R) + eps)
    theta <- theta + lr * sum_i A_i * grad_log_pi(a_i | x)

One deviation from the paper worth noting: no KL term against a reference
policy. The paper needs it to keep a language model from drifting off-
distribution; a 36-parameter softmax over six fixed configurations has nowhere
to drift to. Entropy regularization is used instead to stop premature collapse
onto one action.
"""
from dataclasses import dataclass

import numpy as np

from .learned import LinearSoftmaxPolicy


@dataclass
class Rollout:
    x: np.ndarray        # features
    action: int
    reward: float


def group_advantages(rewards: list[float], eps: float = 1e-8) -> np.ndarray:
    r = np.asarray(rewards, dtype=float)
    if len(r) < 2 or r.std() < eps:
        # Every sample in the group scored the same - no signal, no update.
        return np.zeros_like(r)
    return (r - r.mean()) / (r.std() + eps)


def grpo_step(policy: LinearSoftmaxPolicy, groups: list[list[Rollout]], lr: float = 0.5,
              entropy_coef: float = 0.01) -> dict:
    """One update from one or more groups (each group = N rollouts of one case)."""
    grad = np.zeros_like(policy.theta)
    n_rollouts = 0
    advs: list[float] = []

    for group in groups:
        if not group:
            continue
        adv = group_advantages([r.reward for r in group])
        advs.extend(adv.tolist())
        for a_i, roll in zip(adv, group):
            grad += a_i * policy.grad_log_prob(roll.x, roll.action)
            n_rollouts += 1

    if n_rollouts:
        grad /= n_rollouts

    # Entropy bonus: push probabilities toward uniform a little, so the policy
    # does not collapse onto whichever action happened to win the first group.
    if entropy_coef:
        ent_grad = np.zeros_like(policy.theta)
        for group in groups:
            for roll in group:
                p = policy.probs(roll.x)
                # d/dtheta H(p) = -outer(x, p * (log p + H))
                logp = np.log(np.clip(p, 1e-12, None))
                H = float(-(p * logp).sum())
                ent_grad += -np.outer(roll.x, p * (logp + H))
        if n_rollouts:
            ent_grad /= n_rollouts
        grad += entropy_coef * ent_grad

    policy.theta += lr * grad
    return {
        "n_rollouts": n_rollouts,
        "grad_norm": float(np.linalg.norm(grad)),
        "advantage_mean": float(np.mean(advs)) if advs else 0.0,
        "advantage_std": float(np.std(advs)) if advs else 0.0,
    }
