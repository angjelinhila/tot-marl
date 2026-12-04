"""Environments the trainer runs rollouts against.

Two of them, for a reason. A learning curve on real data is only believable if
the optimizer has first been shown to find a known answer: if GRPO cannot
recover a planted optimum in a simulator, a flat curve on real data tells you
nothing about the task. So:

  SimulatedEnvironment - reward is a known function of (features, action) with a
      CONTEXTUAL optimum: short inputs are best served by no_decompose, long
      inputs by split_deep. Free, instant, and the correct answer is known, so
      it tests the optimizer itself.

  RealEnvironment - runs the actual pipeline under the chosen configuration and
      scores it with the deductive gate and the checklist. Costs API calls.

Both return the same EpisodeResult, so eval/train.py is identical for each.
"""
import random
from dataclasses import dataclass, field
from typing import Optional

from tot_marl.policy.actions import ACTIONS, RunConfig


@dataclass
class EpisodeResult:
    reward: float
    # task axis
    gate_pass: Optional[bool] = None
    checklist_score: Optional[float] = None
    calls: int = 0
    # cooperation axis (None when the chosen action did not decompose)
    coordination_score: Optional[float] = None
    distinct_theories: Optional[int] = None
    source_gini: Optional[float] = None
    decomposed: bool = False
    raw: dict = field(default_factory=dict)


def compute_reward(gate_pass: bool, checklist_score: float, calls: int, lam: float = 0.01) -> float:
    """R = 1[gate] x (checklist - lambda * calls).

    The gate is categorical and external (the court's actual disposition), so it
    cannot be gamed from inside the pipeline. The checklist is the abductive
    target. The cost term is what makes "spend 17 calls to land in the same
    place" worse than "spend 1" - without it the policy is indifferent to
    configuration, which is the whole question. lambda = 0.01 makes 10 extra
    calls cost 0.10 of checklist score: enough to break ties, not enough to
    override a real quality difference.
    """
    if not gate_pass:
        return 0.0
    return max(0.0, checklist_score - lam * calls)


class SimulatedEnvironment:
    """Planted contextual optimum, for validating the optimizer.

    Ground truth: cases with log_total_chars above the threshold are "hard" and
    genuinely benefit from decomposition; short cases do not. merged_deep is
    always poor (mirrors the real 0.17 ablation result). Noise is added so the
    problem is not trivially separable.
    """

    LONG_FEATURE_IDX = 1  # log_total_chars

    def __init__(self, seed: int = 0, noise: float = 0.08, threshold: float = 0.75):
        self.rng = random.Random(seed)
        self.noise = noise
        self.threshold = threshold

    def _quality(self, cfg: RunConfig, is_long: bool) -> float:
        if not cfg.decompose:
            return 0.55 if is_long else 0.85      # one call: great on short, mediocre on long
        if not cfg.split_slices:
            return 0.20                            # merged: bad everywhere, as observed
        base = 0.80 if is_long else 0.70           # splitting helps on long inputs
        base += 0.05 if cfg.prune else 0.0
        base += 0.05 if cfg.max_depth > 0 and is_long else 0.0
        return min(base, 0.95)

    def run(self, case_state: dict, action: int, x) -> EpisodeResult:
        cfg = ACTIONS[action]
        is_long = float(x[self.LONG_FEATURE_IDX]) >= self.threshold
        q = self._quality(cfg, is_long) + self.rng.gauss(0, self.noise)
        q = min(max(q, 0.0), 1.0)
        calls = 1 if not cfg.decompose else (len(case_state.get("scout_slices") or [1])
                                             + cfg.n_branches * (1 + cfg.max_depth) + 1 + cfg.max_depth + 1)
        gate = q > 0.35
        return EpisodeResult(
            reward=compute_reward(gate, q, calls),
            gate_pass=gate, checklist_score=round(q, 3), calls=calls,
            coordination_score=round(2.5 + 2.5 * q, 2) if cfg.decompose else None,
            distinct_theories=max(1, round(cfg.n_branches * q)) if cfg.decompose else None,
            source_gini=round(0.3 * (1 - q), 3) if cfg.decompose and cfg.split_slices else None,
            decomposed=cfg.decompose,
            raw={"is_long": is_long, "config": cfg.name},
        )

    def optimal_action(self, x) -> int:
        """The planted answer, for scoring the optimizer."""
        is_long = float(x[self.LONG_FEATURE_IDX]) >= self.threshold
        best, best_q = 0, -1.0
        for i, cfg in enumerate(ACTIONS):
            q = self._quality(cfg, is_long)
            calls = 1 if not cfg.decompose else 3 + cfg.n_branches * (1 + cfg.max_depth) + cfg.max_depth + 2
            r = compute_reward(True, q, calls)
            if r > best_q:
                best, best_q = i, r
        return best


class RealEnvironment:
    """Runs the real pipeline under the chosen configuration and scores it."""

    def __init__(self, case_files: dict, judge: bool = True):
        self.case_files = case_files     # case_id -> parsed case json (for ground truth + checklist)
        self.judge = judge

    def run(self, case_state: dict, action: int, x) -> EpisodeResult:
        from tot_marl.policy.actions import ACTIONS as _A
        from .ablations import run_config
        from . import judge as J

        cfg = _A[action]
        result = run_config(case_state, cfg)
        meta = self.case_files[case_state["case_id"]]
        gt = meta.get("ground_truth") or {}
        ctx = f"{meta.get('jurisdiction','')}. {meta.get('procedural_posture','')}"

        gate_pass, checklist = None, None
        if self.judge and gt.get("deductive"):
            gate_pass = J.deductive_check(result["final_answer"], gt["deductive"], ctx)["gate_pass"]
        if self.judge and (gt.get("inductive") or {}).get("checklist"):
            checklist = J.checklist_match(result["final_answer"], gt["inductive"]["checklist"])["checklist_score"]

        coord = theories = gini = None
        if cfg.decompose and result.get("branches"):
            if self.judge:
                coord = J.coordination_score({"shared_facts": result["shared_facts"], "branches": result["branches"],
                                              "rollout_log": result["rollout_log"]})["coordination_score"]
                theories = J.distinct_theories(result["branches"])["distinct_theories"]
            from .metrics import branch_support_gini
            gini = branch_support_gini(result["branches"], result["shared_facts"])

        calls = result.get("llm_call_count", 0)
        return EpisodeResult(
            reward=compute_reward(bool(gate_pass), checklist if checklist is not None else 0.0, calls),
            gate_pass=gate_pass, checklist_score=checklist, calls=calls,
            coordination_score=coord, distinct_theories=theories, source_gini=gini,
            decomposed=cfg.decompose, raw={"config": cfg.name, "final_answer": result["final_answer"]},
        )
