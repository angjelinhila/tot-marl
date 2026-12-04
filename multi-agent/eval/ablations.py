"""Ablations: the only way to know whether coordination CAUSES better answers,
rather than co-occurring with them. Each mode removes one thing the full
pipeline does; if task metrics do not drop, that thing was not load-bearing.

    baseline       full pipeline (reference)
    single_agent   ONE prompt, all three slices, straight to a memo. No scouts,
                   no branches, no critic. THE REDUNDANCY TEST: if this matches
                   the holding as often as baseline, the pipeline is redundant.
    merged_slice   one scout sees all three slices concatenated. Isolates
                   whether the ASYMMETRIC split matters or we just benefit
                   from more context.
    auto_advance   Critic always advances after one round (no backtracking,
                   no pruning). Isolates the Critic's routing contribution.
    random_prune   Critic prunes one random branch per round and continues
                   once, then advances. If task metrics hold, the Critic's
                   JUDGMENT is not load-bearing - only the act of pruning is.
    oracle_critic  (not yet) Critic keeps the branch matching the holding -
                   upper bound on routing. Needs the deductive gate wired in.

Every ablation records an episode with its mode, so eval.report can compare
them against baseline on the same case ids. Scores for the causal claim:
  delta(mode) = metric(baseline) - metric(mode), per case, across n >= 10.
"""
import random

from langchain_core.prompts import ChatPromptTemplate

from tot_marl import config
from tot_marl.graph import build_graph
from tot_marl.llm import get_llm, invoke_structured
from tot_marl.policy import router as router_mod
from tot_marl.policy.router import RoutingDecision, RoutingPolicy
from tot_marl.schemas import SynthesisOutput

MODES = ("baseline", "single_agent", "merged_slice", "auto_advance", "random_prune")


# ---------------- substitute routers ----------------

class AutoAdvanceRouter(RoutingPolicy):
    """No judgment: mark everything active at 0.5 and advance immediately."""
    def decide(self, state):
        scored = [{**b, "status": "active", "score": 0.5} for b in state["branches"]]
        return RoutingDecision(action="advance", updated_branches=scored, reason="ablation: auto_advance", llm_calls=0)


class RandomPruneRouter(RoutingPolicy):
    """Prune one random active branch per round; continue once, then advance.
    Mimics the SHAPE of the baseline Critic's behavior with none of its judgment."""
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def decide(self, state):
        branches = [dict(b) for b in state["branches"]]
        active = [b for b in branches if b["status"] == "active"]
        if len(active) > 1:
            victim = self.rng.choice(active)
            victim["status"] = "pruned"
            victim["score"] = 0.0
        for b in branches:
            if b["status"] == "active":
                b["score"] = 0.5
        action = "continue" if state["depth"] == 0 else "advance"
        return RoutingDecision(action=action, updated_branches=branches, reason="ablation: random_prune", llm_calls=0)


# ---------------- single-agent baseline ----------------

_SINGLE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a legal analyst. Below are three accounts of one dispute: the "
     "plaintiff's framing, the defendant's framing, and the controlling law. Decide "
     "how the dispute should resolve and write a short, decisive memo: state the "
     "conclusion, then justify it against the facts and the law. One paragraph."),
    ("human", "{slices}"),
])


def run_single_agent(case_state: dict) -> dict:
    """One model call, no decomposition. Returns a result dict in the same shape
    the graph produces so record_episode and the judges work unchanged."""
    slices = "\n\n".join(f"[{s['role']}]\n{s['raw_text']}" for s in case_state["scout_slices"])
    chain = _SINGLE_PROMPT | get_llm().with_structured_output(SynthesisOutput)
    result, calls = invoke_structured(chain, {"slices": slices})
    return {
        **case_state,
        "shared_facts": [],
        "branches": [],
        "depth": 0,
        "final_answer": result.final_answer,
        "rollout_log": [{"depth": 0, "action": "single_agent", "reason": "ablation: no decomposition"}],
        "llm_call_count": calls,
    }


# ---------------- case transforms ----------------

def merge_slices(case_state: dict) -> dict:
    merged = "\n\n".join(f"[{s['role']}] {s['raw_text']}" for s in case_state["scout_slices"])
    return {**case_state, "scout_slices": [{"scout_id": "scout-merged", "role": "merged_record", "raw_text": merged}]}


# ---------------- entry point ----------------

def run_case(case_state: dict, mode: str = "baseline") -> dict:
    """Run one case under one mode. Always clears the router override after."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    if mode == "single_agent":
        return run_single_agent(case_state)

    state = merge_slices(case_state) if mode == "merged_slice" else case_state
    override = {"auto_advance": AutoAdvanceRouter(), "random_prune": RandomPruneRouter()}.get(mode)
    router_mod.set_router_override(override)
    try:
        return build_graph().invoke(state)
    finally:
        router_mod.set_router_override(None)


# ---------------- configurable execution (for the learned policy) ----------------
#
# run_case() above takes a fixed MODE name - that is the ablation study's
# vocabulary. The learned policy instead emits a RunConfig (see
# tot_marl/policy/actions.py), which varies branch count and depth as well, so
# it needs an entry point that applies those at runtime.

class ConfigRouter(RoutingPolicy):
    """Critic behaviour under a RunConfig: score always; prune only if allowed;
    advance once the configured depth budget is spent."""

    def __init__(self, cfg, inner: RoutingPolicy = None):
        self.cfg = cfg
        from tot_marl.policy.router import LLMRouter
        self.inner = inner or LLMRouter()

    def decide(self, state):
        d = self.inner.decide(state)
        branches = d.updated_branches
        if not self.cfg.prune:
            branches = [{**b, "status": "active"} for b in branches]
        action = "advance" if state["depth"] >= self.cfg.max_depth else d.action
        return RoutingDecision(action=action, updated_branches=branches, reason=f"[cfg {self.cfg.name}] {d.reason}",
                               llm_calls=d.llm_calls)


def run_config(case_state: dict, cfg) -> dict:
    """Execute one case under an arbitrary RunConfig."""
    if not cfg.decompose:
        return run_single_agent(case_state)

    state = case_state if cfg.split_slices else merge_slices(case_state)
    prev_branches = config.NUM_INITIAL_BRANCHES
    config.NUM_INITIAL_BRANCHES = cfg.n_branches          # read by reasoner.expand_branches
    router_mod.set_router_override(ConfigRouter(cfg))
    try:
        return build_graph().invoke(state)
    finally:
        router_mod.set_router_override(None)
        config.NUM_INITIAL_BRANCHES = prev_branches
