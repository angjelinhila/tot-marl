"""The action space pi_phi learns over: WHICH CONFIGURATION to run on a case.

The ablation results (2026-10-29) made the case for this. On curated inputs:
single_agent scored 0.67/0.83 on the checklist at 1 call; the full pipeline
0.67/0.67 at 8-17 calls; merged_slice collapsed to 0.17/0.17; random_prune was
0.00 on one case and 0.83 on the other. Configuration dominates, and the best
configuration is not the same for every case. So the decision worth learning is
not "prune or continue" inside one fixed pipeline - it is how much machinery to
spend on this case at all, up to and including none.

Each action is a RunConfig the environment can execute directly. "no_decompose"
is a first-class action: a policy that learns to pick it is learning something
true about the task, not failing.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    name: str
    decompose: bool          # False -> one call, no scouts/branches/critic
    split_slices: bool       # True -> asymmetric scouts; False -> one merged scout
    n_branches: int          # Tree-of-Thought width (0 when not decomposing)
    max_depth: int           # backtrack budget; 0 = advance after the first pass
    prune: bool              # may the Critic prune, or only score?
    description: str


# Ordered; the index is the action id the policy emits.
ACTIONS: tuple[RunConfig, ...] = (
    RunConfig("no_decompose", False, False, 0, 0, False,
              "One call over all slices. The cheapest action and, on curated inputs, a strong one."),
    RunConfig("split_shallow", True, True, 3, 0, False,
              "Asymmetric scouts, 3 branches, advance immediately, no pruning. Buys coverage without search cost."),
    RunConfig("split_prune", True, True, 3, 0, True,
              "As above but the Critic may prune before Synthesis."),
    RunConfig("split_deep", True, True, 3, 2, True,
              "Full pipeline: scouts, 3 branches, pruning, up to 2 backtrack rounds. The most expensive action."),
    RunConfig("split_narrow", True, True, 2, 1, True,
              "Two branches, one backtrack round. A middle option."),
    RunConfig("merged_deep", True, False, 3, 1, True,
              "Pipeline WITHOUT the asymmetric split - one merged scout. Kept as a learnable control: "
              "it scored 0.17 in ablation, so a working policy should learn to avoid it."),
)

ACTION_NAMES = tuple(a.name for a in ACTIONS)
N_ACTIONS = len(ACTIONS)


def by_name(name: str) -> RunConfig:
    for a in ACTIONS:
        if a.name == name:
            return a
    raise KeyError(f"unknown action {name!r}; choose from {ACTION_NAMES}")
