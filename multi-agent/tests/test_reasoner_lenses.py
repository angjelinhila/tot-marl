"""Lens assignment: each initial branch gets a different route; extensions keep theirs."""
from tot_marl import config
from tot_marl.nodes.reasoner import LENSES, expand_branches


def test_each_initial_branch_gets_a_distinct_lens():
    state = {"depth": 0, "shared_facts": ["[a] f"], "branches": []}
    sends = expand_branches(state)
    lenses = [s.arg["lens"] for s in sends]
    assert len(sends) == config.NUM_INITIAL_BRANCHES
    assert len(set(lenses)) == min(config.NUM_INITIAL_BRANCHES, len(LENSES))
    assert lenses[0] == LENSES[0]


def test_extension_sends_carry_no_lens_and_only_active_branches():
    state = {"depth": 1, "shared_facts": ["[a] f"], "branches": [
        {"branch_id": "b0", "hypothesis": "h", "support": [], "status": "active", "score": 0.6},
        {"branch_id": "b1", "hypothesis": "h", "support": [], "status": "pruned", "score": 0.1},
    ]}
    sends = expand_branches(state)
    assert len(sends) == 1
    assert sends[0].arg["parent_branch"]["branch_id"] == "b0"
    assert "lens" not in sends[0].arg
