"""Covers this round's additions without any model calls:
- established diversity metrics (Distinct-n, Self-BLEU) at their extremes
- judge label normalization, the deductive gate logic, and calibration
- every ablation mode's mechanics, and that the router override is always cleared
"""
import pytest

import eval.ablations as A
import eval.judge as J
from eval.metrics import branch_diversity_established, distinct_n, self_bleu
from tot_marl.policy import router as router_mod


# ---------------- diversity ----------------

def test_self_bleu_identical_is_one_and_distinct_is_low():
    same = ["the contract was modified by conduct and waiver applies"] * 3
    diff = ["the clause bars any change so breach is clear",
            "conduct operated as a waiver retractable on notice",
            "causation fails because the buyer could not have profited"]
    assert self_bleu(same) == pytest.approx(1.0)
    assert self_bleu(diff) < 0.3


def test_distinct_n_all_unique_is_one():
    assert distinct_n(["alpha beta gamma", "delta epsilon zeta"], n=2) == 1.0


def test_branch_diversity_established_uses_hypotheses_not_support():
    branches = [
        {"hypothesis": "waiver with reliance required", "support": ["same fact"]},
        {"hypothesis": "waiver with reliance required", "support": ["same fact"]},
    ]
    out = branch_diversity_established(branches)
    assert out["self_bleu"] == pytest.approx(1.0)
    assert out["diversity_1_minus_self_bleu"] == pytest.approx(0.0)
    assert out["n_branches"] == 2


# ---------------- judge: normalization + gate ----------------

def test_normalize_disposition_and_party():
    assert J.normalize_disposition("Reversed and remanded for a new trial") == "reversed_and_remanded"
    assert J.normalize_disposition("Affirm") == "affirmed"
    assert J.normalize_disposition("Reversed") == "reversed"
    assert J.normalize_party("Oller (appellant / plaintiff)") == "appellant"
    assert J.normalize_party("DoorDash (appellee)") == "appellee"


class _FakeJudgement:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_deductive_check_gate_passes_only_when_both_labels_match(monkeypatch):
    def fake_invoke(chain, inputs, retries=2):
        return _FakeJudgement(disposition="reversed_and_remanded", prevailing_party="appellant",
                              posture_framed_as_appeal=True, rationale="r"), 1
    monkeypatch.setattr(J, "invoke_structured", fake_invoke)
    monkeypatch.setattr(J, "get_llm", lambda: _StubLLM())

    labels = {"disposition": "Reversed and remanded", "prevailing_party_on_appeal": "Oller (appellant / plaintiff)"}
    out = J.deductive_check("memo text", labels, "ctx")
    assert out["gate_pass"] is True
    assert out["disposition_match"] and out["party_match"]

    # right disposition, wrong party -> gate fails
    def fake_invoke2(chain, inputs, retries=2):
        return _FakeJudgement(disposition="reversed_and_remanded", prevailing_party="appellee",
                              posture_framed_as_appeal=False, rationale="r"), 1
    monkeypatch.setattr(J, "invoke_structured", fake_invoke2)
    out2 = J.deductive_check("memo text", labels, "ctx")
    assert out2["gate_pass"] is False
    assert out2["posture_framed_as_appeal"] is False


def test_coordination_score_averages_and_counts_calls(monkeypatch):
    def fake_invoke(chain, inputs, retries=2):
        return _FakeJudgement(communication_score=4, communication_rationale="c",
                              planning_score=2, planning_rationale="p"), 1
    monkeypatch.setattr(J, "invoke_structured", fake_invoke)
    monkeypatch.setattr(J, "get_llm", lambda: _StubLLM())
    ep = {"shared_facts": ["[a] f"], "branches": [{"branch_id": "b0", "hypothesis": "h", "status": "active", "score": 0.5}],
          "rollout_log": [{"depth": 0, "action": "advance", "reason": "r"}]}
    out = J.coordination_score(ep)
    assert out["coordination_score"] == 3.0
    assert out["judge_calls"] == 1


def test_calibrate_flags_usability():
    judge = [{"communication_score": 4, "planning_score": 3}, {"communication_score": 2, "planning_score": 5}]
    human_close = [{"communication_score": 4, "planning_score": 3}, {"communication_score": 3, "planning_score": 5}]
    human_far = [{"communication_score": 1, "planning_score": 1}, {"communication_score": 5, "planning_score": 1}]
    assert J.calibrate(judge, human_close)["usable_as_reward"] is True
    assert J.calibrate(judge, human_far)["usable_as_reward"] is False
    assert J.calibrate([], [])["n"] == 0


class _StubLLM:
    """The prompt | llm composition needs a real Runnable on the right-hand side;
    invocation itself is intercepted by the patched invoke_structured."""
    def with_structured_output(self, schema):
        from langchain_core.runnables import RunnableLambda
        return RunnableLambda(lambda x: x)


# ---------------- ablations ----------------

def _state(depth=0, statuses=("active", "active", "active")):
    return {"depth": depth, "branches": [{"branch_id": f"b{i}", "hypothesis": f"h{i}", "support": [], "status": s, "score": None}
                                         for i, s in enumerate(statuses)]}


def test_auto_advance_router_advances_without_pruning():
    d = A.AutoAdvanceRouter().decide(_state())
    assert d.action == "advance"
    assert all(b["status"] == "active" for b in d.updated_branches)
    assert d.llm_calls == 0


def test_random_prune_router_prunes_exactly_one_then_advances():
    r = A.RandomPruneRouter(seed=1)
    d0 = r.decide(_state(depth=0))
    assert d0.action == "continue"
    assert sum(b["status"] == "pruned" for b in d0.updated_branches) == 1
    d1 = r.decide({"depth": 1, "branches": d0.updated_branches})
    assert d1.action == "advance"


def test_merge_slices_collapses_to_one_scout():
    case = {"case_id": "c", "scout_slices": [{"scout_id": "a", "role": "plaintiff_facts", "raw_text": "p"},
                                             {"scout_id": "b", "role": "defendant_facts", "raw_text": "d"}]}
    merged = A.merge_slices(case)
    assert len(merged["scout_slices"]) == 1
    assert "[plaintiff_facts] p" in merged["scout_slices"][0]["raw_text"]
    assert "[defendant_facts] d" in merged["scout_slices"][0]["raw_text"]


def test_run_case_installs_and_clears_router_override(monkeypatch):
    seen = {}

    class _FakeGraph:
        def invoke(self, state):
            seen["override"] = router_mod.get_router()
            return {**state, "shared_facts": [], "branches": [], "depth": 0, "final_answer": "x", "rollout_log": [], "llm_call_count": 0}

    monkeypatch.setattr(A, "build_graph", lambda: _FakeGraph())
    case = {"case_id": "c", "scout_slices": [], "shared_facts": [], "branches": [], "depth": 0,
            "final_answer": None, "rollout_log": [], "llm_call_count": 0}
    A.run_case(case, mode="auto_advance")
    assert isinstance(seen["override"], A.AutoAdvanceRouter)
    assert router_mod._OVERRIDE is None  # cleared afterwards


def test_run_case_single_agent_shape(monkeypatch):
    class _Out:
        final_answer = "one-shot memo"

    monkeypatch.setattr(A, "invoke_structured", lambda chain, inputs, retries=2: (_Out(), 1))
    monkeypatch.setattr(A, "get_llm", lambda: _StubLLM())
    case = {"case_id": "c", "scout_slices": [{"scout_id": "a", "role": "plaintiff_facts", "raw_text": "p"}],
            "shared_facts": [], "branches": [], "depth": 0, "final_answer": None, "rollout_log": [], "llm_call_count": 0}
    out = A.run_case(case, mode="single_agent")
    assert out["final_answer"] == "one-shot memo"
    assert out["branches"] == [] and out["llm_call_count"] == 1


def test_run_case_rejects_unknown_mode():
    with pytest.raises(ValueError):
        A.run_case({"case_id": "c", "scout_slices": []}, mode="nope")


# ---------------- gate granularity (from the Wisconsin FAIL, 2026-10) ----------------

def test_vacated_and_reversed_remanded_share_coarse_category():
    assert J.coarse_disposition("vacated") == J.coarse_disposition("reversed_and_remanded") == "set_aside"
    assert J.coarse_disposition("affirmed") == "stands"
    assert J.coarse_disposition("mixed") == "mixed"


def test_gate_passes_on_vacated_when_truth_is_reversed_and_remanded(monkeypatch):
    def fake_invoke(chain, inputs, retries=2):
        return _FakeJudgement(disposition="vacated", prevailing_party="appellant",
                              posture_framed_as_appeal=True, rationale="r"), 1
    monkeypatch.setattr(J, "invoke_structured", fake_invoke)
    monkeypatch.setattr(J, "get_llm", lambda: _StubLLM())
    labels = {"disposition": "Reversed and remanded for a new trial", "prevailing_party_on_appeal": "Wisconsin Knife Works (appellant / plaintiff)"}
    out = J.deductive_check("memo", labels)
    assert out["disposition_match_fine"] is False     # still reported honestly
    assert out["disposition_match"] is True           # coarse category gates
    assert out["gate_pass"] is True
