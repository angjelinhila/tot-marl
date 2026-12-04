"""The exact failure from the first real pilot run (2026-10): the Critic
returned `verdicts` as a JSON string instead of a list. These tests pin the
fix - transparent decoding of stringified list fields, plus retry on
genuinely malformed output - with no model calls.
"""
import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from tot_marl.llm import invoke_structured
from tot_marl.schemas import CriticOutput, ExtractedFacts, ReasonerOutput


def test_critic_output_accepts_stringified_verdicts_list():
    # This is the shape that actually came back from the model and crashed the run.
    stringified = '[{"branch_id": "b0", "status": "pruned", "score": 0.2, "reason": "weak"}]'
    out = CriticOutput(verdicts=stringified, action="advance", reason="done")
    assert len(out.verdicts) == 1
    assert out.verdicts[0].branch_id == "b0"
    assert out.verdicts[0].status == "pruned"


def test_critic_output_still_accepts_a_real_list():
    out = CriticOutput(
        verdicts=[{"branch_id": "b1", "status": "active", "score": 0.8, "reason": "ok"}],
        action="continue",
        reason="r",
    )
    assert out.verdicts[0].score == 0.8


def test_facts_and_support_also_decode_stringified_lists():
    f = ExtractedFacts(facts='["fact one", "fact two"]')
    assert f.facts == ["fact one", "fact two"]
    r = ReasonerOutput(hypothesis="H", support='["a", "b"]')
    assert r.support == ["a", "b"]


def test_genuinely_malformed_string_still_fails_validation():
    # Not valid JSON -> left as a string -> pydantic rejects it. This is what
    # should trigger a retry rather than silently accepting garbage.
    with pytest.raises(ValidationError):
        CriticOutput(verdicts='[{"branch_id": "b0", broken', action="advance", reason="r")


class _FlakyChain:
    """Fails N times with a validation error, then succeeds."""

    def __init__(self, fail_times):
        self.fail_times = fail_times
        self.calls = 0

    def invoke(self, inputs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise OutputParserException("malformed")
        return {"ok": True}


def test_invoke_structured_retries_and_reports_real_attempt_count():
    chain = _FlakyChain(fail_times=1)
    result, attempts = invoke_structured(chain, {}, retries=2)
    assert result == {"ok": True}
    assert attempts == 2          # one failure + one success = 2 real model calls
    assert chain.calls == 2


def test_invoke_structured_succeeds_first_try_reports_one_call():
    chain = _FlakyChain(fail_times=0)
    result, attempts = invoke_structured(chain, {}, retries=2)
    assert attempts == 1


def test_invoke_structured_gives_up_after_retries_exhausted():
    chain = _FlakyChain(fail_times=10)
    with pytest.raises(OutputParserException):
        invoke_structured(chain, {}, retries=2)
    assert chain.calls == 3       # 1 initial + 2 retries, then stop


def test_reasoner_output_tolerates_missing_support():
    # Seen on the synthetic case (2026-10): model omitted `support` entirely after
    # being told its route might be "unsupported". Omission must not crash a run.
    out = ReasonerOutput(hypothesis="H only")
    assert out.support == []


# --- wrapper-key slip (2026-10-29): payload nested under {'parameter': {...}} ---

def test_judge_schema_unwraps_parameter_wrapper():
    from eval.judge import RationaleJudgement
    wrapped = {"parameter": {"route": "majority", "doctrinal_match": 4, "issue_coverage": 4,
                             "precedent_handling": 3, "legal_errors": [], "rationale": "r"}}
    out = RationaleJudgement.model_validate(wrapped)
    assert out.route == "majority" and out.doctrinal_match == 4


def test_node_schema_unwraps_wrapper_and_still_decodes_stringified_list():
    # both slips at once: wrapper key AND a JSON-string list inside it
    out = CriticOutput.model_validate({"input": {"verdicts": '[{"branch_id":"b0","status":"active","score":0.5,"reason":"r"}]',
                                                 "action": "advance", "reason": "ok"}})
    assert out.verdicts[0].branch_id == "b0"


def test_unwrapper_leaves_legitimate_single_field_payloads_alone():
    # SynthesisOutput has exactly one field; a plain payload must NOT be mangled
    from tot_marl.schemas import SynthesisOutput
    assert SynthesisOutput.model_validate({"final_answer": "memo"}).final_answer == "memo"


def test_unwrapper_ignores_unknown_single_key_without_model_fields():
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ExtractedFacts.model_validate({"something_else": {"unrelated": 1}})
