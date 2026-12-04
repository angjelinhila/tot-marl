"""Structured-output schemas, one per node that talks to a model.

Robustness note: tool-calling structured output occasionally comes back with
a list field double-encoded as a JSON *string* ('[{"branch_id": ...}]' instead
of an actual list). It's a stochastic formatting slip, not a reasoning error,
and it first bit us on the real Wisconsin Knife Works pilot run (2026-10).
`_decode_if_json_string` fixes the clean case transparently; genuinely
malformed output still fails validation, which llm.invoke_structured then
retries (see llm.py).
"""
import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_WRAPPER_KEYS = {"parameter", "parameters", "input", "inputs", "args", "arguments", "properties", "data", "output", "result", "response"}


class RobustModel(BaseModel):
    """BaseModel that tolerates the two structured-output slips we have seen in
    real runs: (1) a list field double-encoded as a JSON string (handled per
    field below), and (2) the whole payload nested under a wrapper key such as
    {'parameter': {...}} - seen 2026-10-29 on RationaleJudgement, where every
    retry produced the same shape so retrying could not recover.

    The unwrapper is conservative: it only unwraps a dict with exactly one key
    when that key is a known wrapper name OR the inner dict contains at least
    one of this model's own field names. A JSON string in that position is
    decoded first."""

    @model_validator(mode="before")
    @classmethod
    def _unwrap_wrapper(cls, value):
        if isinstance(value, dict) and len(value) == 1:
            (k, inner), = value.items()
            if isinstance(inner, str):
                try:
                    inner = json.loads(inner)
                except json.JSONDecodeError:
                    return value
            if isinstance(inner, dict) and (k in _WRAPPER_KEYS or any(f in inner for f in cls.model_fields)):
                return inner
        return value


def _decode_if_json_string(value):
    """If a list-typed field arrived as a JSON string, decode it. Anything that
    isn't a string passes through untouched; a string that isn't valid JSON is
    returned as-is so pydantic produces a normal validation error (-> retry)."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


class ExtractedFacts(RobustModel):
    facts: list[str] = Field(description="3-8 atomic factual claims asserted by this source, each a self-contained sentence, in your own words.")

    @field_validator("facts", mode="before")
    @classmethod
    def _coerce_facts(cls, v):
        return _decode_if_json_string(v)


class ReasonerOutput(RobustModel):
    hypothesis: str = Field(description="One coherent legal hypothesis for how the dispute resolves.")
    support: list[str] = Field(default_factory=list, description="Facts (quoted verbatim from the provided list) that bear on this hypothesis. Empty list if none genuinely do - never omit the field.")

    @field_validator("support", mode="before")
    @classmethod
    def _coerce_support(cls, v):
        return _decode_if_json_string(v)


class BranchVerdict(RobustModel):
    branch_id: str
    status: Literal["active", "pruned"]
    score: float = Field(ge=0, le=1)
    reason: str


class CriticOutput(RobustModel):
    verdicts: list[BranchVerdict]
    action: Literal["advance", "continue"]
    reason: str

    @field_validator("verdicts", mode="before")
    @classmethod
    def _coerce_verdicts(cls, v):
        return _decode_if_json_string(v)


class SynthesisOutput(RobustModel):
    final_answer: str
