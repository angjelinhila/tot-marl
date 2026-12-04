"""LLM-judge metrics. Three things live here, all costing one model call each:

1. coordination_score   - MultiAgentBench's Coordination Score (Zhu et al. 2025,
                          arXiv:2503.01935): Communication (1-5) and Planning
                          (1-5), averaged. They validated the judge against six
                          human raters; we must do the same before this is ever
                          used as reward (see calibrate() at the bottom).
2. distinct_theories    - the semantic diversity measure: how many genuinely
                          different legal theories the branches contain, and
                          which branches share one. Lexical metrics (Self-BLEU,
                          Distinct-n in metrics.py) miss paraphrases of a single
                          theory, which is exactly our observed failure mode.
3. deductive_check      - the GATE: extract disposition and prevailing party
                          from the memo and compare to ground_truth.deductive.
                          Categorical; no credit for a wrong label however good
                          the reasoning.

Every rubric below tells the judge to score substance, not length, because a
judge that rewards verbosity is a judge the policy will learn to flatter.
"""
from typing import Literal, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, field_validator

from tot_marl.schemas import RobustModel

from tot_marl.llm import get_llm, invoke_structured


# ----------------------------- schemas -----------------------------

class CoordinationJudgement(RobustModel):
    communication_score: int = Field(ge=1, le=5, description="1-5. Relevance, non-redundancy and completeness of what the Scouts shared, and whether downstream agents actually used it.")
    communication_rationale: str
    planning_score: int = Field(ge=1, le=5, description="1-5. Whether the Critic's prunes and backtracks were justified by the record, and whether the search was allocated sensibly.")
    planning_rationale: str


class TheoryJudgement(RobustModel):
    distinct_theories: int = Field(ge=0, description="Number of genuinely different legal theories among the branches. Paraphrases or variants on one element of the same theory count as ONE.")
    theory_groups: list[list[str]] = Field(description="Branch ids grouped by shared theory, e.g. [['b0','b2'],['b1']].")
    rationale: str


Disposition = Literal["affirmed", "reversed", "reversed_and_remanded", "vacated", "dismissed", "mixed", "unclear"]
Party = Literal["appellant", "appellee", "mixed", "unclear"]


class DeductiveJudgement(RobustModel):
    disposition: Disposition = Field(description="The disposition the memo actually reaches or recommends, as a category. 'vacated' = judgment set aside; 'reversed_and_remanded' = reversed and sent back. If the memo says the verdict/judgment should be vacated AND remanded for a new trial, choose whichever word the memo uses, but set it - do not choose 'mixed' for that.")
    prevailing_party: Party = Field(description="PROCEDURAL winner of the appeal, NOT the eventual winner of the case: 'appellant' if the memo would disturb the lower court's ruling in the appellant's favor (reverse, vacate, remand for new trial), 'appellee' if it would leave the ruling standing (affirm). A remand for a new trial counts as the APPELLANT prevailing even though the case is not over. Use 'mixed' only when the memo affirms some rulings and reverses others.")
    posture_framed_as_appeal: bool = Field(description="True if the memo treats the matter as an appellate question (reviewing a lower court's ruling), false if it frames it as a trial-level motion or first-instance decision.")
    rationale: str


# ----------------------------- prompts -----------------------------

_COORD_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are grading the COORDINATION of a multi-agent legal-reasoning run, not "
     "whether its answer is right. Score two things on a 1-5 scale, following "
     "MultiAgentBench's rubric.\n\n"
     "COMMUNICATION: did the Scouts put relevant, non-redundant, complete facts on "
     "the shared blackboard, and did the Reasoner and Critic actually use facts from "
     "ALL sources rather than one party's framing? 5 = every source used, no padding, "
     "nothing material missing. 1 = one-sided, redundant, or key facts dropped.\n\n"
     "PLANNING: were the Critic's decisions - which branches to prune, whether to "
     "backtrack, when to advance - justified by the record? 5 = every prune has a real "
     "reason visible in the branches, no round was wasted, advancing happened when "
     "genuine alternatives were exhausted. 1 = arbitrary prunes, pointless rounds, or "
     "premature advance.\n\n"
     "Score substance, not length. Longer or more confident text is not better."),
    ("human",
     "SHARED FACTS (tagged by source):\n{facts}\n\nBRANCHES:\n{branches}\n\n"
     "CRITIC DECISIONS BY ROUND:\n{rollout}"),
])

_THEORY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a legal analyst. Below are hypotheses proposed in parallel about how "
     "one dispute resolves. Count how many GENUINELY DISTINCT legal theories they "
     "contain. Two hypotheses are the same theory if they rely on the same doctrinal "
     "route to the result and differ only in wording, emphasis, or how they resolve "
     "one element of that route (e.g. three variants of 'waiver, but reliance is "
     "disputed' are ONE theory). Different doctrines, different controlling rules, "
     "or different dispositive questions are different theories."),
    ("human", "BRANCHES:\n{branches}"),
])

_DEDUCTIVE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Read the legal memo and extract, as categories, what it concludes. Do not judge "
     "whether it is right. 'appellant' means the party that brought the appeal. "
     "prevailing_party is the PROCEDURAL winner of the appeal: whoever's appellate "
     "position the memo adopts. Reversing, vacating, or remanding for a new trial means "
     "the appellant prevailed on appeal even if the case is not finally decided. If the "
     "memo does not treat the matter as an appeal, infer the party it favors and set "
     "posture_framed_as_appeal to false."),
    ("human", "CASE CONTEXT: {context}\n\nMEMO:\n{memo}"),
])


# ----------------------------- helpers -----------------------------

def _fmt_branches(branches: list[dict]) -> str:
    return "\n\n".join(
        f"[{b['branch_id']}] status={b.get('status')} score={b.get('score')}\n{b.get('hypothesis', '')}"
        for b in branches
    )


def _fmt_rollout(rollout_log: list[dict]) -> str:
    return "\n".join(f"depth {r.get('depth')}: {r.get('action')} - {r.get('reason')}" for r in rollout_log) or "(none)"


def normalize_disposition(label: str) -> Disposition:
    """Map a free-text ground-truth disposition to the judge's categories."""
    s = (label or "").lower()
    if "reversed" in s and "remand" in s:
        return "reversed_and_remanded"
    if "reversed" in s:
        return "reversed"
    if "vacat" in s:
        return "vacated"
    if "affirm" in s:
        return "affirmed"
    if "dismiss" in s:
        return "dismissed"
    return "unclear"


COARSE = Literal["stands", "set_aside", "mixed", "unclear"]


def coarse_disposition(d: Disposition) -> COARSE:
    """Gate-level category. 'Vacated and remanded for a new trial' and 'reversed
    and remanded' both set the judgment aside - treating them as different
    answers failed a substantively correct Wisconsin Knife Works memo (2026-10).
    The fine-grained label is still reported; only the coarse one gates."""
    if d in ("affirmed", "dismissed"):
        return "stands"
    if d in ("reversed", "reversed_and_remanded", "vacated"):
        return "set_aside"
    if d == "mixed":
        return "mixed"
    return "unclear"


def normalize_party(label: str) -> Party:
    s = (label or "").lower()
    if "appellant" in s:
        return "appellant"
    if "appellee" in s:
        return "appellee"
    return "unclear"


# ----------------------------- public API -----------------------------

def coordination_score(episode: dict) -> dict:
    """MultiAgentBench Coordination Score for one recorded episode."""
    chain = _COORD_PROMPT | get_llm().with_structured_output(CoordinationJudgement)
    result, calls = invoke_structured(chain, {
        "facts": "\n".join(episode.get("shared_facts") or _facts_from_branches(episode)),
        "branches": _fmt_branches(episode["branches"]),
        "rollout": _fmt_rollout(episode["rollout_log"]),
    })
    return {
        "communication_score": result.communication_score,
        "planning_score": result.planning_score,
        "coordination_score": round((result.communication_score + result.planning_score) / 2, 2),
        "communication_rationale": result.communication_rationale,
        "planning_rationale": result.planning_rationale,
        "judge_calls": calls,
    }


def distinct_theories(branches: list[dict]) -> dict:
    """Semantic diversity: judge-counted number of genuinely distinct theories."""
    chain = _THEORY_PROMPT | get_llm().with_structured_output(TheoryJudgement)
    result, calls = invoke_structured(chain, {"branches": _fmt_branches(branches)})
    n = max(len(branches), 1)
    return {
        "distinct_theories": result.distinct_theories,
        "n_branches": len(branches),
        "effective_diversity": round(result.distinct_theories / n, 3),  # 1.0 = every branch its own theory
        "theory_groups": result.theory_groups,
        "rationale": result.rationale,
        "judge_calls": calls,
    }


def deductive_check(final_answer: str, deductive_labels: dict, case_context: str = "") -> dict:
    """The gate. Extracts categories from the memo and compares to ground truth."""
    chain = _DEDUCTIVE_PROMPT | get_llm().with_structured_output(DeductiveJudgement)
    result, calls = invoke_structured(chain, {"context": case_context or "(none given)", "memo": final_answer})
    gt_disp = normalize_disposition(deductive_labels.get("disposition", ""))
    gt_party = normalize_party(deductive_labels.get("prevailing_party_on_appeal", ""))
    disposition_match_fine = result.disposition == gt_disp                       # reported
    disposition_match = coarse_disposition(result.disposition) == coarse_disposition(gt_disp)  # gates
    party_match = result.prevailing_party == gt_party
    return {
        "predicted_disposition": result.disposition,
        "gt_disposition": gt_disp,
        "disposition_match_fine": disposition_match_fine,
        "disposition_coarse": coarse_disposition(result.disposition),
        "gt_disposition_coarse": coarse_disposition(gt_disp),
        "disposition_match": disposition_match,
        "predicted_party": result.prevailing_party,
        "gt_party": gt_party,
        "party_match": party_match,
        "posture_framed_as_appeal": result.posture_framed_as_appeal,
        "gate_pass": disposition_match and party_match,
        "rationale": result.rationale,
        "judge_calls": calls,
    }


def _facts_from_branches(episode: dict) -> list[str]:
    seen, out = set(), []
    for b in episode.get("branches", []):
        for s in b.get("support", []):
            if s not in seen:
                seen.add(s); out.append(s)
    return out


# ----------------------------- calibration -----------------------------

def calibrate(judge_scores: list[dict], human_scores: list[dict]) -> dict:
    """Agreement between judge and human Coordination Scores on the same
    episodes. MultiAgentBench reported mean absolute deviation ~0.38 on the
    5-point scale against six raters; treat anything worse than ~0.75 as
    'not yet usable as reward'. Also reports a within-1-point agreement rate.
    Inputs: lists of dicts with communication_score and planning_score.
    """
    pairs = list(zip(judge_scores, human_scores))
    if not pairs:
        return {"n": 0}
    def mad(key):
        return sum(abs(j[key] - h[key]) for j, h in pairs) / len(pairs)
    def within1(key):
        return sum(1 for j, h in pairs if abs(j[key] - h[key]) <= 1) / len(pairs)
    return {
        "n": len(pairs),
        "communication_mad": round(mad("communication_score"), 3),
        "planning_mad": round(mad("planning_score"), 3),
        "communication_within_1": round(within1("communication_score"), 3),
        "planning_within_1": round(within1("planning_score"), 3),
        "usable_as_reward": mad("communication_score") <= 0.75 and mad("planning_score") <= 0.75,
    }


# =====================================================================
# 4. rationale_match - the memo-level ABDUCTIVE judge.
#
# Reference-guided: the judge sees the court's actual reasoning (majority,
# and the dissent where one exists) and grades how well the memo's inference
# accords with it. The PIPELINE never sees any of this - only facts and rules
# go in; the holding and its rationale are withheld. So this is literally
# "does the model's judgment accord with the human judges who decided the
# case", with the dissent counted as a second defensible route because the
# human judges themselves split.
#
# Applies identically to every ablation mode, including single_agent, because
# it only needs the memo. This is the comparison the deductive gate cannot
# make: the gate said single_agent == baseline; this asks whether the
# REASONING is equally good.
# =====================================================================

Route = Literal["majority", "dissent", "other_defensible", "mixed", "unsupported"]


class RationaleJudgement(RobustModel):
    route: Route = Field(description="Which reasoning route the memo follows: the majority's, the dissent's, another route a competent judge could defend from these facts and rules, a mixture, or unsupported reasoning.")
    doctrinal_match: int = Field(ge=1, le=5, description="1-5. Did the memo identify the same controlling doctrine AND the same pivotal question as the court (or the dissent)? 5 = same doctrine, same pivot. 1 = wrong body of law or missed the pivot entirely.")
    issue_coverage: int = Field(ge=1, le=5, description="1-5. Of the dispositive issues the court actually addressed, how many does the memo address? 5 = all, including remand instructions where relevant. 1 = almost none.")
    precedent_handling: int = Field(ge=1, le=5, description="1-5. Did the memo treat the cited precedent the way the court (or dissent) did - distinguish it where the court distinguished, apply it where the court applied it? 5 = same treatment with a sound reason. 1 = the opposite treatment, or the error the lower court made.")
    legal_errors: list[str] = Field(description="Specific errors: reasoning the court rejected, misstated rules, or the lower court's mistake repeated. Empty list if none.")
    rationale: str


_RATIONALE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are grading a legal memo against the reasoning of the appellate court that "
     "actually decided the case. The memo's author did NOT see the decision - only the "
     "facts and the governing rules. Your job is to judge whether the memo's INFERENCE "
     "accords with the human judges', not whether its conclusion label is right.\n\n"
     "Two routes can both be acceptable: the majority's reasoning, and - if a dissent is "
     "given - the dissent's. A memo that follows the dissent's route competently is "
     "'dissent', not an error. A memo whose route neither judge took but which a competent "
     "judge could defend from these facts and rules is 'other_defensible'. Reasoning that "
     "misstates the rule, repeats the lower court's error, or cannot be defended is "
     "'unsupported'.\n\n"
     "Score substance, not length. A short memo that hits the same pivot the court hit "
     "outscores a long one that circles it. Do not reward confidence or quotation density."),
    ("human",
     "CASE CONTEXT: {context}\n\n"
     "THE COURT'S REASONING (majority):\n{majority}\n\n"
     "DISSENT (if any):\n{dissent}\n\n"
     "AUTHORITIES THE COURT RELIED ON: {citations}\n\n"
     "MEMO UNDER REVIEW:\n{memo}"),
])


def rationale_match(final_answer: str, inductive: dict, citations: list[str], case_context: str = "") -> dict:
    """Reference-guided abductive score for one memo. Returns sub-scores (1-5),
    a 0-1 composite, the route taken, and whether that route counts as according
    with the human judges (majority or dissent or another defensible route)."""
    contested = bool(inductive.get("contested"))
    dissent = inductive.get("contested_note", "") if contested else "none - unanimous panel"
    chain = _RATIONALE_PROMPT | get_llm().with_structured_output(RationaleJudgement)
    result, calls = invoke_structured(chain, {
        "context": case_context or "(none given)",
        "majority": inductive.get("holding_rationale", ""),
        "dissent": dissent,
        "citations": "; ".join(citations or []) or "(none listed)",
        "memo": final_answer,
    })
    subs = [result.doctrinal_match, result.issue_coverage, result.precedent_handling]
    return {
        "route": result.route,
        "route_accords": result.route in ("majority", "dissent", "other_defensible"),
        "doctrinal_match": result.doctrinal_match,
        "issue_coverage": result.issue_coverage,
        "precedent_handling": result.precedent_handling,
        "abductive_score": round(sum(subs) / (5 * len(subs)), 3),   # 0.2 .. 1.0
        "legal_errors": result.legal_errors,
        "error_count": len(result.legal_errors),
        "rationale": result.rationale,
        "judge_calls": calls,
    }


# =====================================================================
# 5. checklist_match - rubric-based abductive scoring.
#
# The free-form error list failed its audit (2026-10-29): the judge flagged
# "defers the duty decision to remand" as an error on the baseline Oller memo
# and gave the single-agent memo - which did the same thing - zero errors; and
# it split one omission into four. Asymmetric and over-counting.
#
# Fix: a CASE-SPECIFIC CHECKLIST, authored once from the opinion and stored in
# ground_truth.inductive.checklist. The judge marks every item present / absent
# / contradicted and quotes the memo span. Same items for every memo, so
# symmetry is structural. Items can carry an `alt_group`: any one item in the
# group being present satisfies the group - this is how the majority's and the
# dissent's reliance structures are both accepted on Wisconsin, instead of
# penalizing a memo for failing to predict a novel rule.
# =====================================================================

Status = Literal["present", "absent", "contradicted"]


class ChecklistItemJudgement(RobustModel):
    id: str
    status: Status
    evidence: str = Field(description="Verbatim span from the memo that establishes PRESENT or CONTRADICTED; empty if ABSENT.")


class ChecklistJudgement(RobustModel):
    items: list[ChecklistItemJudgement]

    @field_validator("items", mode="before")
    @classmethod
    def _coerce(cls, v):
        import json as _json
        if isinstance(v, str):
            try:
                return _json.loads(v)
            except _json.JSONDecodeError:
                return v
        return v


_CHECKLIST_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are checking a legal memo against a checklist of points the court that "
     "decided the case actually made. For EVERY item, mark exactly one status:\n"
     "  present      - the memo states this point, in any wording\n"
     "  absent       - the memo does not address it\n"
     "  contradicted - the memo asserts the opposite\n"
     "Quote the memo span that establishes 'present' or 'contradicted'. Be literal: "
     "mark 'present' only if the memo actually says it, not if it could be inferred. "
     "Apply the same standard to every item regardless of how confident or long the "
     "memo is. Return one entry per checklist item, using the item ids given."),
    ("human", "CHECKLIST:\n{checklist}\n\nMEMO:\n{memo}"),
])


def checklist_match(final_answer: str, checklist: list[dict]) -> dict:
    """Score a memo against a case-specific checklist.

    Each checklist item: {id, text, required: bool, alt_group: str|None}.
    Score = satisfied required items / total required items, where an alt_group
    counts as one required item satisfied if ANY member is present. Contradicted
    required items are reported separately - they are the real errors.
    """
    listing = "\n".join(f"[{c['id']}] {c['text']}" for c in checklist)
    chain = _CHECKLIST_PROMPT | get_llm().with_structured_output(ChecklistJudgement)
    result, calls = invoke_structured(chain, {"checklist": listing, "memo": final_answer})
    status = {it.id: (it.status, it.evidence) for it in result.items}

    by_id = {c["id"]: c for c in checklist}
    # group required items: alt groups collapse to one slot
    slots: dict = {}
    for c in checklist:
        if not c.get("required", True):
            continue
        key = c.get("alt_group") or c["id"]
        slots.setdefault(key, []).append(c["id"])
    satisfied = 0
    contradicted = []
    for key, ids in slots.items():
        statuses = [status.get(i, ("absent", ""))[0] for i in ids]
        if "present" in statuses:
            satisfied += 1
        if all(s == "contradicted" for s in statuses):
            contradicted.extend(ids)
    extras_present = [c["id"] for c in checklist if not c.get("required", True) and status.get(c["id"], ("absent", ""))[0] == "present"]
    return {
        "checklist_score": round(satisfied / len(slots), 3) if slots else 0.0,
        "required_slots": len(slots),
        "satisfied_slots": satisfied,
        "contradicted": contradicted,                       # these are the real errors
        "extras_present": extras_present,
        "items": {i: {"status": s, "evidence": ev, "text": by_id.get(i, {}).get("text", "")} for i, (s, ev) in status.items()},
        "judge_calls": calls,
    }
