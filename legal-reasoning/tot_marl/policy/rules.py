"""Fixed-rule element checkers for LegalBench rule-application tasks.

WHY FIXED RULES CHANGE EVERYTHING. On appellate opinions the governing rule
differs per case and must be transcribed, then matched by NLI. On LegalBench's
rule-application tasks the rule is the SAME for every instance - FRE 801 for
hearsay, 28 U.S.C. 1332 for diversity - so it is written once, here, as a list
of elements. The model answers each element; the checker verifies them.

GOLD ELEMENT LABELS FOR FREE. Two sources, neither needing a judge:
  hearsay   - the dataset's `slice` field names which element is the trick.
              "Non-assertive conduct" means element 1 (statement) is NO;
              "Statement made in-court" means element 2 (out of court) is NO;
              "Standard hearsay" means every element is YES. The slice is a
              per-instance route label the benchmark authors already wrote.
  diversity - instances are template-generated from parties, citizenships and
              amounts, so the elements are parsed from the text and computed.

OUTPUT CONTRACT. Free-form analysis, then one tag per element and a verdict:

    <element id="statement">yes</element>
    <element id="out_of_court">yes</element>
    <element id="for_truth">no</element>
    <disposition>No</disposition>

SCORING, all programmatic:
    element_accuracy  - share of elements matching gold
    coherent          - disposition equals what the stated elements entail
    correct           - disposition equals the gold label
Soundness = every element right AND coherent. "Right answer, wrong path" is
correct but not sound - the cell outcome accuracy cannot see.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ELEMENT_RE = re.compile(r'<element\s+id="([a-z_]+)">\s*(yes|no|unclear)\s*</element>', re.I)
DISP_RE = re.compile(r"<disposition>\s*(.*?)\s*</disposition>", re.I | re.S)


@dataclass
class Rule:
    task: str
    elements: list[str]                 # ordered element ids
    descriptions: dict[str, str]        # element id -> question the model must answer
    entail: callable                    # dict[element -> bool] -> "Yes"/"No"
    gold_elements: callable             # instance dict -> dict[element -> bool] or None


# ---------------- Hearsay (FRE 801, LegalBench's three-question form) ----------------

HEARSAY_SLICE_TO_ELEMENTS = {
    # slice name as it appears in the dataset   -> (statement, out_of_court, for_truth)
    "non-assertive conduct":            (False, True,  True),
    "statement made in-court":          (True,  False, True),
    "not introduced to prove truth":    (True,  True,  False),
    "standard hearsay":                 (True,  True,  True),
    "non-verbal hearsay":               (True,  True,  True),   # assertive conduct IS a statement
}


def _hearsay_gold(inst: dict):
    s = (inst.get("slice") or "").strip().lower()
    for key, vals in HEARSAY_SLICE_TO_ELEMENTS.items():
        if key in s:
            return dict(zip(("statement", "out_of_court", "for_truth"), vals))
    return None


HEARSAY = Rule(
    task="hearsay",
    elements=["statement", "out_of_court", "for_truth"],
    descriptions={
        "statement":    "Was there a statement - a verbal, written or assertive-conduct assertion?",
        "out_of_court": "Was it made outside the current trial or hearing?",
        "for_truth":    "Is it offered to prove the truth of the matter it asserts?",
    },
    entail=lambda e: "Yes" if all(e.get(k) for k in ("statement", "out_of_court", "for_truth")) else "No",
    gold_elements=_hearsay_gold,
)


# ---------------- Diversity jurisdiction (28 U.S.C. 1332, LegalBench's simplified form) ----------------

_PARTY_STATE = re.compile(r"\b([A-Z][a-z]+)\s+is\s+(?:a\s+citizen\s+of|from)\s+([A-Z][A-Za-z ]+?)(?=[\.,;]|\s+and\b)")
_CLAIM = re.compile(r"\b([A-Z][a-z]+)\s+sues?\s+([A-Z][a-z]+)\b[^$]*?\$([\d,]+)", re.I)
THRESHOLD = 75_000


def parse_diversity(text: str):
    """Pull parties, citizenships and claim amounts out of a template sentence.
    Returns None if the text does not parse - the loader reports the parse rate
    so an unexpected template shows up as a number, not a silent miss."""
    states = {m.group(1): m.group(2).strip() for m in _PARTY_STATE.finditer(text)}
    claims = [(m.group(1), m.group(2), int(m.group(3).replace(",", ""))) for m in _CLAIM.finditer(text)]
    if not states or not claims:
        return None
    plaintiffs = {p for p, _, _ in claims}
    defendants = {d for _, d, _ in claims}
    if not all(x in states for x in plaintiffs | defendants):
        return None
    return {"states": states, "claims": claims, "plaintiffs": plaintiffs, "defendants": defendants}


# LegalBench ships the element labels for every diversity instance as
# `parties_are_diverse` and `aic_is_met` (confirmed on diversity_4 and _6,
# 2026-11). Prefer them: ground truth from the benchmark authors, not from a
# regex. The text parser below is kept only as a fallback and for tests.
_SHIPPED_FIELDS = {"complete_diversity": "parties_are_diverse", "amount_in_controversy": "aic_is_met"}


def _as_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "yes", "1")


def _diversity_gold(inst: dict):
    if all(k in inst and inst[k] is not None for k in _SHIPPED_FIELDS.values()):
        return {el: _as_bool(inst[src]) for el, src in _SHIPPED_FIELDS.items()}
    p = parse_diversity(inst.get("text", ""))
    if p is None:
        return None
    complete = all(p["states"][a] != p["states"][b] for a in p["plaintiffs"] for b in p["defendants"])
    # LegalBench's simplified aggregation: a single plaintiff may aggregate
    # claims against one defendant; across plaintiffs amounts are not pooled.
    per_pair = {}
    for pl, df, amt in p["claims"]:
        per_pair[(pl, df)] = per_pair.get((pl, df), 0) + amt
    amount_ok = any(v > THRESHOLD for v in per_pair.values())
    return {"complete_diversity": complete, "amount_in_controversy": amount_ok}


DIVERSITY = Rule(
    task="diversity",
    elements=["complete_diversity", "amount_in_controversy"],
    descriptions={
        "complete_diversity":    "Is every plaintiff a citizen of a different state from every defendant?",
        "amount_in_controversy": "Does some claim (or aggregated claims by one plaintiff against one defendant) exceed $75,000?",
    },
    entail=lambda e: "Yes" if e.get("complete_diversity") and e.get("amount_in_controversy") else "No",
    gold_elements=_diversity_gold,
)

RULES = {"hearsay": HEARSAY, "diversity": DIVERSITY}
for i in range(1, 7):
    RULES[f"diversity_{i}"] = DIVERSITY


def rule_for(task: str) -> Rule:
    if task in RULES:
        return RULES[task]
    raise KeyError(f"no fixed rule for task {task!r}; known: {sorted(RULES)}")


# ---------------- parsing and scoring ----------------

def as_text(content) -> str:
    """Normalise a model response to a string. Newer Anthropic clients return
    `.content` as a list of blocks ([{"type": "text", "text": ...}, ...]) rather
    than a string; HF returns a string; a dump may hand us either. The scorer
    must never crash on shape, so every entry point goes through here."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict):
                if b.get("type", "text") == "text" and "text" in b:
                    parts.append(b["text"])
            elif hasattr(b, "text"):
                parts.append(str(b.text))
        return "\n".join(parts)
    if hasattr(content, "text"):
        return str(content.text)
    return str(content)


def parse_elements(completion) -> dict:
    out = {}
    for m in ELEMENT_RE.finditer(as_text(completion)):
        v = m.group(2).lower()
        out[m.group(1).lower()] = True if v == "yes" else False if v == "no" else None
    return out


def parse_disposition(completion) -> str:
    m = DISP_RE.search(as_text(completion))
    if not m:
        return ""
    d = m.group(1).strip().lower()
    if d.startswith("y"):
        return "Yes"
    if d.startswith("n"):
        return "No"
    return ""


@dataclass
class ElementScore:
    task: str
    elements: dict                      # model's element answers
    gold: dict | None                   # gold element answers, if derivable
    disposition: str
    gold_disposition: str
    element_accuracy: float | None
    all_elements_present: bool
    coherent: bool                      # disposition == entail(model's elements)
    correct: bool                       # disposition == gold
    sound: bool                         # every element right AND coherent
    category: str
    reward: float
    missing: list = field(default_factory=list)


def score(completion, inst: dict, task: str) -> ElementScore:
    completion = as_text(completion)
    rule = rule_for(task)
    els = parse_elements(completion)
    disp = parse_disposition(completion)
    gold_disp = str(inst.get("answer", "")).strip().capitalize()
    # The loader writes gold_elements into every instance and drops the raw
    # source fields. Use that first; recompute only if it is absent. Recomputing
    # from a row that lacks the source fields falls back to the text regex,
    # which cannot parse multi-party diversity templates, returns None, and -
    # before this fix - silently scored 268 instances as unsound without
    # checking a single element (zero-shot run, 2026-11-16).
    gold_els = inst.get("gold_elements") or rule.gold_elements(inst)
    if gold_els is not None:
        gold_els = {k: bool(v) for k, v in gold_els.items()}

    missing = [e for e in rule.elements if e not in els or els[e] is None]
    present = not missing
    coherent = present and disp != "" and disp == rule.entail(els)
    correct = disp != "" and disp == gold_disp

    if gold_els is None or not present:
        el_acc = None
        all_right = False
    else:
        hits = sum(1 for e in rule.elements if els.get(e) == gold_els.get(e))
        el_acc = hits / len(rule.elements)
        all_right = hits == len(rule.elements)

    sound = all_right and coherent
    if gold_els is None:
        cat = "gold_missing"            # cannot be scored on Track N; excluded from rates, counted loudly
    elif not present or not disp:
        cat = "no_premise"
    elif sound:
        cat = "sound_correct" if correct else "sound_divergent"   # divergent is impossible on fixed rules; kept for shape
    elif all_right and not coherent:
        cat = "invalid_inference"
    elif correct:
        cat = "correct_from_false_premise"
    else:
        cat = "wrong_from_false_premise"

    # Graded so GRPO groups have variance, and MULTIPLICATIVE so that being
    # coherent on wrong premises earns nothing beyond format credit: a model
    # that mis-reads every element but reasons consistently from its errors
    # must not out-score one that reads the facts right. Reward tracks
    # soundness (all elements right AND coherent) = 1.0.
    fmt = 1.0 if (present and disp) else 0.0
    reward = round(0.15 * fmt + 0.85 * (el_acc or 0.0) * (1.0 if coherent else 0.5), 4)

    return ElementScore(task, els, gold_els, disp, gold_disp, el_acc, present,
                        coherent, correct, sound, cat, reward, missing)


def label_reward(completion: str, inst: dict) -> float:
    """Track V: disposition only. +1 / 0 / -0.5."""
    disp = parse_disposition(completion)
    if not disp:
        return -0.5
    return 1.0 if disp == str(inst.get("answer", "")).strip().capitalize() else 0.0


# ---------------- prompt ----------------

HEARSAY_DEFINITION = (
    "Governing rule (Federal Rule of Evidence 801). Hearsay is an out-of-court statement offered to prove "
    "the truth of the matter it asserts. A statement is an oral or written assertion, or conduct the person "
    "intended as an assertion; conduct not intended to communicate anything is not a statement. A statement "
    "is offered for its truth only when the point of introducing it is that what it says is so; a statement "
    "offered to show its effect on a listener, the speaker's state of mind, that it was made at all, or to "
    "impeach, is not offered for its truth. Testimony given on the stand in the current proceeding is not "
    "out of court.\n\n"
)

DIVERSITY_DEFINITION = (
    "Governing rule (28 U.S.C. §1332). A federal court has diversity jurisdiction when every plaintiff is a "
    "citizen of a different state from every defendant, and the amount in controversy exceeds $75,000. A single "
    "plaintiff may add together all claims against a single defendant. Claims of different plaintiffs are not "
    "added together, and one plaintiff's claims against different defendants are not added together.\n\n"
)


def build_prompt(inst: dict, variant: str = "base") -> str:
    """One prompt shape for both tracks. Track V reads only <disposition>;
    Track N reads the element tags too. Same completions, two scores.

    variant="definition" prepends the rule's text. A diagnostic: if soundness
    moves without training, the concept was retrievable and the gap is recall,
    not reasoning."""
    rule = rule_for(inst["task"])
    qs = "\n".join(f'  <element id="{e}">yes|no</element>   - {rule.descriptions[e]}' for e in rule.elements)
    head = ""
    if variant == "definition":
        head = HEARSAY_DEFINITION if inst["task"] == "hearsay" else DIVERSITY_DEFINITION
    return (
        f"{head}{inst['text'].strip()}\n\n"
        "Analyse this under the governing rule, one element at a time. Explain your reasoning for "
        "each element, then close with exactly these tags, one per element, and a verdict:\n\n"
        f"{qs}\n"
        "  <disposition>Yes|No</disposition>\n\n"
        "Your verdict must follow from your element answers."
    )
