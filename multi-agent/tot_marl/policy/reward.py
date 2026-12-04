"""Programmatic reasoning reward - no LLM judge, no API calls.

WHY THIS EXISTS. Scoring "did the model reason like a judge" normally needs an
LLM judge, which costs an API call per rollout. GRPO needs thousands of
rollouts, so a judged reward caps how much you can train. This module gets the
same signal from pure computation, so reward evaluation is free and the only
cost of training is GPU time.

THE TRICK. Ask the model for free-form reasoning PLUS two structured fields:

    <rule>        the governing rule it is applying, in its own words
    <disposition> the outcome that follows

Then, per case, the opinion supplies the routes a real judge actually took:

    majority: rule = "...", entailed_disposition = "set_aside"
    dissent:  rule = "...", entailed_disposition = "stands"

Scoring becomes two computations, both free:

    route_match  = similarity(<rule>, each reference rule) -> best route
    coherence    = <disposition> == entailed_disposition[best route]

NOTE THE GATE IS SUBSUMED. On an uncontested case there is one route, so
coherence forces the real outcome. On a contested case, following the dissent
coherently is full credit even though the outcome differs from the majority's -
which is the point: we never adjudicate which judge was right, only whether the
model committed to a route a real judge took and followed it through.

Reference rules are EXTRACTED from the opinion (majority's rule from the
majority, dissent's from the dissent). Nothing is hand-authored, which is the
difference from a rubric.
"""
import re
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

RULE_RE = re.compile(r"<rule>(.*?)</rule>", re.S | re.I)
DISP_RE = re.compile(r"<disposition>(.*?)</disposition>", re.S | re.I)

# Coarse disposition vocabulary - same buckets as the deductive gate, so a memo
# saying "vacated and remanded" is not punished against "reversed and remanded".
_STANDS = ("affirm", "uphold", "sustain", "deny the appeal", "dismiss the appeal")
_SET_ASIDE = ("revers", "vacat", "set aside", "remand", "new trial", "overturn")


def normalize_disposition(text: str) -> str:
    t = (text or "").strip().lower()
    if not t:
        return "unclear"
    if any(w in t for w in _SET_ASIDE):
        return "set_aside"
    if any(w in t for w in _STANDS):
        return "stands"
    if "mixed" in t or "in part" in t:
        return "mixed"
    return "unclear"


def parse_completion(text: str) -> dict:
    """Pull the structured tail out of a free-form completion."""
    rule = RULE_RE.search(text or "")
    disp = DISP_RE.search(text or "")
    rule_text = rule.group(1).strip() if rule else ""
    disp_text = disp.group(1).strip() if disp else ""
    return {
        "rule": rule_text,
        "disposition_raw": disp_text,
        "disposition": normalize_disposition(disp_text),
        "has_rule": len(rule_text.split()) >= 8,      # a gesture is not a rule
        "has_disposition": normalize_disposition(disp_text) != "unclear",
    }


def _similarity(candidate: str, references: list[str]) -> np.ndarray:
    """TF-IDF cosine. Word 1-2 grams keep legal terms of art ('2-209(4)',
    'detrimental reliance') discriminative, which is what separates one
    judge's route from another's."""
    docs = [candidate] + references
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[A-Za-z0-9§()\-\.]+",
                          lowercase=True, min_df=1)
    try:
        m = vec.fit_transform(docs)
    except ValueError:                                 # empty vocabulary
        return np.zeros(len(references))
    cand, refs = m[0], m[1:]
    denom = (np.linalg.norm(cand.toarray()) * np.linalg.norm(refs.toarray(), axis=1))
    denom[denom == 0] = 1e-9
    return np.asarray((refs @ cand.T).todense()).ravel() / denom


@dataclass
class RewardConfig:
    w_format: float = 0.15        # emitted both fields at all
    w_route: float = 0.35         # stated rule matches a route a judge took
    w_coherence: float = 0.50     # disposition follows from THAT route
    route_threshold: float = 0.12  # below this, no route is credited
    # Optional: (candidate, references) -> similarity array. Swap TF-IDF for
    # sentence embeddings where a GPU is available; TF-IDF similarities on short
    # texts are low in absolute terms (~0.1-0.3) even when the RANKING is right,
    # so route_threshold is doing real work and should be re-tuned per backend.
    embed_fn: Optional[Callable[[str, list], object]] = None


def reasoning_reward(completion: str, case: dict, cfg: RewardConfig = None) -> dict:
    """Score one completion. Pure computation - safe to call per rollout."""
    cfg = cfg or RewardConfig()
    routes = (case.get("ground_truth") or {}).get("routes") or []
    p = parse_completion(completion)

    out = {**p, "route": None, "route_similarity": 0.0, "coherent": False,
           "format_score": 0.0, "route_score": 0.0, "coherence_score": 0.0, "reward": 0.0, "error": None}
    if not routes:
        # A case with no routes scores 0 for EVERY completion, which is
        # indistinguishable from a model that reasons terribly. Flag it, because
        # a flat training curve from missing data looks exactly like a flat
        # curve from a bad reward (observed 2026-10: the case files lacked
        # routes and every probe silently read 0.000).
        out["error"] = (f"case {case.get('case_id', '?')!r} has no ground_truth.routes - "
                        "every completion will score 0. See docs/EXPERIMENT_SPEC.md section 2.")
        return out

    out["format_score"] = (0.5 if p["has_rule"] else 0.0) + (0.5 if p["has_disposition"] else 0.0)

    if p["has_rule"]:
        sims = _similarity(p["rule"], [r["rule"] for r in routes]) if cfg.embed_fn is None \
            else cfg.embed_fn(p["rule"], [r["rule"] for r in routes])
        best = int(np.argmax(sims))
        out["route_similarity"] = float(sims[best])
        out["all_similarities"] = {r["id"]: round(float(s), 4) for r, s in zip(routes, sims)}
        if sims[best] >= cfg.route_threshold:
            out["route"] = routes[best]["id"]
            # graded, so GRPO always has variance to work with
            out["route_score"] = float(min(1.0, sims[best] / 0.5))
            if p["has_disposition"]:
                out["coherent"] = p["disposition"] == routes[best]["entailed_disposition"]
                out["coherence_score"] = 1.0 if out["coherent"] else 0.0

    out["reward"] = round(
        cfg.w_format * out["format_score"]
        + cfg.w_route * out["route_score"]
        + cfg.w_coherence * out["coherence_score"], 4)
    return out


def assert_scoreable(case: dict) -> None:
    """Raise unless the case can actually produce a non-zero reward. Call once
    per case before training - cheap, and it turns a silent flat curve into an
    immediate, readable failure."""
    routes = (case.get("ground_truth") or {}).get("routes") or []
    cid = case.get("case_id", "?")
    if not routes:
        raise ValueError(f"case {cid!r} has no ground_truth.routes - every completion would score 0")
    for i, r in enumerate(routes):
        missing = {"id", "rule", "entailed_disposition"} - set(r)
        if missing:
            raise ValueError(f"case {cid!r} route #{i} is missing {sorted(missing)}")
        if len(str(r["rule"]).split()) < 15:
            raise ValueError(f"case {cid!r} route {r['id']!r} has a rule of fewer than 15 words - "
                             "too thin for the matcher to discriminate against")


def reward_fn(completions: list[str], case: dict, cfg: RewardConfig = None) -> list[float]:
    """Batch signature for TRL/GRPO: completions -> scalars."""
    return [reasoning_reward(c, case, cfg)["reward"] for c in completions]


def matches_actual_outcome(completion: str, case: dict) -> bool:
    """Reported SEPARATELY, never in the reward. On a contested case a coherent
    dissent-following memo is correct reasoning with a different outcome; the
    deductive metric records that without penalising it."""
    actual = ((case.get("ground_truth") or {}).get("deductive") or {}).get("disposition", "")
    return parse_completion(completion)["disposition"] == normalize_disposition(actual)
