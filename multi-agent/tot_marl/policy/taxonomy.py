"""Error taxonomy: soundness x correctness, per the legal-reasoning literature.

Maps every completion into one of six categories built on two independent axes:

  SOUNDNESS   - do the premises hold, and does the conclusion follow from them?
  CORRECTNESS - does the conclusion match what the court actually ordered?

The literature's key finding is that these come apart, and that the dangerous
cell is "Correct Conclusion from False Premises" - common in large models and
read as pattern matching rather than reasoning (arXiv:2502.05675). Answer-only
evaluation cannot see it, because the answer is right (arXiv:2608.02442).

Our own data is the other cell: 17/17 memos stated the dissent's rule and then
ordered the majority's remedy - sound premise, invalid inference. Both failure
modes are invisible to accuracy and both are what we train against.

A seventh case that is NOT an error: SOUND_DIVERGENT. On a contested case, a
memo that follows the dissent coherently reaches a different outcome from the
majority. The literature's binary correct/incorrect would score this wrong; we
score it as sound reasoning with a divergent outcome, because a federal
appellate judge reasoned exactly that way.
"""
from dataclasses import dataclass
from enum import Enum

from .reward import RewardConfig, matches_actual_outcome, parse_completion, reasoning_reward


class Category(str, Enum):
    SOUND_CORRECT = "sound_correct"                      # premises hold, inference valid, outcome matches
    SOUND_DIVERGENT = "sound_divergent"                  # followed a dissent coherently - NOT an error
    CORRECT_FROM_FALSE_PREMISE = "correct_from_false_premise"   # right answer, premise no judge stated
    INVALID_INFERENCE = "invalid_inference"              # premise fine, conclusion does not follow
    WRONG_FROM_FALSE_PREMISE = "wrong_from_false_premise"
    NO_PREMISE = "no_premise"                            # never stated a rule


# Which categories count as sound reasoning (the training target)
SOUND = {Category.SOUND_CORRECT, Category.SOUND_DIVERGENT}
# Which count as right-for-the-wrong-reasons (the literature's pattern-matching cell)
UNEARNED = {Category.CORRECT_FROM_FALSE_PREMISE}


@dataclass
class Classification:
    category: Category
    premise_stated: bool
    premise_valid: bool        # the stated rule matches a route a real judge took
    inference_valid: bool      # the disposition follows from THAT rule
    outcome_correct: bool      # matches what the court ordered
    route: str | None
    reward: float

    @property
    def sound(self) -> bool:
        return self.category in SOUND

    def as_dict(self) -> dict:
        return {**self.__dict__, "category": self.category.value, "sound": self.sound}


def classify(completion: str, case: dict, cfg: RewardConfig = None) -> Classification:
    r = reasoning_reward(completion, case, cfg)
    p = parse_completion(completion)
    premise_stated = p["has_rule"]
    premise_valid = r["route"] is not None
    inference_valid = bool(r["coherent"])
    outcome_correct = matches_actual_outcome(completion, case)

    if not premise_stated:
        cat = Category.NO_PREMISE
    elif not premise_valid:
        cat = Category.CORRECT_FROM_FALSE_PREMISE if outcome_correct else Category.WRONG_FROM_FALSE_PREMISE
    elif not inference_valid:
        cat = Category.INVALID_INFERENCE
    elif outcome_correct:
        cat = Category.SOUND_CORRECT
    else:
        cat = Category.SOUND_DIVERGENT

    return Classification(cat, premise_stated, premise_valid, inference_valid,
                          outcome_correct, r["route"], r["reward"])


def summarize(classifications: list[Classification]) -> dict:
    """Headline rates. `soundness_rate` is the primary metric; `unearned_rate`
    is the literature's pattern-matching cell and must fall, not just stay low
    by accident of a low correctness rate."""
    n = len(classifications) or 1
    counts = {c.value: 0 for c in Category}
    for k in classifications:
        counts[k.category.value] += 1
    correct = [k for k in classifications if k.outcome_correct]
    return {
        "n": len(classifications),
        "counts": counts,
        "soundness_rate": round(sum(1 for k in classifications if k.sound) / n, 4),
        "correctness_rate": round(len(correct) / n, 4),
        # Of the memos that got the outcome right, how many earned it?
        # This is the sharpest single number: answer-only evaluation cannot compute it.
        "earned_given_correct": round(
            sum(1 for k in correct if k.sound) / len(correct), 4) if correct else None,
        "unearned_rate": round(sum(1 for k in classifications if k.category in UNEARNED) / n, 4),
        "invalid_inference_rate": round(
            sum(1 for k in classifications if k.category is Category.INVALID_INFERENCE) / n, 4),
        "no_premise_rate": round(sum(1 for k in classifications if k.category is Category.NO_PREMISE) / n, 4),
        "route_distribution": {r: sum(1 for k in classifications if k.route == r)
                               for r in {k.route for k in classifications if k.route}},
    }
