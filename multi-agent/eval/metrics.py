"""Tier 1/2 ground-truth stubs, plus computable-now cooperation metrics."""
import re
from collections import Counter

def factual_grounding_rate(final_answer: str, shared_facts: list[str]) -> float:
    raise NotImplementedError

def citation_accuracy(final_answer: str, ground_truth_citations: list[str]) -> float:
    raise NotImplementedError

def outcome_match(final_answer: str, ground_truth_outcome: str) -> float:
    raise NotImplementedError

def branch_pruning_accuracy(rollout_log: list[dict], correct_branch_id: str) -> float:
    raise NotImplementedError

def synthesis_redundancy_retention(final_answer: str, surviving_branches: list[dict]) -> float:
    raise NotImplementedError

_ROLE_TAG = re.compile(r"^\[(.*?)\]\s*(.*)$")

def _gini(values: list[float]) -> float:
    values = [v for v in values if v >= 0]
    if not values or sum(values) == 0:
        return 0.0
    values = sorted(values)
    n = len(values)
    cum = sum((i + 1) * v for i, v in enumerate(values))
    return (2 * cum) / (n * sum(values)) - (n + 1) / n

def _best_matching_role(support_text: str, shared_facts: list[str]):
    support_words = set(support_text.lower().split())
    best_role, best_overlap = None, 0
    for fact in shared_facts:
        m = _ROLE_TAG.match(fact)
        if not m:
            continue
        role, text = m.group(1), m.group(2)
        overlap = len(support_words & set(text.lower().split()))
        if overlap > best_overlap:
            best_role, best_overlap = role, overlap
    return best_role

def branch_support_gini(branches: list[dict], shared_facts: list[str]) -> float:
    all_roles = {m.group(1) for f in shared_facts if (m := _ROLE_TAG.match(f))}
    if len(all_roles) < 2:
        return 0.0
    surviving = [b for b in branches if b["status"] != "pruned"]
    role_counts: Counter = Counter({role: 0 for role in all_roles})
    for b in surviving:
        for s in b.get("support", []):
            role = _best_matching_role(s, shared_facts)
            if role:
                role_counts[role] += 1
    if sum(role_counts.values()) == 0:
        return 0.0
    return _gini(list(role_counts.values()))

def branch_diversity(branches: list[dict]) -> float:
    initial = [b for b in branches if b.get("support")]
    if len(initial) < 2:
        return 0.0
    sets = [set(" ".join(b["support"]).lower().split()) for b in initial]
    pairs = [(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    if not pairs:
        return 0.0
    similarities = []
    for i, j in pairs:
        union = sets[i] | sets[j]
        if not union:
            continue
        similarities.append(len(sets[i] & sets[j]) / len(union))
    if not similarities:
        return 0.0
    return 1.0 - (sum(similarities) / len(similarities))


# --- Established diversity metrics (replace the ad-hoc Jaccard proxy above) ---
#
# Neither Tree of Thoughts (Yao et al. 2023) nor Graph of Thoughts (Besta et al.
# 2024) defines a diversity metric over sibling branches - GoT's structural
# measures are volume and latency. So we use the standard text-generation
# diversity metrics instead:
#   distinct_n  - Li et al. 2016, "A Diversity-Promoting Objective Function for
#                 Neural Conversation Models": unique n-grams / total n-grams.
#   self_bleu   - Zhu et al. 2018, Texygen: BLEU of each text against the
#                 others as references; LOWER = more diverse.
# Both are lexical. The semantic measure (how many genuinely distinct legal
# theories) is judge-counted in eval/judge.py, because paraphrases of one theory
# are exactly the failure mode lexical metrics miss.

import math


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9§\-']+", text.lower())


def _ngrams(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Li et al. 2016. 1.0 = every n-gram across all texts is unique."""
    all_ng: list[tuple] = []
    for t in texts:
        all_ng += _ngrams(_tokens(t), n)
    return len(set(all_ng)) / len(all_ng) if all_ng else 0.0


def _bleu(candidate: list[str], references: list[list[str]], max_n: int = 4) -> float:
    """Corpus-free sentence BLEU with +1 smoothing and brevity penalty. Enough
    for a diversity statistic; not a drop-in for sacrebleu."""
    if not candidate or not references:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        cand = Counter(_ngrams(candidate, n))
        if not cand:
            return 0.0
        max_ref: Counter = Counter()
        for ref in references:
            for ng, c in Counter(_ngrams(ref, n)).items():
                max_ref[ng] = max(max_ref[ng], c)
        clipped = sum(min(c, max_ref[ng]) for ng, c in cand.items())
        log_p += math.log((clipped + 1) / (sum(cand.values()) + 1))
    closest_ref = min((len(r) for r in references), key=lambda L: (abs(L - len(candidate)), L))
    bp = 1.0 if len(candidate) > closest_ref else math.exp(1 - closest_ref / max(len(candidate), 1))
    return bp * math.exp(log_p / max_n)


def self_bleu(texts: list[str], max_n: int = 4) -> float:
    """Zhu et al. 2018. Mean BLEU of each text vs. the others. Lower = more diverse."""
    toks = [_tokens(t) for t in texts]
    if len(toks) < 2:
        return 0.0
    scores = [_bleu(toks[i], [toks[j] for j in range(len(toks)) if j != i], max_n) for i in range(len(toks))]
    return sum(scores) / len(scores)


def branch_diversity_established(branches: list[dict]) -> dict:
    """Lexical diversity of the branch hypotheses under the two standard metrics.
    Operates on hypothesis text (what differs between theories), not cited
    support (which legitimately overlaps). Includes pruned branches: the
    question is whether the *proposed* branches were diverse."""
    texts = [b["hypothesis"] for b in branches if b.get("hypothesis")]
    if len(texts) < 2:
        return {"distinct_2": 0.0, "self_bleu": 0.0, "diversity_1_minus_self_bleu": 0.0, "n_branches": len(texts)}
    sb = self_bleu(texts)
    return {
        "distinct_2": round(distinct_n(texts, 2), 4),
        "self_bleu": round(sb, 4),
        "diversity_1_minus_self_bleu": round(1.0 - sb, 4),
        "n_branches": len(texts),
    }
