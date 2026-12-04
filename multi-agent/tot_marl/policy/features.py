"""Features pi_phi sees when choosing a configuration.

HARD RULE: only things observable BEFORE the case is solved. No ground truth,
no judge output, nothing derived from the answer - otherwise the policy learns
to read the label instead of the case, and the learning curve means nothing.
Specifically excluded: ground_truth.*, contested, well_known, any metric.

Kept deliberately small (6 features). With a handful of pilot cases a larger
feature vector would memorize case identity rather than learn a rule.
"""
import math

FEATURE_NAMES = (
    "bias",
    "log_total_chars",     # how much text, overall - the main driver of whether one context window suffices
    "n_slices",            # how many distinct sources
    "slice_imbalance",     # max/mean slice length: is one source dominating?
    "has_precedent_slice", # is a prior_case_law slice present at all?
    "log_longest_slice",   # the single longest source - what one agent would have to absorb
)
N_FEATURES = len(FEATURE_NAMES)


def featurize(case_state: dict) -> list[float]:
    slices = case_state.get("scout_slices") or []
    lengths = [len(s.get("raw_text", "")) for s in slices] or [0]
    total = sum(lengths)
    mean = total / len(lengths)
    return [
        1.0,
        math.log1p(total) / 10.0,                                   # ~0.6-1.0 for our cases; scaled to O(1)
        len(slices) / 5.0,
        (max(lengths) / mean) / 3.0 if mean > 0 else 0.0,
        1.0 if any("precedent" in s.get("role", "") or "case_law" in s.get("role", "") for s in slices) else 0.0,
        math.log1p(max(lengths)) / 10.0,
    ]


class FeatureScaler:
    """Standardizes features across the case set.

    Needed, not cosmetic: raw log_total_chars spans only ~0.68 (short case) to
    ~1.06 (long case) - always positive and in a narrow band - so an unscaled
    linear softmax lets the always-on bias term absorb the signal and learns one
    constant action for every case. Found by the simulator test (2026-10-29),
    where reward improved while agreement with the planted contextual optimum
    stayed at chance. Centering makes short cases negative and long cases
    positive, which is what a linear policy needs to separate them.

    Fitted once on the training cases and saved with the checkpoint, so
    inference uses identical scaling. The bias feature is left untouched.
    """

    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit(self, case_states: list) -> "FeatureScaler":
        import statistics
        rows = [featurize(c) for c in case_states]
        n = len(rows[0])
        self.mean = [0.0] + [statistics.fmean(r[i] for r in rows) for i in range(1, n)]
        self.std = [1.0] + [max(statistics.pstdev([r[i] for r in rows]) if len(rows) > 1 else 0.0, 1e-3)
                            for i in range(1, n)]
        return self

    def transform(self, case_state: dict) -> list:
        x = featurize(case_state)
        if self.mean is None:
            return x
        return [(xi - m) / s for xi, m, s in zip(x, self.mean, self.std)]

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureScaler":
        return cls(mean=d.get("mean"), std=d.get("std"))
