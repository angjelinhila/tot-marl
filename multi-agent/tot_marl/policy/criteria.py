"""Pre-registered success and failure criteria.

Written as CODE, before training, so the bar cannot move after the numbers
arrive. Each check returns a verdict and the evidence behind it; `evaluate`
refuses to report overall success if any failure mode fired, even when the
primary criteria passed - because the failure modes here are precisely the ways
a run can look successful and not be.

Usage:
    before = summarize([classify(c, case) for c in base_completions])
    after  = summarize([classify(c, case) for c in trained_completions])
    report = evaluate(before, after, held_out_agreement=0.82)
"""
from dataclasses import dataclass, field


@dataclass
class Check:
    id: str
    name: str
    passed: bool
    detail: str
    required: bool = True


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    @property
    def blocking(self) -> list[Check]:
        return [c for c in self.failures if c.required]

    @property
    def success(self) -> bool:
        return not self.blocking

    def render(self) -> str:
        w = max((len(c.name) for c in self.checks), default=10)
        lines = [f"{'':<4}{'criterion':<{w}}  verdict  detail", "-" * (w + 60)]
        for c in self.checks:
            mark = "PASS" if c.passed else ("FAIL" if c.required else "warn")
            lines.append(f"{c.id:<4}{c.name:<{w}}  {mark:<7}  {c.detail}")
        lines.append("")
        lines.append("RESULT: SUCCESS" if self.success else
                     f"RESULT: NOT DEMONSTRATED - {len(self.blocking)} blocking failure(s)")
        return "\n".join(lines)


# Thresholds. Stated once, here, so they are arguable in advance rather than
# tuned afterwards. These are defaults for a pilot-scale run; with n >= 100
# completions per arm, replace the margins with confidence intervals.
MIN_SOUNDNESS_GAIN = 0.10      # primary effect must be this large to count
MAX_CORRECTNESS_DROP = 0.05    # correctness may wobble, not slide
MIN_ROUTE_ENTROPY_CONTESTED = 0.15   # on contested cases, not always the same route


def _entropy(counts: dict) -> float:
    import math
    total = sum(counts.values())
    if total == 0 or len(counts) < 2:
        return 0.0
    ps = [v / total for v in counts.values() if v]
    h = -sum(p * math.log(p) for p in ps)
    return h / math.log(len(counts))     # normalised 0..1


def evaluate(before: dict, after: dict, held_out_agreement: float = None,
             contested_route_counts: dict = None) -> Report:
    r = Report()

    # ---- PRIMARY: did reasoning improve? ----
    gain = after["soundness_rate"] - before["soundness_rate"]
    r.checks.append(Check(
        "S1", "soundness improved", gain >= MIN_SOUNDNESS_GAIN,
        f"{before['soundness_rate']:.3f} -> {after['soundness_rate']:.3f} "
        f"(gain {gain:+.3f}, need >= {MIN_SOUNDNESS_GAIN})"))

    # ---- PRIMARY GUARD: not at the cost of being right ----
    drop = before["correctness_rate"] - after["correctness_rate"]
    r.checks.append(Check(
        "S2", "correctness held", drop <= MAX_CORRECTNESS_DROP,
        f"{before['correctness_rate']:.3f} -> {after['correctness_rate']:.3f} "
        f"(drop {drop:+.3f}, allow <= {MAX_CORRECTNESS_DROP}). "
        f"A large drop means coherent nonsense, not reasoning."))

    # ---- SECONDARY: fewer right-for-the-wrong-reasons ----
    b, a = before.get("earned_given_correct"), after.get("earned_given_correct")
    if b is not None and a is not None:
        r.checks.append(Check(
            "S3", "earned correctness up", a >= b,
            f"of correct answers, share that were soundly reasoned: {b:.3f} -> {a:.3f}",
            required=False))

    inv_b, inv_a = before["invalid_inference_rate"], after["invalid_inference_rate"]
    r.checks.append(Check(
        "S4", "invalid inference down", inv_a <= inv_b,
        f"{inv_b:.3f} -> {inv_a:.3f} (our observed baseline failure: 17/17)", required=False))

    # ---- FAILURE MODES ----
    r.checks.append(Check(
        "F1", "no format gaming", after["no_premise_rate"] <= before["no_premise_rate"] + 0.05,
        f"no-premise rate {before['no_premise_rate']:.3f} -> {after['no_premise_rate']:.3f}; "
        f"a rise means the model learned to dodge the rule field"))

    if contested_route_counts is not None:
        h = _entropy(contested_route_counts)
        r.checks.append(Check(
            "F2", "no route collapse", h >= MIN_ROUTE_ENTROPY_CONTESTED,
            f"route entropy on contested cases {h:.3f} (need >= {MIN_ROUTE_ENTROPY_CONTESTED}); "
            f"distribution {contested_route_counts}. Always claiming one route is degenerate."))

    if held_out_agreement is not None:
        r.checks.append(Check(
            "F3", "no reward hacking", held_out_agreement >= 0.70,
            f"held-out judge agrees with the training reward on {held_out_agreement:.0%} of "
            f"completions (need >= 70%). Divergence is the field's hacking signature."))

    return r
