# Evaluation addendum (Oct 2026)

Sections to fold into `EVALUATION.md`. Written as a separate file so nothing in
the existing doc is silently overwritten; merge by hand.

## A. Agent census, and what the agents actually do

**Four roles, eight-plus instances per episode.** Scout ×3 (one per slice,
parallel), Reasoner ×3 at depth 0 then ×(survivors) per extension round,
Critic ×1 per round, Synthesis ×1. Twelve calls = twelve agent invocations.

Synthesis is an agent in the multi-agent-system sense (own role, own context,
produces the deliverable) but the least agentic of the four: single pass, no
tools, no decision authority. **No node runs a ReAct loop.** Every node is one
structured-output call; the only loop is the graph-level Critic→Reasoner
backtrack, which is Tree-of-Thought search, not ReAct. ReAct becomes relevant
when Scouts gain retrieval tools (CourtListener search, cited-by). Any slide
or doc that calls ReAct "the base loop every node runs on" is wrong and must
be corrected.

**What the pipeline maps to in legal-research terms:** the *analysis* layer -
issue-spotting (Reasoner), testing theories against the record (Critic),
drafting (Synthesis) - applied to a *given* authority (precedent Scout). It
does not retrieve authority, note it up (Shepardize), or trace legislative
history. Those are the next task designs; the data sources are identified
(CourtListener cited-by graph and citation-lookup API; Congress.gov bill /
amendment / committee-report endpoints) but nothing is built.

## B. Deductive vs. inductive evaluation

Replaces the Tier 1/2/3 framing as the primary organization. Tiers were about
*computability*; this is about *epistemic type*, which is what determines how
a metric may be used in learning.

| Deductive - one correct label; categorical accuracy | Inductive / abductive - quality of inference; expert disagreement legitimate |
|---|---|
| Disposition (affirmed / reversed / reversed & remanded ...) | Rationale match: reached the result for the court's *reasons*? |
| Prevailing party on appeal | Legal soundness of each hypothesis |
| Procedural posture correctly framed | Quality of distinguishing (e.g. Williams in Oller) |
| Citation validity (exists?) and set overlap with the court's | Synthesis redundancy / retention |
| Factual grounding (each fact traces to source text) | "Correct" pruning where the best theory is itself contested |
| Treatment labels in noting-up (followed / distinguished / overruled) | Coordination Score (judged) |

*Wisconsin Knife Works* shows why the split is real: the disposition is a fact
(reversed and remanded), but the reasoning split 2-1 - Posner required
reliance for waiver, Easterbrook did not. Scoring rationale against the
majority alone would penalize an Easterbrook-style answer a real judge wrote.
Ground truth therefore stores the inductive side as a **distribution**: the
case schema carries `contested`, `contested_note`, and `dissent_disposition`.

**Where each metric lives in code:** deductive gate → `eval/judge.py::
deductive_check` (extracts disposition / party / appeal-framing from the memo
and compares to `ground_truth.deductive`). Inductive → judge functions
(coordination, theories) plus the still-stubbed rationale metrics.

## C. Learning: deductive as gate, abductive as target

Cost-benefit:

| | Deductive as reward | Abductive as reward |
|---|---|---|
| Signal | sharp, binary, cheap | denser, targets what π_φ controls |
| Risk | Goodhart on the label (learn the base rate of "reversed"); memorization confound; routing affects disposition only indirectly | judge-hacking; needs human anchoring; noisier and costlier |

Decision: deductive correctness **gates**, abductive quality is **optimized**.

    R = 1[deductive gate passes] × ( R_abductive + R_coordination − λ · cost )

Gate = disposition match AND prevailing-party match (`gate_pass` in
`deductive_check`). Posture is reported but is a soft penalty, not part of the
gate, so a right-reasoning / wrong-framing answer is not zeroed for a schema
slip. Deductive accuracy is still reported on every run - it is the
memorization control and the transparency metric - it just does not drive
learning. `policy/reward.py` needs updating to this form; today it still has
the additive placeholder.

## D. Coordination metrics: provenance, meaning, limits

Our agents do not negotiate or choose what to share - Scouts always post
everything. So "cooperation" in Yadav et al.'s sense (strategic withholding)
cannot occur. What we measure is **information integration** and **search
coordination**. Say that; do not say "cooperation" unqualified.

| Metric | Provenance | Tells us | Does not tell us |
|---|---|---|---|
| **Coordination Score** (`judge.coordination_score`) | MultiAgentBench (Zhu et al. 2025): Communication 1-5 + Planning 1-5, averaged; validated against six human raters | Judged quality of what Scouts shared and whether the Critic's prunes/backtracks were justified | Anything until **our** judge is calibrated against **our** raters - see `judge.calibrate`; MultiAgentBench reported MAD ≈ 0.38; we treat > 0.75 as not usable for reward |
| **Source Gini** | Gini coefficient; applied to agent contributions by Yadav et al.; **our transfer to "which scout's facts survive" is ours** | Whether reasoning integrates all sources vs. parroting one party | Whether even integration is *good* - a correct answer may rest mostly on the precedent slice. Undefined (reports 0) with one source, e.g. `merged_slice` |
| **Self-BLEU / Distinct-n** (`metrics.branch_diversity_established`) | Zhu et al. 2018 (Texygen); Li et al. 2016 - the standard text-diversity metrics. **GoT defines no diversity metric** (volume and latency are structural) | Lexical spread of the proposed hypotheses | Semantic sameness: three paraphrases of one theory look diverse |
| **Distinct theories** (`judge.distinct_theories`) | Judge-counted; ours | Effective number of *genuinely different* theories - the measure that catches our actual failure mode | Needs the same calibration as the Coordination Score |
| **Depth / pruning** | ToT search mechanics (Yao et al. 2023); depth cap supported by MultiAgentBench's coordination decay past ~7 iterations | The Critic's routing behavior - the thing π_φ controls | Whether the rounds were worth their cost |
| **LLM calls** | Msgs/Task (Yadav et al.); cost (GoT) | Compute spent; retries included | Quality |

The legacy Jaccard `branch_diversity` is kept for continuity of old episodes
and should not be reported going forward.

## E. How we would know coordination *causes* better answers: ablations

Correlation across a handful of cases establishes nothing. The 2×2 grid
(coordination good/bad × task good/bad) tells you *where to look* when
something fails; it does **not** establish that coordination did work. Only
ablations do. `eval/ablations.py`, run with `python -m eval.run_all --mode M`:

| Mode | Removes | Answers |
|---|---|---|
| `single_agent` | everything: one prompt, all slices, straight to memo | **Redundancy test.** If it matches holdings as often as baseline, the pipeline is redundant. Must be run regardless of which 2×2 cell baseline lands in. |
| `merged_slice` | the asymmetric split: one scout sees all slices | Does the *split* matter, or just more context? |
| `auto_advance` | the Critic's routing: always one round, no pruning | Does routing add anything? |
| `random_prune` | the Critic's *judgment*, keeping its shape | Is it the judgment or merely the act of pruning that helps? |
| `oracle_critic` (not yet) | nothing - adds ground truth to the Critic | Upper bound on what better routing could buy |

Causal claim form: *Δ(mode) = metric(baseline) − metric(mode), per case,
across n ≥ 10, and the coordination metric predicts |Δ| per case.* That last
clause - coordination as a **mediator**, not a correlate - is what licenses
"coordination contributed." `eval.report` prints means by case × mode for
exactly this comparison.

If `single_agent` ≈ baseline systematically: the pipeline is redundant for this
task family and the honest conclusion is to revise or retire it, not to tune it.

## F. Case selection: mostly obscure

One well-known anchor case (transparent, established check; also a
memorization-contaminated upper bound), everything else obscure or decided
after training data. Every case carries `well_known` and a
`memorization_note`; deductive accuracy is reported for the two groups
separately. The gap between them is the memorization effect.
