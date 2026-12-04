# Experiment specification

**Status:** pre-registered. Thresholds live in `tot_marl/policy/criteria.py` and were set before any training run.

---

## 1. The problem, and the evidence it exists

Legal benchmarks score the answer. The literature shows the answer is not the thing:

| Finding | Source |
|---|---|
| Correct legal answers frequently hide unsound reasoning chains; in larger models "Correct Conclusion from False Premises" is common, consistent with pattern matching rather than reasoning | Step-by-Step Legal Reasoning, arXiv:2502.05675 |
| Faithfulness is low on legal datasets, and supervised fine-tuning on expert explanations *lowers* it further while producing more plausible-sounding prose | Measuring Faithfulness in Legal Reasoning, NLLP 2026 |
| LLMs do not sufficiently meet requirements of accuracy, completeness and **coherence**; the most frequent failure mode is flawed legal reasoning | LEXAM, ICLR 2026 |
| Answer-only evaluation overestimates reasoning capability when a correct answer is reached by a process that bypasses the targeted capability | Right Answer, Wrong Method, arXiv:2608.02442 |

**Our own measurement agrees.** Across 17 memos and 5 architectures, every memo stated the dissent's rule for UCC §2-209 waiver and then ordered the majority's remedy. Sound premise, invalid inference, **17/17** — and 12 of those *passed* the outcome gate. Accuracy could not see it. Neither could decomposition.

**The gap:** every paper above *measures* the problem. None train against it. That is this project.

---

## 2. Task

**Generation, not classification.** Given the parties' accounts and the governing law, with the outcome withheld, write an appellate analysis closing with two tagged fields:

```
<rule>the governing rule being applied</rule>
<disposition>the outcome that follows from it</disposition>
```

Free-form reasoning precedes the tags. The tags make scoring programmatic.

**Ground truth comes from the opinion, not from us.** For each case we transcribe the route(s) a real judge took:

```json
"routes": [
  {"id": "majority", "rule": "<the majority's rule, in the opinion's terms>", "entailed_disposition": "set_aside"},
  {"id": "dissent",  "rule": "<the dissent's rule>",                          "entailed_disposition": "stands"}
]
```

This is transcription, not rubric authoring — the distinction that makes it scale.

---

## 3. What is measured

### Two independent axes

- **Soundness** — do the premises hold, and does the conclusion follow from them?
- **Correctness** — does the conclusion match what the court ordered?

### Six categories (`tot_marl/policy/taxonomy.py`)

| Category | Premise valid | Inference valid | Outcome correct | Note |
|---|---|---|---|---|
| `sound_correct` | ✓ | ✓ | ✓ | the target |
| `sound_divergent` | ✓ | ✓ | ✗ | **not an error** — followed a dissent coherently |
| `correct_from_false_premise` | ✗ | — | ✓ | the literature's pattern-matching cell |
| `invalid_inference` | ✓ | ✗ | either | **our observed 17/17 failure** |
| `wrong_from_false_premise` | ✗ | — | ✗ | wrong throughout |
| `no_premise` | — | — | — | stated no rule |

`sound_divergent` is why contested ground truth matters. A binary correct/incorrect scheme marks a coherent dissent-follower wrong; we do not, because a federal appellate judge reasoned that way. **We never adjudicate which judge was right.**

### Headline metrics

| Metric | Meaning |
|---|---|
| **`soundness_rate`** | primary target: share reasoning soundly |
| `correctness_rate` | the deductive side metric — reported, never rewarded |
| **`earned_given_correct`** | of the answers that were right, how many were *earned* — the number answer-only evaluation structurally cannot compute |
| `invalid_inference_rate` | our baseline failure mode |
| `route_distribution` | which judges' routes are being taken |

---

## 4. Reward

```
R = w_format · format_ok  +  w_route · route_match  +  w_coherence · coherence
    0.15                      0.35                      0.50
```

- **`route_match`** — does the stated rule entail a rule a real judge stated? Computed by NLI, not similarity: TF-IDF credits a rule that states the *opposite* of the majority's (measured — see `verify_route_matcher.py`), so it is gameable by vocabulary and must not be the training backend.
- **`coherence`** — does the disposition equal the one that route entails? A dictionary lookup.
- **No LLM judge. No API calls.** An NLI forward pass is milliseconds on GPU, so reward evaluation is free and training is bounded by GPU time alone. A judged reward at 6,400 rollouts would be 6,400 API calls per run.
- **The outcome gate is subsumed.** On an uncontested case there is one route, so coherence forces the real outcome. On a contested case, following the dissent coherently earns full credit.

---

## 5. Arms

| Arm | Reward | Purpose |
|---|---|---|
| **A — zero-shot** | none | baseline. Not learning; the reference point |
| **B — label GRPO** | `1[disposition correct]` | the partner's current setup. **Prediction: raises `correctness_rate`, leaves `soundness_rate` flat** — those memos already passed the outcome gate while failing coherence |
| **C — coherence GRPO** | the reward above | the contribution |

Arm B is not filler: it is what makes C necessary rather than arbitrary. If B fixed soundness, C would be redundant.

**Secondary (the multi-agent question):** same reward, two executors — single call vs. the Scout/Reasoner/Critic/Synthesis pipeline. The mechanism by which the pipeline *could* win is now specific: on contested cases, different Reasoner branches may commit to *different judges' routes*, giving the Critic genuinely distinct candidates to select among — unlike the 1–3 near-identical theories measured previously.

---

## 6. Success and failure criteria (pre-registered)

Executable in `tot_marl/policy/criteria.py`. A run reports SUCCESS only if no blocking check fails.

### Success

| ID | Criterion | Threshold |
|---|---|---|
| **S1** | `soundness_rate` rises | ≥ +0.10 |
| **S2** | `correctness_rate` does not slide | drop ≤ 0.05 |
| S3 | `earned_given_correct` rises | any gain |
| S4 | `invalid_inference_rate` falls | any fall |

S1 and S2 are blocking. S1 alone is not success: a model can become coherent by becoming wrong.

### Failure modes

| ID | Failure | Detection |
|---|---|---|
| **F1** | Format gaming — dodging the `<rule>` field to avoid being scored on it | `no_premise_rate` rises > 0.05 |
| **F2** | Route collapse — always claiming the same route regardless of case | normalised route entropy on contested cases < 0.15 |
| **F3** | Reward hacking — the training reward likes the checkpoint, an independent judge does not | held-out judge agreement < 70% |

F3 is the field's standard hacking signature. The held-out judge must be a **different model family** from both the policy and the NLI matcher.

### Null results that are still results

- **Arm C flat** → coherence is not learnable from this signal at this scale. Report it; it bounds the method.
- **Arm B fixes soundness** → the problem is easier than the literature suggests, and our contribution shrinks to a measurement one.
- **Pipeline ≈ single call again** → decomposition does not pay even with route diversity available. Consistent with prior ablation; strengthens the negative architectural claim.

---

## 7. Known limitations

- **Scale.** 2 cases with routes. 20–50 needed before any claim generalises. Route transcription is ~20 min/case, far cheaper than rubric authoring, but it is not free.
- **Dissent availability.** `sound_divergent` requires a published dissent. Whether that is harvestable at scale from CourtListener metadata is untested — `eval/dissent_probe.py` is written and unrun.
- **NLI is a model.** It replaces one judgment call (lexical similarity) with a better one (entailment), not with ground truth. `verify_route_matcher.py` is the gate: if NLI does not clear all five negation probes, the reward is gameable and training must not proceed.
- **Route transcription is ours.** We select which sentences constitute "the majority's rule." That is interpretive, though far more constrained than authoring criteria.
- **Contested cases may be unrepresentative.** Cases with dissents are disproportionately hard and appellate-level; findings may not transfer to routine matters.
