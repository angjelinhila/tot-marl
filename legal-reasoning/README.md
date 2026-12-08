# Learning Sound Legal Reasoning

Post-training Qwen3-4B so that its legal reasoning is **sound** — every premise it asserts true and its conclusion following from them — not merely correct. Verifiable rewards computed from LegalBench's gold element labels; no LLM judge anywhere in the loop.

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) (ACL format; source in `paper/`).

## Result in one table

Held-out test set, 581 instances (550 diversity jurisdiction, 31 hearsay). Three cells partition every completion.

| Arm | signal | sound | correct, unsound | wrong | coherence | element acc. |
|---|---|---|---|---|---|---|
| Claude zero-shot (ceiling) | — | 0.983 | 0.012 | 0.005 | 1.000 | 0.991 |
| Phase 0: Qwen zero-shot | none | 0.618 | 0.210 | 0.172 | 0.701 | 0.853 |
| Phase 1: GRPO | verdict label | 0.644 | **0.260** | 0.096 | 0.728 | 0.838 |
| Phase 2: SFT | sound self-samples | 0.754 | 0.196 | 0.050 | 0.821 | 0.877 |
| Phase 2: SFT → DPO | + 264 pairs | 0.842 | 0.129 | **0.029** | 0.921 | 0.914 |
| Phase 2: SFT → GRPO | + soundness reward | **0.890** | **0.065** | 0.045 | **0.945** | **0.952** |
| Phase 3: hearsay SFT | Claude completions filtered by gold + 13 authored | 0.845 | 0.098 | 0.057 | 0.900 | 0.934 |

Label-only RL raised accuracy and *grew* the right-answer-wrong-reason cell. Training on soundness cut it by two thirds. All of the gain is on the deterministic task (diversity); on hearsay, which requires judgment, soundness is 11–13 of 31 at every stage — and the frontier model is at 21 of 31 with a quarter of its correct answers resting on a wrong premise.

## What's here

```
legal_reasoning/policy/rules.py        the task: both rules as element lists, gold derivation, scoring, both rewards, the prompt
tools/legalbench_loader.py      HuggingFace nguha/legalbench -> data/legalbench/{train,test}.jsonl
tools/build_pairs.py            sampled completions -> SFT targets + DPO pairs (the pair policy is documented in the file)
eval/legalbench_baseline.py     score any model (API, local HF, or a dump) on both tracks; per-slice; per-element
eval/classification_metrics.py  verdict and per-element precision / recall / F1 from saved evals
train_legalbench.py             grpo | sft | dpo stages, one LoRA adapter set throughout
tacc/                           the SLURM jobs exactly as run on Lonestar6 (these are the training configs)
tests/                          38 tests; run on a laptop, no GPU, no network
results/                        every evaluation JSON, training curves, classification metrics
figures/                        the paper's figures and the scripts that make them
paper/                          paper.tex, references.bib, ACL style files, compiled PDF
REPRODUCE.md                    step-by-step reproduction, with expected outputs at each step
TACC.md                         running it on Lonestar6
```

## Setup

```bash
pip install -r requirements.txt            # laptop: data, tests, scoring
pip install -r requirements-train.txt      # GPU: training
pytest -q                                  # 38 passed
python -m tools.legalbench_loader --out data/legalbench
```

Expected loader output: all seven tasks at 100% scoreable; 1,935 instances; 1,354 train / 581 test; majority-class baseline 54.8%.

## Reproduction

`REPRODUCE.md` walks every stage with the exact command and a check line. The short form:

```bash
# Phase 0 - zero-shot floor
python -m eval.legalbench_baseline --arm p0_qwen --backend hf --model Qwen/Qwen3-4B-Instruct-2507 --temperature 0
# Phase 1 - GRPO on the verdict label
python train_legalbench.py grpo --reward label --steps 100 --group 8 --max-new-tokens 400 --out checkpoints/p1-label-grpo
# Phase 2a - sample the Phase 1 model, keep sound completions, SFT
python -m eval.legalbench_baseline --arm p1_samples --backend hf --adapter checkpoints/p1-label-grpo --data data/legalbench/train.jsonl --n 8 --temperature 1.0
python -m tools.build_pairs --arm eval/history/legalbench/p1_samples.json
python train_legalbench.py sft --data data/phase2/sft.jsonl --init-from checkpoints/p1-label-grpo --out checkpoints/p2a-sft
# Phase 2b - two branches from the SFT adapters
python train_legalbench.py dpo  --data data/phase2/pairs.jsonl --init-from checkpoints/p2a-sft --out checkpoints/p2b-dpo
python train_legalbench.py grpo --reward coherence --init-from checkpoints/p2a-sft --steps 100 --out checkpoints/abl-grpo-rn
# evaluate any adapter
python -m eval.legalbench_baseline --arm <name> --backend hf --adapter checkpoints/<dir> --temperature 0 --max-new-tokens 1200
python -m eval.classification_metrics --by-task
# Phase 3 - hearsay SFT from the GRPO adapters (needs ANTHROPIC_API_KEY for the teacher samples)
python -m eval.legalbench_baseline --arm claude_hearsay_train --backend anthropic --data data/legalbench/train.jsonl --task hearsay --n 8 --temperature 1.0
python -m tools.hearsay_sft --teacher eval/history/legalbench/claude_hearsay_train.json --handwritten results/hearsay_handwritten.jsonl --replay data/phase2/sft.jsonl --replay-n 600
python train_legalbench.py sft --data data/phase3/sft.jsonl --init-from checkpoints/abl-grpo-rn --epochs 2 --out checkpoints/p3-hearsay-sft
# prompt-definition diagnostic (no training)
python -m eval.legalbench_baseline --arm p0_hearsay_definition --backend hf --task hearsay --prompt-variant definition --temperature 0 --max-new-tokens 1200
```

Each `tacc/*.slurm` file is the corresponding job as it actually ran, with its cap and hyperparameters.

## Data

Public: [`nguha/legalbench`](https://huggingface.co/datasets/nguha/legalbench), CC-BY-4.0, seven rule-application tasks (hearsay, diversity_1–6). The loader rebuilds `data/legalbench/` from it; the directory is not committed. One row of the built format:

```json
{"id": "hearsay-18", "task": "hearsay", "orig_split": "test",
 "text": "On the issue of whether the parties had actually agreed to the contract, the fact that one of the parties had mistaken the identity of the other party.",
 "answer": "No", "slice": "Non-assertive conduct",
 "gold_elements": {"statement": false, "out_of_court": true, "for_truth": true},
 "gold_source": "slice", "elements": ["statement", "out_of_court", "for_truth"]}
```

Gold element labels: diversity ships them (`parties_are_diverse`, `aic_is_met`); hearsay's slice name fixes the element pattern. None were authored by us. The fixed loader builds IDs as task-split-index. The result files use the older task-index form.

## Evaluation

No rubric, no judge. The model emits one tag per element and a verdict; the scorer compares tags to gold and checks the verdict follows from the model's own tags under the rule. The prompt is `rules.py:build_prompt` and Appendix A of the paper. Definitions and the outcome matrix are in the paper §4.

## Results files

`results/` holds the evaluation JSON for every arm (`summary` + every completion with its scores), `curves.txt` (TRL training logs for all four runs), and `classification.json`. `figures/plot_*.py` regenerate every figure from these.

## Known limitations

In the paper's Limitations section. The two that matter most for reading the numbers: soundness is measured on the structured tags, and the prose is trained but not verified; and hearsay is 31 test instances with ±0.16 intervals.
