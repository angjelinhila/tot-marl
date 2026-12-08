# Reproducing the two-track legal reasoning pipeline

This document is sufficient to reproduce the project from nothing. It is written
for a collaborator or an LLM assistant following it step by step. Every command
is given in full. Every file in this package is described. Nothing outside this
package is required except Python, a GPU for the training stages, and two free
accounts (HuggingFace for data, Anthropic for the optional zero-shot baseline).

If you are an LLM reading this: follow the stages in order, run each command
exactly as written from the package root, and read the "Check" line under each
step before proceeding. Do not skip a check. If a check fails, stop and report
the full output rather than improvising.

---

## 0. What this project does, in one paragraph

A small open-weights model (Qwen3-4B) is trained to apply fixed legal rules —
the hearsay rule and the diversity-jurisdiction rule — to fact patterns. We
score two things separately: whether the **verdict** is right (Track V,
verifiable) and whether the **reasoning path** is right — every element of the
rule resolved correctly and the verdict following from those elements (Track N).
Track V is trained with GRPO on the verdict label. Track N is trained with SFT on
the model's own verified-sound completions, then DPO on sound-vs-unsound pairs.
All rewards come from the dataset's gold labels; no LLM judge is in the loop.

---

## 1. Package contents

```
legal-reasoning-pipeline/
├── REPRODUCE.md                   this file
├── requirements.txt               core deps - laptop, all tests
├── requirements-train.txt         GPU deps - training only
├── .env.example                   copy to .env, add ANTHROPIC_API_KEY
├── legal_reasoning/
│   ├── llm.py                     minimal Anthropic client (zero-shot arm only)
│   └── policy/rules.py            THE CORE: fixed rules, gold-element derivation, scoring, rewards, prompt
├── tools/
│   ├── legalbench_loader.py       HuggingFace -> data/legalbench/{train,test}.jsonl
│   └── build_pairs.py             sampled completions -> SFT targets + DPO pairs
├── eval/
│   └── legalbench_baseline.py     score any model on both tracks; writes eval/history/legalbench/<arm>.json
├── train_legalbench.py            grpo | sft | dpo stages, one LoRA adapter set throughout
├── TACC.md                        running everything on Lonestar6 (INF 385T conventions)
├── tacc/                          setup_env.sh, env.sh, smoke.sh, one .slurm per phase
└── tests/                         31 tests, all run on a laptop with no GPU and no network
```

### What each file does

**`legal_reasoning/policy/rules.py`** — everything that defines the task.
- `HEARSAY`, `DIVERSITY`: each `Rule` holds the ordered element ids, the question
  for each element, `entail(elements) -> "Yes"|"No"` (the fixed Boolean rule),
  and `gold_elements(instance) -> {element: bool}`.
- Hearsay gold elements come from the dataset's `slice` field via
  `HEARSAY_SLICE_TO_ELEMENTS`. Diversity gold elements come from the dataset's
  `parties_are_diverse` and `aic_is_met` fields (a regex text parser is a
  fallback only).
- `build_prompt(inst)`: the one prompt both tracks use. Asks for free-form
  analysis then `<element id="...">yes|no</element>` per element and
  `<disposition>Yes|No</disposition>`.
- `score(completion, inst, task) -> ElementScore`: parses tags, compares to
  gold, computes `correct`, `element_accuracy`, `coherent`, `sound`, `category`,
  `reward`.
- `label_reward(completion, inst)`: Track V reward, +1 / 0 / −0.5.
- `as_text(content)`: normalises any model-response shape to a string. The
  Anthropic client returns a list of content blocks; this is what prevents a
  `TypeError` on scoring.

**`tools/legalbench_loader.py`** — pulls seven tasks from `nguha/legalbench`,
derives gold elements, resplits 70/30 with a fixed seed, writes JSONL. Prints
scoreable % per task; the full run should show 100% for all seven.

**`eval/legalbench_baseline.py`** — generates one or more completions per test
instance (Anthropic API, a local HF checkpoint, or a dump of completions made
elsewhere), scores them, prints both tracks plus per-slice and per-element
error rates, and saves every completion so pair-building can read it.

**`tools/build_pairs.py`** — reads a baseline run made with `--n > 1`, keeps
sound completions as SFT targets, and builds DPO pairs (chosen = sound,
rejected = unsound, same instance, preferring same-verdict-different-elements).

**`train_legalbench.py`** — `grpo`, `sft`, `dpo` stages. All train the same
LoRA adapters; `--init-from` continues from a previous stage.

---

## 2. Environment

### 2.1 Laptop (data, baseline with API, all tests)

```bash
python --version                    # 3.11 or 3.12
pip install -r requirements.txt
pip install datasets                # for the loader
cp .env.example .env                # then put your ANTHROPIC_API_KEY in it
pytest -q
```

**Check:** `31 passed`. If `ModuleNotFoundError`, you are not in the package root
or `pip install` did not finish.

### 2.2 GPU machine (training, local-model baselines)

**On TACC Lonestar6, follow `TACC.md` instead of this subsection** — it has the
setup script, one SLURM job per phase, and SU accounting, all following the
INF 385T HW0 conventions. The rest of this section is for any other GPU machine.

One A100-40GB or better. Same package root.

```bash
pip install -r requirements.txt -r requirements-train.txt
python -c "import torch, trl, peft; print(torch.cuda.is_available(), trl.__version__, peft.__version__)"
```

**Check:** prints `True <trl version> <peft version>`. TRL ≥ 0.12.

### 2.3 Moving files between machines

`data/legalbench/` is built on either machine (it only needs HuggingFace
access). `checkpoints/` live on the GPU box. `eval/history/legalbench/*.json`
are small and should be copied back to wherever you write up results.

---

## 3. Stage A — build the dataset

```bash
python -m tools.legalbench_loader --tasks hearsay diversity_1 --inspect
```

**Check:** prints each task's row count and field names. Hearsay fields include
`slice`; diversity fields include `parties_are_diverse` and `aic_is_met`. If
either field is missing the dataset schema has changed; stop.

```bash
python -m tools.legalbench_loader --out data/legalbench
```

**Check (exact values from the 2026-11-16 run):**
```
  hearsay      rows=  99  scoreable=  99  (100%)
  diversity_1  rows= 306  scoreable= 306  (100%)
  ... diversity_2 through diversity_6 likewise ...
total scoreable 1935  ->  train 1354, test 581
label mix {'No': 1061, 'Yes': 874}  majority-class baseline 54.8%
```
If any task is below 100% scoreable, the gold-element derivation failed for
those rows. Do not proceed with a partial corpus.

Each row of `train.jsonl` / `test.jsonl`:
```json
{"id": "hearsay-12", "task": "hearsay", "rule": "hearsay", "orig_split": "test",
 "text": "<fact pattern>", "answer": "Yes", "slice": "Standard hearsay",
 "gold_elements": {"statement": true, "out_of_court": true, "for_truth": true},
 "gold_source": "slice", "elements": ["statement", "out_of_court", "for_truth"],
 "element_questions": {"statement": "...", ...}}
```

---

## 4. Stage B — Phase 0, zero-shot floor

### 4.1 Frontier model (laptop, API)

```bash
python -m eval.legalbench_baseline --arm zero_shot_claude --limit 20      # smoke test, 20 calls
python -m eval.legalbench_baseline --arm zero_shot_claude                 # 581 calls, roughly $3-4
```

### 4.2 The model we will train (GPU box) — this is the real Phase 0

```bash
python -m eval.legalbench_baseline --arm p0_qwen --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --temperature 0
```

**Check:** output has a `TRACK V` block and a `TRACK N` block. Read these three
lines first:
- `format ok` — share of completions that emitted all tags. If below ~0.8 the
  prompt is not being followed; everything downstream is unreliable.
- `element error rate` — which element is wrong most.
- `earned | correct` — of correct verdicts, share soundly reasoned. **This is
  the headline Track N number.**

Also read `by slice / task`. Hearsay is 31 of 581 test rows; report it
separately throughout.

Output saved to `eval/history/legalbench/p0_qwen.json`.

**Re-scoring without regenerating.** The scorer can change (bug fix, new metric); the completions should not. `python -m eval.legalbench_baseline --arm p0_qwen_v2 --rescore p0_qwen` re-scores the saved completions with the current scorer and zero API calls. Always re-score rather than re-generate when only the scorer changed.

---

## 5. Stage C — Phase 1, Track V (GRPO on the verdict label)

```bash
python train_legalbench.py grpo --reward label \
    --train data/legalbench/train.jsonl --steps 200 --group 8 \
    --out checkpoints/p1-label-grpo
```

Roughly 3–5 hours on one A100. Then evaluate:

```bash
python -m eval.legalbench_baseline --arm p1_label_grpo --backend hf \
    --model checkpoints/p1-label-grpo --temperature 0
```

**Check — the gate to Phase 2:** `correctness` must be clearly above 0.548
(majority class). If it is not, Phase 1 did not learn; raise `--steps`, check
for zero-advantage groups (see §8), and do not proceed.

**Pre-registered prediction:** `correctness` rises relative to Phase 0;
`soundness` and `earned | correct` move little. If soundness also rises
substantially, note it — it weakens the motivation for Track N and is itself a
finding.

---

## 6. Stage D — Phase 2, Track N

### 6.1 Sample from the Phase 1 model on the TRAIN split

```bash
python -m eval.legalbench_baseline --arm p1_samples --backend hf \
    --model checkpoints/p1-label-grpo --data data/legalbench/train.jsonl \
    --n 8 --temperature 1.0
```

1,354 × 8 = 10,832 completions. This is the only expensive generation step.

### 6.2 Build SFT targets and DPO pairs

```bash
python -m tools.build_pairs --arm eval/history/legalbench/p1_samples.json \
    --instances data/legalbench/train.jsonl --out data/phase2
```

**Check:** prints `SFT targets`, `DPO pairs`, and `minimal` count. You want
hundreds of pairs with a high minimal fraction. The two NOTE lines diagnose the
two ways this can come up short (policy already sound on most instances, or
rarely sound). If pairs are scarce, re-sample with `--n 16` or restrict
`--instances` to the harder tasks.

### 6.3 SFT warm-start (format and habit), from Phase 1 adapters

```bash
python train_legalbench.py sft --data data/phase2/sft.jsonl \
    --init-from checkpoints/p1-label-grpo --epochs 1 --out checkpoints/p2a-sft
```

### 6.4 DPO, from the SFT adapters

```bash
python train_legalbench.py dpo --data data/phase2/pairs.jsonl \
    --init-from checkpoints/p2a-sft --epochs 1 --beta 0.1 --out checkpoints/p2b-dpo
```

### 6.5 Evaluate

```bash
python -m eval.legalbench_baseline --arm p2_dpo --backend hf \
    --model checkpoints/p2b-dpo --temperature 0
```

### 6.6 Iterate (recommended, 2–3 rounds)

Re-run 6.1 with `--model checkpoints/p2b-dpo`, then 6.2, then 6.4 with
`--init-from checkpoints/p2b-dpo` and a new `--out`. Pairs must come from the
current policy; stale pairs teach lessons already learned.

---

## 7. Success and failure criteria (fixed before training)

Compare `p2_dpo` to `p1_label_grpo` in their JSON summaries.

**Success requires both:**
- `soundness` up by at least **0.10**
- `correctness` down by at most **0.05**

**Any of these blocks a success claim regardless:**
- `format ok` (1 − no_premise rate) falls by more than 0.05 — the model learned
  to dodge the tags
- element distribution collapses (one element always "yes" or always "no"
  regardless of facts) — check `element error rate` per element
- a hand-checked sample of 30 completions shows prose contradicting tags in
  more than ~10% — the tags have decoupled from the reasoning

**Null results are results.** Flat soundness after Phase 2 bounds the method.
Soundness rising in Phase 1 means label-RL teaches the path by proxy. Report
either plainly.

---

## 8. Known pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `TypeError: expected string or bytes-like object, got 'list'` | Anthropic client returned content blocks | already handled by `as_text`; if you see it, you have an old `rules.py` |
| GRPO loss flat, reward curve flat | most groups have identical rewards → zero advantage → no gradient | raise `--temperature` to 1.2; enable dynamic sampling in `GRPOConfig` if your TRL version exposes it (DAPO); confirm `--group 8` |
| `format ok` low at Phase 0 | base model ignores the tag instruction | run 6.1–6.3 (SFT) **before** Phase 1 to teach the format, then GRPO |
| Few DPO pairs | policy already sound, or never sound, on most instances | see §6.2 NOTE lines; sample more or pick harder tasks |
| TRL constructor error (`unexpected keyword`) | TRL API shifted between releases | check `trl.__version__`; the usual culprits are `processing_class` vs `tokenizer` and `max_length` vs `max_seq_length` |
| Scoreable % below 100 in the loader | dataset schema changed | run `--inspect`, compare field names to §3 |
| `!! N instance(s) have NO gold elements` in the baseline output | instance rows lack `gold_elements` | rebuild with the loader; never trust Track N numbers while this line is present |
| Soundness exactly 0.00 on a whole task while correctness is 1.00 | gold was missing and (before 2026-11-16) silently scored as unsound | now impossible: missing gold is its own excluded category. Re-score old runs with `--rescore ARM` |
| Hearsay headline looks different from diversity | expected — different reasoning type | always report per task |

---

## 9. What is and is not tested

Tested (31 tests, run anywhere): gold-element derivation for both rules,
scoring on every category, reward ordering, `as_text` on every response shape,
loader row conversion, baseline summary, pair-construction policy, trainer
reward dispatch and data plumbing.

**Not tested:** the TRL trainer constructors and the HF generation path. Both
need a GPU. Expect the first training run to possibly need one keyword
adjusted for the installed TRL version. The reward computation underneath is
the tested part, so a constructor fix does not change what is being optimised.

---

## 10. Reporting

For each arm, the JSON in `eval/history/legalbench/` has `summary` with every
number used in the writeup and `records` with every completion. Report:

- Track V: `correctness` against 0.548, on the full test split and on
  `orig_split == "test"` rows only (LegalBench's official test set, for
  comparison to the 20 published models).
- Track N: `element_accuracy`, `coherence`, `soundness`, `earned_given_correct`.
- Per task, with hearsay separate. Per slice for hearsay.
- `element_error_rate` before and after each phase.
- Three seeds and bootstrap intervals once the single-seed pipeline works.

---

## 11. Provenance

- Dataset: Guha et al. 2023, *LegalBench*, arXiv:2308.11462,
  `huggingface.co/datasets/nguha/legalbench`, CC-BY-4.0 (hearsay, diversity).
- Soundness/correctness framing: Mishra et al. 2025, arXiv:2502.05675.
- GRPO: Shao et al. 2024, arXiv:2402.03300. Dynamic sampling: Yu et al. 2025
  (DAPO), arXiv:2503.14476.
- DPO: Rafailov et al. 2023, arXiv:2305.18290.
- Package built November 2026. Dataset numbers in §3 are from the run of
  2026-11-16.
