# LegalBench rule-application: loader + fixed-rule checker

Drop these three files into the repo root (they land in `tot_marl/policy/`,
`tools/`, `tests/`). Nothing else in the repo is touched or required.

## Get the data (public, CC-BY-4.0 for hearsay and diversity)

    pip install datasets
    python -m tools.legalbench_loader --tasks hearsay diversity_1 --inspect   # see real fields first
    python -m tools.legalbench_loader --out data/legalbench                   # all 7 rule-application tasks

Read the printed **parse rate**. The diversity template regex in
`tot_marl/policy/rules.py` was written against the documented shape, not the
live data. If scoreable% is low for diversity, paste two rows from `--inspect`
back and the regex gets fixed in one turn. Do not train on a low parse rate.

## What you get

`data/legalbench/{train,test}.jsonl`, each row:

    text, answer (Yes/No), slice, task, gold_elements {element: bool},
    element_questions, orig_split

`gold_elements` is the point: per-instance element labels with no judge.
Hearsay derives them from the dataset's `slice`; diversity parses them from
the template text.

## Scoring a completion

    from tot_marl.policy.rules import score, label_reward, build_prompt
    s = score(completion, inst, inst["task"])
    s.correct            # Track V: disposition matches gold
    s.element_accuracy   # Track N: share of elements matching gold
    s.coherent           # Track N: disposition follows from the model's OWN elements
    s.sound              # all elements right AND coherent
    s.category           # sound_correct / correct_from_false_premise / invalid_inference / ...
    s.reward             # 0.15*format + 0.85*element_acc*(1 if coherent else 0.5)
    label_reward(completion, inst)   # Track V reward: +1 / 0 / -0.5

A right answer through wrong elements scores 0.43; a wrong answer through
mostly-right elements scores 0.72. That is deliberate and it is the thesis.

## Published comparators

LegalBench paper (arXiv:2308.11462) reports 20 models on these exact tasks;
rule-application there was hand-graded with a gradebook. Our element accuracy
is the automatic analogue. Report both the official test split (`orig_split ==
"test"`) and the resplit.
