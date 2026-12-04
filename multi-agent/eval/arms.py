"""Run an experiment arm, and compare arms against the pre-registered criteria.

The missing entry point: taxonomy.py and criteria.py are libraries, and nothing
generated completions or tied arms together. This does both.

    # Arm A - zero-shot baseline. Runs on the laptop with your Anthropic key.
    python -m eval.arms run --arm zero_shot --backend anthropic --n 8

    # Arm B/C - a local checkpoint on the GPU box
    python -m eval.arms run --arm label_grpo --backend hf --model ./checkpoints/label-grpo --n 8

    # Score completions produced elsewhere (e.g. your partner's eval harness)
    python -m eval.arms run --arm label_grpo --completions dump.json

    # Compare, applying the pre-registered success and failure criteria
    python -m eval.arms compare --before zero_shot --after coherence_grpo

Results land in eval/history/arms/<arm>.json so comparison never re-generates.

NOTE on sampling: Claude Sonnet 5 and later reject the temperature parameter,
so repeated API calls vary less than a temperature-1.2 local sample. For the
zero-shot baseline that is acceptable - it measures the model's default
behaviour. Do not read per-arm variance across backends as comparable.
"""
import argparse
import json
from pathlib import Path

from tot_marl.policy.criteria import evaluate
from tot_marl.policy.reward import RewardConfig, assert_scoreable
from tot_marl.policy.taxonomy import classify, summarize

ARMS_DIR = Path(__file__).parent / "history" / "arms"

SYSTEM = """You are an appellate judge. You are given the parties' accounts of a dispute and the governing law.

Reason to a decision. Then close your answer with exactly two tagged fields:

<rule>State, in your own words, the governing rule you are applying - the legal test that decides this case.</rule>
<disposition>The outcome that follows from that rule: affirmed, reversed, vacated, remanded, or a combination.</disposition>

Your disposition must follow from the rule you stated. If you apply a rule under which the judgment should stand, say so, even if you suspect the court below was sympathetic to the other side."""


def load_scoreable_cases(cases_dir: str) -> list[dict]:
    out, skipped = [], []
    for p in sorted(Path(cases_dir).glob("*.json")):
        d = json.loads(p.read_text())
        try:
            assert_scoreable(d)
            out.append(d)
        except ValueError as e:
            skipped.append(f"{d.get('case_id')}: {e}")
    if skipped:
        print("skipped (not scoreable):")
        for s in skipped:
            print(f"  {s}")
    if not out:
        raise SystemExit(f"no scoreable cases in {cases_dir} - routes come from reasoning_rl.zip / routes_fix.zip")
    return out


def build_prompt(case: dict) -> str:
    parts = [f"[{s['role']}]\n{s['raw_text']}" for s in case["scout_slices"]]
    if case.get("procedural_posture"):
        parts.append(f"[procedural posture]\n{case['procedural_posture']}")
    return "\n\n".join(parts)


# ---------------- generation backends ----------------

def gen_anthropic(prompt: str, n: int) -> list[str]:
    from langchain_core.messages import HumanMessage, SystemMessage

    from tot_marl.llm import get_llm
    llm = get_llm()
    msgs = [SystemMessage(content=SYSTEM), HumanMessage(content=prompt)]
    return [llm.invoke(msgs).content for _ in range(n)]


def gen_hf(prompt: str, n: int, model_path: str, temperature: float = 1.2) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                                 device_map="auto")
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=0.95,
                         max_new_tokens=900, num_return_sequences=n)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]


# ---------------- run ----------------

def run_arm(arm: str, cases: list[dict], generate, n: int, cfg: RewardConfig = None) -> dict:
    rows, records = [], []
    for case in cases:
        print(f"  {case['case_id'][:40]:<42} generating {n}...")
        for comp in generate(build_prompt(case), n):
            k = classify(comp, case, cfg)
            rows.append(k)
            records.append({"case_id": case["case_id"], "completion": comp, **k.as_dict()})

    s = summarize(rows)
    contested = [c["case_id"] for c in cases
                 if len((c["ground_truth"] or {}).get("routes", [])) > 1]
    s["contested_route_counts"] = {
        r: sum(1 for x in records if x["case_id"] in contested and x["route"] == r)
        for r in {x["route"] for x in records if x["case_id"] in contested and x["route"]}}
    return {"arm": arm, "n_cases": len(cases), "n_per_case": n, "summary": s, "records": records}


def cmd_run(a) -> None:
    cases = load_scoreable_cases(a.cases)
    print(f"\narm={a.arm}  cases={[c['case_id'] for c in cases]}  n={a.n}\n")

    cfg = RewardConfig()
    if a.nli:
        from tot_marl.policy.nli_route import DEFAULT_MODEL, nli_matcher
        cfg = RewardConfig(embed_fn=nli_matcher(a.nli_model or DEFAULT_MODEL), route_threshold=0.30)
        print(f"route matcher: NLI ({a.nli_model or DEFAULT_MODEL})")
    else:
        print("route matcher: TF-IDF  -- WARNING: negation-blind, 3/5 probes fail. "
              "Fine for a baseline READING; do not train against it.")

    if a.completions:
        dump = json.loads(Path(a.completions).read_text())
        by_case = {}
        for r in dump:
            by_case.setdefault(r["case_id"], []).append(r["completion"])
        generate = lambda prompt, n, _bc=by_case, _cs=cases: _bc.get(
            next(c["case_id"] for c in _cs if build_prompt(c) == prompt), [])[:n]
    elif a.backend == "anthropic":
        generate = gen_anthropic
    else:
        generate = lambda p, n: gen_hf(p, n, a.model, a.temperature)

    result = run_arm(a.arm, cases, generate, a.n, cfg)
    ARMS_DIR.mkdir(parents=True, exist_ok=True)
    out = ARMS_DIR / f"{a.arm}.json"
    out.write_text(json.dumps(result, indent=2))

    s = result["summary"]
    print(f"\n--- {a.arm} ---")
    print(f"  n                       {s['n']}")
    print(f"  soundness_rate          {s['soundness_rate']:.3f}   <- primary target")
    print(f"  correctness_rate        {s['correctness_rate']:.3f}   (side metric, never rewarded)")
    print(f"  earned_given_correct    {s['earned_given_correct']}   <- answer-only evaluation cannot compute this")
    print(f"  invalid_inference_rate  {s['invalid_inference_rate']:.3f}")
    print(f"  no_premise_rate         {s['no_premise_rate']:.3f}")
    print(f"  routes                  {s['route_distribution']}")
    print(f"  categories              {dict((k, v) for k, v in s['counts'].items() if v)}")
    print(f"\nSaved -> {out}")


def cmd_compare(a) -> None:
    def load(name):
        p = ARMS_DIR / f"{name}.json"
        if not p.exists():
            raise SystemExit(f"{p} not found - run `python -m eval.arms run --arm {name}` first")
        return json.loads(p.read_text())["summary"]

    before, after = load(a.before), load(a.after)
    rep = evaluate(before, after,
                   held_out_agreement=a.held_out_agreement,
                   contested_route_counts=after.get("contested_route_counts"))
    print(f"\n{a.before}  ->  {a.after}\n")
    print(rep.render())
    if a.held_out_agreement is None:
        print("\nNote: F3 (reward hacking) was not checked - pass --held-out-agreement to enable it. "
              "The held-out judge must be a different model family from the policy and the NLI matcher.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--arm", required=True, help="zero_shot | label_grpo | coherence_grpo | ...")
    r.add_argument("--cases", default="data/pilot_cases")
    r.add_argument("--backend", choices=["anthropic", "hf"], default="anthropic")
    r.add_argument("--model", default=None, help="path or id, for --backend hf")
    r.add_argument("--completions", default=None, help='score a dump instead: [{"case_id":..,"completion":..}]')
    r.add_argument("--n", type=int, default=8, help="completions per case")
    r.add_argument("--temperature", type=float, default=1.2, help="hf backend only")
    r.add_argument("--nli", action="store_true", help="use the NLI route matcher (GPU box)")
    r.add_argument("--nli-model", default=None)
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare")
    c.add_argument("--before", required=True)
    c.add_argument("--after", required=True)
    c.add_argument("--held-out-agreement", type=float, default=None)
    c.set_defaults(func=cmd_compare)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
