"""Train on LegalBench rule-application instances. Three stages, one script.

    # Phase 1 - Track V: GRPO on the verdict label
    python train_legalbench.py grpo --reward label \
        --train data/legalbench/train.jsonl --out checkpoints/p1-label-grpo

    # Phase 2a - SFT on rejection-sampled sound completions, from the Phase 1 adapters
    python train_legalbench.py sft --data data/phase2/sft.jsonl \
        --init-from checkpoints/p1-label-grpo --out checkpoints/p2a-sft

    # Phase 2b - DPO on sound-vs-unsound pairs, from 2a
    python train_legalbench.py dpo --data data/phase2/pairs.jsonl \
        --init-from checkpoints/p2a-sft --out checkpoints/p2b-dpo

    # Ablation - GRPO directly on the reasoning reward
    python train_legalbench.py grpo --reward coherence \
        --train data/legalbench/train.jsonl --init-from checkpoints/p1-label-grpo --out checkpoints/abl-grpo-rn

Every stage trains the SAME LoRA adapters (rank 16, attention + MLP). --init-from
loads an earlier stage's adapters and keeps training them, so the final
checkpoint is one adapter set that has seen every signal in sequence.

Rewards are computed by legal_reasoning.policy.rules from the dataset's gold labels.
No API calls occur during training.

Requires torch, transformers, trl, peft, datasets (requirements-train.txt).
Written against TRL >= 0.12; the trainer constructors have shifted across TRL
releases, so the first run on a new TRL may need a keyword renamed. The reward
and data code is tested; the TRL wiring is not testable without a GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from legal_reasoning.policy.rules import as_text, build_prompt, label_reward, score

SYSTEM = ("You are a careful law student applying a fixed legal rule to a fact pattern. "
          "Work element by element. Your final verdict must follow from your element answers.")

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------- rewards (Track V and Track N) ----------------

def reward_label(completion: str, inst: dict) -> float:
    return label_reward(completion, inst)


def reward_coherence(completion: str, inst: dict) -> float:
    return score(completion, inst, inst["task"]).reward


REWARDS = {"label": reward_label, "coherence": reward_coherence}


# ---------------- data ----------------

def read_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path)]


def chat(prompt: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


# ---------------- model loading ----------------

def load_policy(base: str, init_from: str | None, lora_r: int):
    import torch
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)

    if init_from:
        model = PeftModel.from_pretrained(model, init_from, is_trainable=True)
        peft_cfg = None
        print(f"continuing adapters from {init_from}")
    else:
        peft_cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                              target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    return tok, model, peft_cfg


# ---------------- stages ----------------

def stage_grpo(a) -> None:
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    rows = read_jsonl(a.train)
    if a.limit:
        rows = rows[:a.limit]
    reward_fn = REWARDS[a.reward]

    # Dataset columns other than `prompt` are passed to reward_funcs as kwargs
    # (lists aligned with completions), which is how each completion finds its
    # own instance for scoring.
    ds = Dataset.from_list([{"prompt": chat(build_prompt(r)), "inst_json": json.dumps(r)} for r in rows])

    def reward_funcs(prompts, completions, inst_json, **kw):
        out = []
        for comp, ij in zip(completions, inst_json):
            text = as_text(comp[-1]["content"] if isinstance(comp, list) else comp)
            out.append(reward_fn(text, json.loads(ij)))
        return out

    tok, model, peft_cfg = load_policy(a.model, a.init_from, a.lora_r)
    cfg = GRPOConfig(
        output_dir=a.out, learning_rate=a.lr, num_generations=a.group,
        max_steps=a.steps, temperature=a.temperature, max_completion_length=a.max_new_tokens,
        per_device_train_batch_size=a.group, gradient_accumulation_steps=a.grad_accum,
        logging_steps=5, save_steps=a.save_steps, report_to="none", bf16=True,
        gradient_checkpointing=True, max_prompt_length=1024,
    )
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=reward_funcs,
                          args=cfg, train_dataset=ds, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out)
    print(f"saved -> {a.out}   (reward={a.reward}, steps={a.steps}, group={a.group})")
    print("NOTE: if most groups show zero advantage (all samples identical reward), enable dynamic "
          "sampling in GRPOConfig for your TRL version or raise --temperature.")


def stage_sft(a) -> None:
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    rows = read_jsonl(a.data)
    if a.limit:
        rows = rows[:a.limit]
    ds = Dataset.from_list([{"messages": chat(r["prompt"]) + [{"role": "assistant", "content": r["completion"]}]}
                            for r in rows])
    tok, model, peft_cfg = load_policy(a.model, a.init_from, a.lora_r)
    cfg = SFTConfig(output_dir=a.out, learning_rate=a.lr, num_train_epochs=a.epochs,
                    per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                    logging_steps=5, save_steps=a.save_steps, report_to="none", bf16=True,
                    max_length=a.max_len, gradient_checkpointing=True)
    trainer = SFTTrainer(model=model, processing_class=tok, args=cfg, train_dataset=ds, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out)
    print(f"saved -> {a.out}   (SFT on {len(rows)} sound completions, {a.epochs} epoch(s))")


def stage_dpo(a) -> None:
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    rows = read_jsonl(a.data)
    if a.limit:
        rows = rows[:a.limit]
    ds = Dataset.from_list([{"prompt": chat(r["prompt"]),
                             "chosen": [{"role": "assistant", "content": r["chosen"]}],
                             "rejected": [{"role": "assistant", "content": r["rejected"]}]} for r in rows])
    tok, model, peft_cfg = load_policy(a.model, a.init_from, a.lora_r)
    cfg = DPOConfig(output_dir=a.out, learning_rate=a.lr, num_train_epochs=a.epochs, beta=a.beta,
                    per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                    logging_steps=5, save_steps=a.save_steps, report_to="none", bf16=True,
                    max_length=a.max_len, gradient_checkpointing=True)
    # With a PEFT model, TRL uses the adapter-disabled base as the implicit reference policy.
    trainer = DPOTrainer(model=model, ref_model=None, processing_class=tok, args=cfg,
                         train_dataset=ds, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out)
    n_min = sum(1 for r in rows if r.get("minimal"))
    print(f"saved -> {a.out}   (DPO on {len(rows)} pairs, {n_min} minimal, beta={a.beta})")


# ---------------- CLI ----------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["grpo", "sft", "dpo"])
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--init-from", default=None, help="adapter checkpoint to continue from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N rows (smoke test)")
    ap.add_argument("--max-len", type=int, default=2048)
    # grpo
    ap.add_argument("--train", default="data/legalbench/train.jsonl")
    ap.add_argument("--reward", choices=sorted(REWARDS), default="label")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=600)
    # sft / dpo
    ap.add_argument("--data", default=None)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.1, help="DPO temperature")
    a = ap.parse_args()

    if a.stage in ("sft", "dpo") and not a.data:
        raise SystemExit(f"{a.stage} needs --data (from tools/build_pairs.py)")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"grpo": stage_grpo, "sft": stage_sft, "dpo": stage_dpo}[a.stage](a)


if __name__ == "__main__":
    main()
