"""NLI-based route matching - the fix for TF-IDF's negation blindness.

THE PROBLEM IT SOLVES. TF-IDF cosine scores lexical overlap, so it cannot
distinguish "waiver requires reliance" from "waiver requires NO reliance" -
nearly identical token sets, opposite rules. Measured on the real Wisconsin
routes (2026-10): a negation-flipped majority rule still routed to "majority"
at 0.207 vs 0.245 for the true one, and a memo using majority vocabulary with
dissent meaning routed to majority outright. The reward was gameable by
vocabulary. Sentence embeddings do not fix this either - they are famously weak
on negation, since both sentences are "about" the same thing.

THE FIX. Natural Language Inference asks a different question: does the
candidate rule ENTAIL the reference rule, or CONTRADICT it? Contradiction
detection is what MNLI-trained models are built for, so negation flips the
label rather than preserving the score.

    route = argmax_i  P(entail | candidate, reference_i)
    credited only if P(entail) > threshold AND the candidate does not
    contradict that reference

Cost: one forward pass of a ~200-400M encoder per reference per rollout.
Milliseconds on GPU, zero API calls - the no-API property is preserved.

    from tot_marl.policy.nli_route import nli_matcher
    cfg = RewardConfig(embed_fn=nli_matcher())
"""
from functools import lru_cache

import numpy as np

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


@lru_cache(maxsize=2)
def _load(model_name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return tok, model


def _label_indices(model) -> dict:
    """Label order differs between MNLI checkpoints; read it off the config
    rather than assuming, which silently inverts entailment and contradiction."""
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    out = {}
    for idx, name in id2label.items():
        if "entail" in name:
            out["entailment"] = idx
        elif "contradict" in name:
            out["contradiction"] = idx
        elif "neutral" in name:
            out["neutral"] = idx
    missing = {"entailment", "contradiction"} - set(out)
    if missing:
        raise ValueError(f"{model.config._name_or_path} has no {missing} label; id2label={id2label}")
    return out


def nli_scores(candidate: str, references: list[str], model_name: str = DEFAULT_MODEL) -> dict:
    """Entailment and contradiction probabilities of candidate -> each reference."""
    import torch
    tok, model = _load(model_name)
    idx = _label_indices(model)
    pairs = [(candidate, r) for r in references]
    enc = tok([p for p, _ in pairs], [h for _, h in pairs], return_tensors="pt",
              truncation=True, max_length=512, padding=True)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    return {"entail": probs[:, idx["entailment"]], "contradict": probs[:, idx["contradiction"]]}


def nli_matcher(model_name: str = DEFAULT_MODEL, contradiction_penalty: float = 1.0):
    """Returns a callable with the embed_fn signature: (candidate, refs) -> scores.

    Score is P(entail) minus a penalty for contradiction, so a rule that states
    the OPPOSITE of a reference is pushed below zero rather than scoring high on
    shared vocabulary. Clipped at 0 because the caller takes an argmax and
    applies a threshold.
    """
    def match(candidate: str, references: list[str]) -> np.ndarray:
        s = nli_scores(candidate, references, model_name)
        return np.clip(s["entail"] - contradiction_penalty * s["contradict"], 0.0, 1.0)
    return match
