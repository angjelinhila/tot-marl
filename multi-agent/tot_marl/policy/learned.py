"""pi_phi itself: a linear-softmax policy over configurations.

Deliberately tiny - 6 features x 6 actions = 36 parameters. With a pilot set of
a handful of cases anything larger memorizes case identity. The LLM stays
frozen; this is the only thing with weights.

Not a neural network on purpose: with this few parameters the learned weights
are directly readable ("long inputs push toward split_deep"), which matters
more for a methods project than capacity.
"""
import json
from pathlib import Path

import numpy as np

from .actions import ACTION_NAMES, N_ACTIONS
from .features import FEATURE_NAMES, N_FEATURES, FeatureScaler, featurize


class LinearSoftmaxPolicy:
    def __init__(self, theta: np.ndarray | None = None, seed: int = 0, scaler: FeatureScaler | None = None):
        # theta[f, a] = weight of feature f for action a
        self.theta = np.zeros((N_FEATURES, N_ACTIONS)) if theta is None else np.asarray(theta, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.scaler = scaler or FeatureScaler()

    def fit_scaler(self, case_states: list) -> "LinearSoftmaxPolicy":
        self.scaler.fit(case_states)
        return self

    def _x(self, case_state: dict) -> np.ndarray:
        return np.asarray(self.scaler.transform(case_state))

    # --- inference ---

    def logits(self, x: np.ndarray) -> np.ndarray:
        return x @ self.theta

    def probs(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x)
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def sample(self, case_state: dict) -> tuple[int, np.ndarray]:
        """Returns (action index, feature vector). Stochastic - GRPO needs the
        exploration, and the group of sampled actions IS the comparison set."""
        x = self._x(case_state)
        return int(self.rng.choice(N_ACTIONS, p=self.probs(x))), x

    def greedy(self, case_state: dict) -> tuple[int, np.ndarray]:
        """Deterministic: what the policy would actually deploy."""
        x = self._x(case_state)
        return int(np.argmax(self.probs(x))), x

    # --- gradient ---

    def grad_log_prob(self, x: np.ndarray, action: int) -> np.ndarray:
        """d/dtheta log pi(a|x) for a linear softmax: outer(x, onehot(a) - p)."""
        p = self.probs(x)
        onehot = np.zeros(N_ACTIONS)
        onehot[action] = 1.0
        return np.outer(x, onehot - p)

    # --- persistence / inspection ---

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"feature_names": list(FEATURE_NAMES), "action_names": list(ACTION_NAMES),
                                 "theta": self.theta.tolist(), "scaler": self.scaler.to_dict()}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "LinearSoftmaxPolicy":
        d = json.loads(Path(path).read_text())
        if list(d["feature_names"]) != list(FEATURE_NAMES) or list(d["action_names"]) != list(ACTION_NAMES):
            raise ValueError("checkpoint was trained with a different feature or action space")
        return cls(theta=np.array(d["theta"]), scaler=FeatureScaler.from_dict(d.get("scaler", {})))

    def describe(self, case_state: dict) -> dict:
        x = self._x(case_state)
        p = self.probs(x)
        return {name: round(float(prob), 3) for name, prob in zip(ACTION_NAMES, p)}
