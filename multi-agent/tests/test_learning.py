"""pi_phi: reward shape, GRPO mechanics, feature scaling, and an end-to-end
learning run that must recover a planted contextual optimum. No API calls."""
import numpy as np
import pytest

from eval.environments import SimulatedEnvironment, compute_reward
from eval.train import train
from tot_marl.policy.actions import ACTION_NAMES, ACTIONS, N_ACTIONS, by_name
from tot_marl.policy.features import FeatureScaler, featurize
from tot_marl.policy.grpo import Rollout, grpo_step, group_advantages
from tot_marl.policy.learned import LinearSoftmaxPolicy


def _case(cid, chars, n=3):
    roles = ["plaintiff_facts", "defendant_facts", "prior_case_law"]
    return {"case_id": cid, "scout_slices": [{"scout_id": f"s{i}", "role": roles[i % 3], "raw_text": "x" * (chars // n)}
                                             for i in range(n)],
            "shared_facts": [], "branches": [], "depth": 0, "final_answer": None, "rollout_log": [], "llm_call_count": 0}


SHORT = [_case(f"short-{i}", 900 + 300 * i) for i in range(3)]
LONG = [_case(f"long-{i}", 40000 + 20000 * i) for i in range(3)]


# ---------------- reward ----------------

def test_gate_failure_zeroes_the_reward_regardless_of_checklist():
    assert compute_reward(False, 1.0, 1) == 0.0
    assert compute_reward(True, 1.0, 1) > 0.9


def test_cost_term_prefers_fewer_calls_at_equal_quality():
    assert compute_reward(True, 0.8, 1) > compute_reward(True, 0.8, 15)


def test_reward_never_negative():
    assert compute_reward(True, 0.01, 500) == 0.0


# ---------------- GRPO ----------------

def test_group_advantages_centre_and_scale():
    a = group_advantages([0.1, 0.5, 0.9])
    assert abs(a.mean()) < 1e-9 and a[0] < 0 < a[2]


def test_group_advantages_zero_when_no_variance():
    # every rollout scored the same -> no signal -> no update
    assert np.allclose(group_advantages([0.4, 0.4, 0.4]), 0.0)


def test_grpo_step_raises_probability_of_the_better_action():
    policy = LinearSoftmaxPolicy(seed=0).fit_scaler(SHORT)
    x = policy._x(SHORT[0])
    before = policy.probs(x)[0]
    group = [Rollout(x=x, action=0, reward=1.0), Rollout(x=x, action=3, reward=0.0)]
    grpo_step(policy, [group], lr=1.0, entropy_coef=0.0)
    assert policy.probs(x)[0] > before


def test_grpo_step_is_a_noop_without_reward_variance():
    policy = LinearSoftmaxPolicy(seed=0).fit_scaler(SHORT)
    x = policy._x(SHORT[0])
    theta0 = policy.theta.copy()
    grpo_step(policy, [[Rollout(x=x, action=0, reward=0.5), Rollout(x=x, action=2, reward=0.5)]],
              lr=1.0, entropy_coef=0.0)
    assert np.allclose(policy.theta, theta0)


# ---------------- features / policy ----------------

def test_scaler_separates_short_from_long_cases():
    # The bug found 2026-10-29: unscaled features sit in a narrow positive band,
    # so the bias absorbs the signal and the policy learns one constant action.
    sc = FeatureScaler().fit(SHORT + LONG)
    short_x = sc.transform(SHORT[0])
    long_x = sc.transform(LONG[0])
    assert short_x[1] < 0 < long_x[1]          # log_total_chars now straddles zero


def test_features_contain_no_ground_truth_leakage():
    case = dict(SHORT[0])
    case["ground_truth"] = {"deductive": {"disposition": "Reversed"}}
    assert featurize(case) == featurize(SHORT[0])   # ground truth is ignored entirely


def test_policy_roundtrip_preserves_behaviour(tmp_path):
    p = LinearSoftmaxPolicy(seed=3).fit_scaler(SHORT + LONG)
    p.theta += np.random.default_rng(0).normal(size=p.theta.shape)
    path = tmp_path / "pi.json"
    p.save(path)
    q = LinearSoftmaxPolicy.load(path)
    assert q.greedy(LONG[0])[0] == p.greedy(LONG[0])[0]
    assert np.allclose(q.probs(q._x(SHORT[0])), p.probs(p._x(SHORT[0])))


def test_policy_rejects_checkpoint_from_a_different_action_space(tmp_path):
    import json
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"feature_names": ["bias"], "action_names": list(ACTION_NAMES), "theta": [[0.0] * N_ACTIONS]}))
    with pytest.raises(ValueError):
        LinearSoftmaxPolicy.load(path)


# ---------------- action space ----------------

def test_no_decompose_is_a_first_class_action():
    cfg = by_name("no_decompose")
    assert cfg.decompose is False and cfg.n_branches == 0


def test_merged_deep_keeps_the_split_off_as_a_learnable_control():
    cfg = by_name("merged_deep")
    assert cfg.decompose is True and cfg.split_slices is False


# ---------------- end to end ----------------

def test_training_recovers_the_planted_contextual_optimum():
    """The load-bearing test: if GRPO cannot find a known answer here, a flat
    curve on real data would be uninterpretable."""
    env = SimulatedEnvironment(seed=1)
    cases = SHORT + LONG
    out = train(cases, env, iters=60, group=6, lr=0.6, seed=1, log_every=10_000, optimal_fn=env.optimal_action)
    curve = out["curve"]
    assert curve[-1]["greedy_matches_known_optimum"] == 1.0
    assert curve[-1]["reward"] > curve[0]["reward"]
    # the learned rule is contextual, not constant
    greedy = curve[-1]["greedy"]
    assert not ACTIONS[0].decompose
    assert greedy["short-0"] == "no_decompose"
    assert greedy["long-0"] != "no_decompose"


def test_training_improves_both_evaluation_axes():
    env = SimulatedEnvironment(seed=2)
    out = train(SHORT + LONG, env, iters=60, group=6, lr=0.6, seed=2, log_every=10_000)
    first, last = out["curve"][0], out["curve"][-1]
    assert last["gate_pass_rate"] >= first["gate_pass_rate"]        # task axis
    assert last["checklist"] > first["checklist"]
    assert last["calls"] < first["calls"]                           # cheaper
    assert last["coordination"] > first["coordination"]             # cooperation axis
