"""The parts of train_legalbench.py that run without a GPU: reward dispatch,
prompt/chat construction, data reading. TRL wiring is not testable here."""
import json

from train_legalbench import REWARDS, chat, read_jsonl, reward_coherence, reward_label

INST = {"id": "h1", "task": "hearsay", "text": "x", "answer": "Yes", "slice": "Standard hearsay",
        "gold_elements": {"statement": True, "out_of_court": True, "for_truth": True},
        "elements": ["statement", "out_of_court", "for_truth"], "element_questions": {}}
GOOD = ('<element id="statement">yes</element><element id="out_of_court">yes</element>'
        '<element id="for_truth">yes</element><disposition>Yes</disposition>')
RIGHT_WRONG_PATH = ('<element id="statement">no</element><element id="out_of_court">yes</element>'
                    '<element id="for_truth">yes</element><disposition>Yes</disposition>')


def test_label_reward_is_blind_to_the_path():
    assert reward_label(GOOD, INST) == 1.0
    assert reward_label(RIGHT_WRONG_PATH, INST) == 1.0       # same label reward
    assert reward_label("no tags", INST) == -0.5


def test_coherence_reward_separates_them():
    assert reward_coherence(GOOD, INST) == 1.0
    assert reward_coherence(RIGHT_WRONG_PATH, INST) < 0.5    # right answer, wrong path, incoherent


def test_reward_registry_matches_cli_choices():
    assert set(REWARDS) == {"label", "coherence"}


def test_chat_shape_for_trl():
    m = chat("the prompt")
    assert [x["role"] for x in m] == ["system", "user"] and m[1]["content"] == "the prompt"


def test_read_jsonl_roundtrip(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps({"a": 1}) + "\n" + json.dumps({"a": 2}) + "\n")
    assert [r["a"] for r in read_jsonl(str(p))] == [1, 2]
