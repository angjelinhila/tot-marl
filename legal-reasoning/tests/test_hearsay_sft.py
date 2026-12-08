import json, subprocess, sys, tempfile, pathlib
def test_handwritten_gate_rejects_unsound():
    tmp = pathlib.Path(tempfile.mkdtemp())
    inst = {"id": "h1", "task": "hearsay", "answer": "No", "slice": "Non-assertive conduct", "text": "t",
            "gold_elements": {"statement": False, "out_of_court": True, "for_truth": True},
            "elements": ["statement", "out_of_court", "for_truth"], "element_questions": {}}
    (tmp / "train.jsonl").write_text(json.dumps(inst) + "\n")
    good = '<element id="statement">no</element><element id="out_of_court">yes</element><element id="for_truth">yes</element><disposition>No</disposition>'
    bad = good.replace('"statement">no', '"statement">yes').replace('"for_truth">yes', '"for_truth">no')
    (tmp / "hw.jsonl").write_text(json.dumps({"id": "h1", "completion": good}) + "\n" + json.dumps({"id": "h1", "completion": bad}) + "\n")
    r = subprocess.run([sys.executable, "-m", "tools.hearsay_sft", "--train", str(tmp / "train.jsonl"), "--handwritten", str(tmp / "hw.jsonl"), "--out", str(tmp / "o.jsonl")], capture_output=True, text=True)
    assert "REJECT" in r.stdout
    assert len(open(tmp / "o.jsonl").readlines()) == 1
