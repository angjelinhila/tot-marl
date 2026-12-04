from eval.classification_metrics import element_metrics, verdict_metrics


def R(gold, disp, ge=None, me=None, task="hearsay"):
    return {"gold": gold, "disposition": disp, "gold_elements": ge or {}, "elements": me or {}, "task": task}


def test_verdict_prf_and_abstention():
    rec = [R("Yes", "Yes"), R("Yes", "No"), R("No", "No"), R("No", "Yes"), R("Yes", "")]   # last abstains
    v = verdict_metrics(rec)
    assert v["abstained"] == 1
    # Yes: tp=1 fp=1 fn=2 (one wrong, one abstain) -> P .5 R .333
    assert v["Yes"]["precision"] == 0.5 and v["Yes"]["recall"] == 0.333
    assert v["accuracy"] == 0.4
    assert 0 < v["macro_f1"] < 1


def test_element_prf_localises_over_application():
    # model says for_truth=True on everything; gold is True half the time
    rec = [R("Yes", "Yes", {"for_truth": True}, {"for_truth": True}),
           R("No", "No", {"for_truth": False}, {"for_truth": True}),
           R("Yes", "Yes", {"for_truth": True}, {"for_truth": True}),
           R("No", "No", {"for_truth": False}, {"for_truth": True})]
    em = element_metrics(rec)["for_truth"]
    assert em["recall"] == 1.0 and em["precision"] == 0.5     # catches all true cases, over-predicts
    assert em["fp"] == 2


def test_missing_element_tag_counts_as_abstention_not_fp():
    rec = [R("Yes", "Yes", {"statement": True}, {}), R("No", "No", {"statement": False}, {})]
    em = element_metrics(rec)["statement"]
    assert em["fp"] == 0 and em["fn"] == 1
