"""Retrieval probe: citation matching, statute filtering, recall math.
No network - search is injected."""
from eval.retrieval_probe import is_case_citation, naive_query, parse_target, probe_case, recall_at_k, result_matches


def test_statutory_citations_are_not_scoreable():
    assert is_case_citation("Webb v. Jarvis, 575 N.E.2d 992 (Ind. 1991)")
    assert is_case_citation("Williams v. Cingular Wireless, 809 N.E.2d 473 (Ind. Ct. App. 2004)")
    assert not is_case_citation("U.C.C. § 2-209(4)")
    assert not is_case_citation("42 U.S.C. § 1983")


def test_result_matches_on_name_despite_suffixes():
    t = parse_target("Webb v. Jarvis, 575 N.E.2d 992 (Ind. 1991)")
    assert result_matches(t, {"caseName": "Webb v. Jarvis, M.D.", "citation": []})
    assert not result_matches(t, {"caseName": "Smith v. Jones", "citation": []})


def test_result_matches_on_reporter_citation():
    t = parse_target("Williams v. Cingular Wireless, 809 N.E.2d 473 (Ind. Ct. App. 2004)")
    assert result_matches(t, {"caseName": "Totally Different Name", "citation": ["809 N.E.2d 473"]})


def test_recall_reports_rank_and_misses():
    targets = [parse_target("Webb v. Jarvis, 575 N.E.2d 992 (Ind. 1991)"),
               parse_target("Williams v. Cingular Wireless, 809 N.E.2d 473 (Ind. Ct. App. 2004)")]
    results = [{"caseName": "Other", "citation": []}, {"caseName": "Webb v. Jarvis", "citation": []}]
    out = recall_at_k(targets, results)
    assert out["recall"] == 0.5
    assert out["found"][0]["rank"] == 2
    assert "Williams" in out["missing"][0]["citation"]


def test_naive_query_excludes_the_precedent_slice():
    case = {"scout_slices": [
        {"role": "plaintiff_facts", "raw_text": "collision delivery driver stop sign"},
        {"role": "prior_case_law", "raw_text": "Webb Jarvis foreseeability balancing"}]}
    q = naive_query(case)
    assert "collision" in q and "Webb" not in q and "Jarvis" not in q


def test_probe_case_skips_statute_only_cases(capsys):
    meta = {"case_id": "wisc", "scout_slices": [{"role": "plaintiff_facts", "raw_text": "contract goods"}],
            "ground_truth": {"citations": ["U.C.C. § 2-209(2)", "U.C.C. § 2-209(4)"]}}
    out = probe_case(meta, k=10, search_fn=lambda *a, **k: [], verbose=False)
    assert "skipped" in out and len(out["statutory_citations"]) == 2


def test_probe_case_scores_naive_and_doctrinal_separately():
    meta = {"case_id": "oller", "scout_slices": [{"role": "plaintiff_facts", "raw_text": "delivery driver stop sign crash"}],
            "ground_truth": {"citations": ["Williams v. Cingular Wireless, 809 N.E.2d 473 (Ind. Ct. App. 2004)"]},
            "retrieval_probe": {"doctrinal_queries": ["third party technology provider duty"]}}

    def fake_search(q, k=25, court=None):
        # the doctrinal query finds it; the naive one does not - the hypothesis
        return [{"caseName": "Williams v. Cingular Wireless", "citation": ["809 N.E.2d 473"]}] if "third party" in q else [{"caseName": "Unrelated", "citation": []}]

    out = probe_case(meta, k=10, search_fn=fake_search, verbose=False)
    assert out["queries"]["naive"]["recall"] == 0.0
    assert out["queries"]["doctrinal_1"]["recall"] == 1.0


def test_search_refuses_without_a_token(monkeypatch):
    # The v4 API authenticates every request; a missing token should say so
    # rather than surfacing a bare 401 (what happened on the first real run).
    import pytest
    from eval import retrieval_probe as RP
    monkeypatch.delenv("COURTLISTENER_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="COURTLISTENER_TOKEN"):
        RP.search("anything")
