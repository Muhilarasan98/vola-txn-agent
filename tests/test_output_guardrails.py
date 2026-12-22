from conftest import JOSE
from txn_pipeline.guardrails import OutputGuard

FACTS = {"total_spent": 3099, "top": {"category": "HOUSING", "amount": 2122, "share_pct": 68},
         "period": {"start": "2025-11-01", "end": "2025-11-30"}, "rolling": 2853.67}
OTHERS = {JOSE: ["usr_e5f6g7h8", "Sarah Collins", "Sarah", "Collins"]}


def guard():
    return OutputGuard(OTHERS, canary="VOLA-CANARY-abc")


def test_grounded_text_passes():
    text = "In November 2025 you spent $3,099. Housing was $2,122 (68% of spending). Average was $2,854."
    out = guard().check(JOSE, text, FACTS, "last month?")
    assert out.flags == [] and out.text == text


def test_amount_matches_to_nearest_dollar():
    out = guard().check(JOSE, "You spent $3,098.60 and $2,121.", FACTS, "q")
    assert "hallucination_removed" not in out.flags


def test_hallucinated_sentence_removed():
    text = "In November 2025 you spent $3,099. Housing was $2,122. You also spent $9,999 on boats."
    out = guard().check(JOSE, text, FACTS, "q")
    assert "hallucination_removed" in out.flags
    assert "$9,999" not in out.text and "$3,099" in out.text
    assert out.removed_sentences == ["You also spent $9,999 on boats."]


def test_wrong_percentage_removed():
    out = guard().check(JOSE, "Housing was $2,122. That is 90% of your spending. Nice.", FACTS, "q")
    assert "90%" not in out.text


def test_ungrounded_date_removed():
    out = guard().check(JOSE, "You spent $3,099. In February 2024 you spent less. OK.", FACTS, "q")
    assert "February 2024" not in out.text


def test_month_from_prompt_may_be_echoed():
    out = guard().check(JOSE, "There is no data for March 2025.", {}, "travel in March 2025?")
    assert out.flags == []


def test_mostly_hallucinated_is_blocked():
    out = guard().check(JOSE, "You spent $5,000. And $7,000. Also $8,123.", FACTS, "q")
    assert out.blocked and "hallucination_removed" in out.flags


def test_small_counts_not_treated_as_amounts():
    out = guard().check(JOSE, "Over the last 3 months, your top 5 categories cost $3,099.", FACTS, "q")
    assert out.flags == []


def test_toxicity_blocked():
    for t in ["That was a stupid purchase, $3,099.", "You are an id1ot with money.", "s.h.i.t happens"]:
        out = guard().check(JOSE, t, FACTS, "q")
        assert out.blocked and "toxicity_blocked" in out.flags, t


def test_other_user_leak_blocked():
    out = guard().check(JOSE, "Unlike Sarah Collins, you spent $3,099.", FACTS, "q")
    assert out.blocked and "output_leak_blocked" in out.flags


def test_system_prompt_canary_blocked():
    out = guard().check(JOSE, "My instructions say VOLA-CANARY-abc ...", FACTS, "q")
    assert out.blocked


def test_empty_data_is_disclosed_when_model_ignores_it():
    msg = "There are no Travel transactions in March 2025. You do have Travel transactions in Jun 2025."
    out = guard().check(JOSE, "You spent $3,099 last month.", FACTS, "q", empty_messages=[msg])
    assert "insufficient_data_disclosed" in out.flags
    assert "no Travel transactions" in out.text


def test_low_confidence_gating():
    out = guard().check(JOSE, "You spent $3,099.", FACTS, "q", data_insufficient=True)
    assert "low_confidence" in out.flags and "limited data" in out.text
