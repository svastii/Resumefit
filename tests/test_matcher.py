import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcher import find_skills, flatten, match  # noqa: E402

RESUME = (ROOT / "sample_data" / "resume_sample.txt").read_text()
BDA = (ROOT / "sample_data" / "jd_business_development.txt").read_text()
DA = (ROOT / "sample_data" / "jd_data_analyst.txt").read_text()


def test_alias_detection():
    found = flatten(find_skills("Built ML models with sklearn and handled CRM in HubSpot"))
    assert {"Machine Learning", "scikit-learn", "CRM"} <= set(found)


def test_no_false_partial_words():
    # "java" must not match inside "javascript"; "word" must not match "words"
    found = flatten(find_skills("I write JavaScript and many words"))
    assert "Java" not in found and "MS Office" not in found


def test_score_range_and_order():
    bda, da = match(RESUME, BDA), match(RESUME, DA)
    assert 0 <= bda.score <= 100 and 0 <= da.score <= 100
    # the sample resume is more technical, so it should fit the analyst job better
    assert da.score > bda.score


def test_perfect_self_match_is_high():
    assert match(BDA, BDA).skill_coverage == 1.0


def test_summary_mentions_role():
    assert "Business Development Associate" in match(RESUME, BDA).summary
