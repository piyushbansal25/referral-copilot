from referral_copilot.jd import parse_jd
from referral_copilot.skills import extract_skills, seniority_from_title


def test_aliases():
    assert {"kubernetes", "postgresql", "react"} <= set(extract_skills("K8s, Postgres and ReactJS"))


def test_word_boundaries():
    assert extract_skills("Java developer") == ["java"]
    assert "java" not in extract_skills("JavaScript")
    assert extract_skills("MySQL") == ["mysql"]
    assert extract_skills("storage and drag") == []


def test_seniority():
    assert seniority_from_title("Senior Data Engineer") == 3
    assert seniority_from_title("Junior Developer") == 1
    assert seniority_from_title("Lead Data Engineer") == 4
    assert seniority_from_title("Data Engineer") == 2
    assert seniority_from_title("HR Manager") is None


def test_required_vs_preferred_and_location():
    job = parse_jd("Data Engineer\nLocation: Pune, India\n\nRequirements:\n- Python\n- SQL\n\nNice to have:\n- Kafka\n")
    assert job.required == ["python", "sql"]
    assert job.preferred == ["kafka"]
    assert job.location == "pune"


def test_years_drive_seniority_when_title_is_plain():
    assert parse_jd("Engineer\n6+ years of Python").seniority == 3
