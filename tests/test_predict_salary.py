import pytest

from esp_core import BASE_SALARY, EDUCATION_LEVELS, JOB_TITLES, MULTIPLIER, predict_salary


def test_zero_experience_returns_base_salary():
    for title in JOB_TITLES:
        assert predict_salary(title, "Bachelors", 0) == BASE_SALARY[title]


@pytest.mark.parametrize("education", EDUCATION_LEVELS)
def test_multiplier_per_education_level(education):
    assert predict_salary("HR Manager", education, 10) == 50000 + 10 * MULTIPLIER[education]


def test_forty_years_software_engineer():
    assert predict_salary("Software Engineer", "Bachelors", 40) == 180000


def test_matches_original_inline_formula():
    base_salary = {
        'Software Engineer': 60000,
        'Data Scientist': 70000,
        'HR Manager': 50000,
        'Sales Associate': 45000,
    }
    multiplier = {'Bachelors': 3000, 'Masters': 4000, 'PhD': 5000}
    for title in JOB_TITLES:
        for education in EDUCATION_LEVELS:
            for experience in (0, 1, 5, 20, 40):
                assert predict_salary(title, education, experience) == (
                    base_salary[title] + (experience * multiplier[education])
                )


def test_unknown_job_title_raises_key_error():
    with pytest.raises(KeyError):
        predict_salary("Astronaut", "PhD", 3)


def test_unknown_education_raises_key_error():
    with pytest.raises(KeyError):
        predict_salary("Data Scientist", "Diploma", 3)
