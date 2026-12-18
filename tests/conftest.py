import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

COLUMNS = ["Age", "Gender", "Education Level", "Job Title", "Years of Experience", "Salary"]

# 10 rows: 1 duplicate of row 0, 1 missing Gender, 1 missing Job Title.
RAW_ROWS = [
    (32, "Male", "Bachelor's", "Software Engineer", 5, 85000),
    (28, "Female", "Master's", "Data Scientist", 3, 90000),
    (45, "Male", "PhD", "HR Manager", 20, 150000),
    (23, "Female", "Bachelor's", "Sales Associate", 1, 48000),
    (38, "Male", "Master's", "Data Scientist", 12, 135000),
    (32, "Male", "Bachelor's", "Software Engineer", 5, 85000),
    (29, None, "Master's", "Data Scientist", 4, 95000),
    (41, "Female", "PhD", "HR Manager", 18, 148000),
    (26, "Male", "Bachelor's", "Software Engineer", 2, 70000),
    (35, "Female", "Master's", None, 10, 120000),
]

# 10 rows, no missing values, no duplicates.
CLEAN_ROWS = [
    (25, "Male", "Bachelor's", "Software Engineer", 2, 65000),
    (30, "Female", "Master's", "Data Scientist", 6, 105000),
    (45, "Male", "PhD", "HR Manager", 20, 160000),
    (23, "Female", "Bachelor's", "Sales Associate", 1, 47000),
    (38, "Male", "Master's", "Data Scientist", 12, 130000),
    (27, "Female", "PhD", "Software Engineer", 4, 92000),
    (52, "Male", "Bachelor's", "HR Manager", 25, 145000),
    (33, "Female", "Master's", "Sales Associate", 9, 88000),
    (29, "Male", "PhD", "Data Scientist", 5, 118000),
    (41, "Female", "Bachelor's", "Software Engineer", 15, 125000),
]


@pytest.fixture
def raw_df():
    return pd.DataFrame(RAW_ROWS, columns=COLUMNS)


@pytest.fixture
def clean_df():
    return pd.DataFrame(CLEAN_ROWS, columns=COLUMNS)
