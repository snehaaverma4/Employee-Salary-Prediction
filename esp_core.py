# -*- coding: utf-8 -*-
"""Core salary-prediction logic, lifted from the notebook and the app.

Sources (no behaviour invented here):

* ``clean_data``      -- cells 5 and 8 of ``EmployeeSalaryPrediction (1).ipynb``
* ``prepare_features``-- cells 22, 26 and 32 of the same notebook
* ``split_data``      -- cell 32
* ``predict_salary``  -- the inline formula in ``esp_app (1).py``

Nothing in this module touches Streamlit or the filesystem, so the logic can be
tested without launching the app.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_SALARY = {
    'Software Engineer': 60000,
    'Data Scientist': 70000,
    'HR Manager': 50000,
    'Sales Associate': 45000,
}

MULTIPLIER = {
    'Bachelors': 3000,
    'Masters': 4000,
    'PhD': 5000,
}

JOB_TITLES = ('Software Engineer', 'Data Scientist', 'HR Manager', 'Sales Associate')
EDUCATION_LEVELS = ('Bachelors', 'Masters', 'PhD')


def clean_data(df):
    """Drop rows with missing values, then duplicate rows (notebook cells 5 + 8).

    The original index is kept, matching the notebook's in-place ``dropna`` /
    ``drop_duplicates``.
    """
    return df.dropna().drop_duplicates()


def prepare_features(df):
    """Build the feature matrix and target from a raw salary frame.

    Reproduces notebook cells 22 (drop ``Job Title``), 26 (``Log_Salary``) and
    32 (drop ``Salary``, one-hot encode ``Gender`` / ``Education Level`` with
    ``drop_first``).

    Note: cell 26 adds ``Log_Salary`` *before* cell 32 builds ``X``, so
    ``Log_Salary`` is a feature in the notebook. That is target leakage the
    modelling work still has to fix; it is preserved here so the extracted
    functions behave exactly like the notebook.
    """
    df = df.drop("Job Title", axis=1).copy()
    df["Log_Salary"] = np.log1p(df["Salary"])

    y = df["Salary"]
    X = df.drop("Salary", axis=1)
    X = pd.get_dummies(X, columns=['Gender', 'Education Level'], drop_first=True)
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """Deterministic train/test split (notebook cell 32)."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def predict_salary(job_title, education, experience):
    """Salary estimate used by the app: base pay plus a per-year multiplier."""
    return BASE_SALARY[job_title] + experience * MULTIPLIER[education]
