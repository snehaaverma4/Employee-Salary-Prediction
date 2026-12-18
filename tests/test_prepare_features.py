import numpy as np
import pandas as pd
import pytest

from esp_core import prepare_features, split_data


def test_drops_job_title(clean_df):
    X, _ = prepare_features(clean_df)
    assert "Job Title" not in X.columns


def test_drops_salary_from_features(clean_df):
    X, _ = prepare_features(clean_df)
    assert "Salary" not in X.columns


def test_target_is_salary_column(clean_df):
    _, y = prepare_features(clean_df)
    pd.testing.assert_series_equal(y, clean_df["Salary"])


def test_adds_log_salary(clean_df):
    X, _ = prepare_features(clean_df)
    np.testing.assert_allclose(X["Log_Salary"], np.log1p(clean_df["Salary"]))


def test_log_salary_stays_a_feature(clean_df):
    # Cell 26 runs before cell 32, so Log_Salary ends up in X.
    X, _ = prepare_features(clean_df)
    assert "Log_Salary" in X.columns


def test_keeps_every_row(clean_df):
    X, y = prepare_features(clean_df)
    assert len(X) == len(y) == len(clean_df)


def test_features_and_target_share_index(clean_df):
    X, y = prepare_features(clean_df)
    assert X.index.equals(y.index)


def test_gender_uses_drop_first(clean_df):
    X, _ = prepare_features(clean_df)
    assert "Gender_Male" in X.columns
    assert "Gender_Female" not in X.columns


def test_education_uses_drop_first(clean_df):
    X, _ = prepare_features(clean_df)
    assert "Education Level_Master's" in X.columns
    assert "Education Level_PhD" in X.columns
    assert "Education Level_Bachelor's" not in X.columns


def test_dummies_are_binary_indicators(clean_df):
    X, _ = prepare_features(clean_df)
    dummies = [c for c in X.columns if c.startswith(("Gender_", "Education Level_"))]
    assert set(np.unique(X[dummies].astype(int).to_numpy())) <= {0, 1}


def test_does_not_mutate_input(clean_df):
    before = clean_df.copy()
    prepare_features(clean_df)
    pd.testing.assert_frame_equal(clean_df, before)


def test_unseen_category_gets_its_own_column(clean_df):
    df = clean_df.copy()
    df.loc[df.index[0], "Education Level"] = "Diploma"
    X, _ = prepare_features(df)
    assert "Education Level_Diploma" in X.columns


def test_split_uses_twenty_percent_holdout(clean_df):
    X, y = prepare_features(clean_df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert (len(X_train), len(X_test)) == (8, 2)


def test_split_is_deterministic(clean_df):
    X, y = prepare_features(clean_df)
    first = split_data(X, y)
    second = split_data(X, y)
    for left, right in zip(first, second):
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right)
        else:
            pd.testing.assert_series_equal(left, right)


def test_split_keeps_rows_aligned(clean_df):
    X, y = prepare_features(clean_df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)


def test_split_has_no_overlap(clean_df):
    X, y = prepare_features(clean_df)
    X_train, X_test, _, _ = split_data(X, y)
    assert set(X_train.index).isdisjoint(set(X_test.index))
