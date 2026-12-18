import pandas as pd
import pytest

from esp_core import clean_data


def test_drops_rows_with_missing_values(raw_df):
    assert not clean_data(raw_df).isnull().any().any()


def test_removes_duplicate_rows(raw_df):
    assert not clean_data(raw_df).duplicated().any()


def test_row_count_on_fixture(raw_df):
    # 10 rows - 2 with NaN - 1 duplicate
    assert len(clean_data(raw_df)) == 7


def test_keeps_original_index(raw_df):
    assert list(clean_data(raw_df).index) == [0, 1, 2, 3, 4, 7, 8]


def test_does_not_mutate_input(raw_df):
    before = raw_df.copy()
    clean_data(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_returns_new_frame(raw_df):
    assert clean_data(raw_df) is not raw_df


def test_preserves_column_order(raw_df):
    assert list(clean_data(raw_df).columns) == list(raw_df.columns)


def test_zero_is_not_missing(clean_df):
    df = clean_df.copy()
    df.loc[df.index[0], "Years of Experience"] = 0
    assert len(clean_data(df)) == len(clean_df)


def test_frame_with_only_missing_values_becomes_empty():
    df = pd.DataFrame({"Age": [None, None], "Salary": [None, None]})
    assert len(clean_data(df)) == 0


def test_empty_frame_stays_empty(clean_df):
    assert len(clean_data(clean_df.iloc[0:0])) == 0
