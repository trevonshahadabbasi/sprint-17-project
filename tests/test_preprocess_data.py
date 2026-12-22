import pandas as pd
from preprocess_data import handle_missing_values, encode_categorical_values
import pytest

def test_handle_missing_values():
    data = {
        'age': [10, 20, None, 40, 50],
        'color': ['red', None, 'blue', 'green', 'green'],
    }
    df_train = pd.DataFrame(data)
    data2 = {
        'age': [5, 10, None, 15, 20],
        'color': ['blue', None, 'blue', 'green', 'red']
    }
    df_test = pd.DataFrame(data2)

    x_train_processed, x_test_processed = handle_missing_values(df_train, df_test)
    assert x_train_processed['age'].isnull().sum() == 0, "Missing values in 'age' column were not handled correctly."
    assert x_train_processed['color'].isnull().sum() == 0, "Missing values in 'color' column were not handled correctly."
    assert x_train_processed['age'].iloc[2] == 30, "Median value for 'age' was not filled correctly."
    assert x_train_processed['color'].iloc[1] == 'green', "Mode value for 'color' was not filled correctly."

    assert x_test_processed['age'].isnull().sum() == 0
    assert x_test_processed['color'].isnull().sum() == 0
    assert x_test_processed['age'].iloc[2] == 30
    assert x_test_processed['color'].iloc[1] == 'green'

def test_encode_categorical_values():
    train_df = pd.DataFrame({
        'color': ['red', 'blue', 'green']})
    test_df = pd.DataFrame({
        'color': ['blue', 'green', 'red']})
    train_encoded_df, test_encoded_df = encode_categorical_values(train_df, test_df)

    assert 'color_red' in train_encoded_df.columns
    assert 'color_blue' in train_encoded_df.columns
    assert 'color_green' in train_encoded_df.columns
    assert train_encoded_df.shape[1] == 3, "Encoded training DataFrame should have 3 columns."

def test_handle_missing_values_does_not_modify_original_dataframe():
    data = {
         'age': [10, 20, None, 40, 50],
         'color': ['red', None, 'blue', 'green', 'green'],
     }
    df_train = pd.DataFrame(data)
    data2 = {
         'age': [5, 10, None, 15, 20],
         'color': ['blue', None, 'blue', 'green', 'red']
    }
    df_test = pd.DataFrame(data2)
    original_df_train_copy = df_train.copy()
    original_df_test_copy = df_test.copy()
    _ = handle_missing_values(df_train, df_test)
    pd.testing.assert_frame_equal(df_train, original_df_train_copy)
    pd.testing.assert_frame_equal(df_test, original_df_test_copy)


def test_encode_categorical_values_does_not_modify_original_dataframes():
    train_df = pd.DataFrame({
        'color': ['red', 'blue', 'green']})
    test_df = pd.DataFrame({
        'color': ['blue', 'green', 'red']})
    original_train_df_copy = train_df.copy()
    original_test_df_copy = test_df.copy()
    _ = encode_categorical_values(train_df, test_df)
    pd.testing.assert_frame_equal(train_df, original_train_df_copy)
    pd.testing.assert_frame_equal(test_df, original_test_df_copy)

def test_handle_missing_values_raises_typeerror_for_non_dataframe():
    with pytest.raises(TypeError):
        handle_missing_values("hello")

def test_encode_categorical_values_raises_typeerror_for_invalid_x_train():
    with pytest.raises(TypeError):
        encode_categorical_values("hello", pd.DataFrame({
        'color': ['red', 'blue', 'green']}))

def test_encode_categorical_values_raises_typeerror_for_invalid_x_test():
    with pytest.raises(TypeError):
        encode_categorical_values(pd.DataFrame({
        'color': ['red', 'blue', 'green']}), "world")

# could still add more for feature_scaling()

# testing that the processed dataframes have the expected columns

def test_processed_dataframe_has_expected_columns(processed_data):
    x_train_combined_df, x_test_combined_df, y_train, y_test = processed_data

    expected_columns = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 
                        'ca', 'sex_0.0', 'sex_1.0', 'cp_1.0', 'cp_2.0', 
                        'cp_3.0', 'cp_4.0', 'fbs_0.0', 'fbs_1.0', 'restecg_0.0', 
                        'restecg_1.0', 'restecg_2.0', 'exang_0.0', 'exang_1.0', 
                        'slope_0.0', 'slope_1.0', 'slope_2.0', 'slope_3.0', 
                        'thal_1.0', 'thal_2.0', 'thal_3.0', 'thal_5.0', 'thal_6.0', 'thal_7.0']
    # debugging
    print(type(y_train.unique()))
    assert list(x_train_combined_df.columns) == expected_columns
    assert list(x_test_combined_df.columns) == expected_columns

def test_target_variable_has_expected_classes(processed_data):
    x_train_combined_df, x_test_combined_df, y_train, y_test = processed_data
    expected_classes = [0,1,2,3,4]
    assert set(y_train.unique()).issubset(expected_classes)
    assert set(y_test.unique()).issubset(expected_classes)

def test_scaled_numeric_features_fall_within_sane_range(processed_data):
    x_train_combined_df, x_test_combined_df, y_train, y_test = processed_data
    assert x_train_combined_df['age'].min() > -3.5
    assert x_train_combined_df['age'].max() < 3
    assert x_train_combined_df['trestbps'].min() > -8
    assert x_train_combined_df['trestbps'].max() < 4
    assert x_train_combined_df['chol'].min() > -3
    assert x_train_combined_df['chol'].max() < 5
    assert x_train_combined_df['thalach'].min() > -3.5
    assert x_train_combined_df['thalach'].max() < 3
    assert x_train_combined_df['oldpeak'].min() > -4
    assert x_train_combined_df['oldpeak'].max() < 5.5
    assert x_train_combined_df['ca'].min() > - 0.5
    assert x_train_combined_df['ca'].max() < 6.5
    assert x_test_combined_df['age'].min() > -3.5
    assert x_test_combined_df['age'].max() < 3
    assert x_test_combined_df['trestbps'].min() > -8
    assert x_test_combined_df['trestbps'].max() < 4
    assert x_test_combined_df['chol'].min() > -3
    assert x_test_combined_df['chol'].max() < 5
    assert x_test_combined_df['thalach'].min() > -3.5
    assert x_test_combined_df['thalach'].max() < 3
    assert x_test_combined_df['oldpeak'].min() > -4
    assert x_test_combined_df['oldpeak'].max() < 5.5
    assert x_test_combined_df['ca'].min() > - 0.5
    assert x_test_combined_df['ca'].max() < 6.5