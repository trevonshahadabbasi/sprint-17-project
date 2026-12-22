import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from load_data import file_path_names, load_all_data
import pandas as pd
from preprocess_data import handle_missing_values, scale_features, encode_categorical_values
import pytest
import yaml
from sklearn.model_selection import train_test_split

@pytest.fixture
def processed_data():

    with open("configs/train_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    df = load_all_data(file_path_names)

   
    # organizing dataframe into features and target
    x = df.drop(columns=['target'])
    y = df['target']

    # splitting into training and test sets
    x_train, x_test, y_train, y_test = train_test_split(x,
                                                    y,
                                                    test_size=config['data']['test_size'],
                                                    random_state=config['data']['random_state'])

    # handling missing values and checking info
    x_train, x_test = handle_missing_values(x_train, x_test)

    # encoding categorical values
    numerical_columns = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

    x_train_scaled_df, x_test_scaled_df = scale_features(x_train, x_test, numerical_columns)
    
    x_train_encoded_df, x_test_encoded_df = encode_categorical_values(x_train, x_test)

    # concatenate the encoded columns with the remaining features
    x_train_combined_df = pd.concat([x_train_scaled_df, x_train_encoded_df], axis=1)
    x_test_combined_df = pd.concat([x_test_scaled_df, x_test_encoded_df], axis=1)

    return x_train_combined_df, x_test_combined_df, y_train, y_test

