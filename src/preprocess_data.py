from json import encoder

from load_data import load_data, check_df_info, load_all_data, file_path_names
from sklearn.preprocessing import StandardScaler, OneHotEncoder 
import pandas as pd

categorical_columns = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
numerical_columns = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

def handle_missing_values(df_train, df_test):
    if not isinstance(df_train, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if not isinstance(df_test, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
        
    df_train = df_train.copy()  # Create a copy of the DataFrame to avoid modifying the original
    df_test = df_test.copy()
    print("Handling missing values...")
    numerical_columns = df_train.select_dtypes(include='number').columns
    categorical_columns = df_train.select_dtypes(include='object').columns

    for num in numerical_columns:
        median_value = df_train[num].median()
        df_train[num] = df_train[num].fillna(median_value)
        df_test[num] = df_test[num].fillna(median_value)
        print(f"Filled missing values in '{num}' with median: {median_value}")
    
    for cat in categorical_columns:
        mode_value = df_train[cat].mode()[0]
        df_train[cat] = df_train[cat].fillna(mode_value)
        df_test[cat] = df_test[cat].fillna(mode_value)
        print(f"Filled missing values in '{cat}' with mode: {mode_value}")
    
    return df_train, df_test

def encode_categorical_values(x_train, x_test):
    if not isinstance(x_train, pd.DataFrame):
        raise TypeError("x_train must be a pandas DataFrame.")
    if not isinstance(x_test, pd.DataFrame):
        raise TypeError("x_test must be a pandas DataFrame.")
    x_train = x_train.copy()
    x_test = x_test.copy()
    categorical_columns = x_train.select_dtypes(include='object').columns
    encoder = OneHotEncoder(sparse_output = False, handle_unknown = 'ignore')
    x_train_encoded = encoder.fit_transform(x_train[categorical_columns])
    x_test_encoded = encoder.transform(x_test[categorical_columns])

    # convert the encoded arrays back to dataframes
    x_train_encoded_df = pd.DataFrame(x_train_encoded, columns=encoder.get_feature_names_out(categorical_columns))
    x_test_encoded_df = pd.DataFrame(x_test_encoded, columns=encoder.get_feature_names_out(categorical_columns))

    return x_train_encoded_df, x_test_encoded_df

def scale_features(x_train, x_test, numerical_columns):
    x_train = x_train.copy()
    x_test = x_test.copy()
    
    scaler = StandardScaler()   
    # fit on the training data and transform both training and test data
    x_train = scaler.fit_transform(x_train[numerical_columns])
    x_test = scaler.transform(x_test[numerical_columns])

    # convert the scaled arrays back to dataframes
    x_train = pd.DataFrame(x_train, columns=numerical_columns)
    x_test = pd.DataFrame(x_test, columns=numerical_columns)

    return x_train, x_test


if __name__ == "__main__":
    combined_df = load_all_data(file_path_names)
    print("\nCombined DataFrame Info Before Handling Missing Values:")
    check_df_info(combined_df)
    
    combined_missing_handled_df = handle_missing_values(combined_df)
    
    print("\nCombined DataFrame Info After Handling Missing Values:")
    check_df_info(combined_missing_handled_df)


