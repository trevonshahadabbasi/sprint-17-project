import pandas as pd

column_names = ['age', 
                'sex', 
                'cp', 
                'trestbps', 
                'chol', 
                'fbs', 
                'restecg', 
                'thalach', 
                'exang', 
                'oldpeak', 
                'slope', 
                'ca', 
                'thal', 
                'target']

file_path_names = ["data/heart+disease/processed.cleveland.data", 
                       "data/heart+disease/processed.hungarian.data", 
                       "data/heart+disease/processed.switzerland.data", 
                       "data/heart+disease/processed.va.data"]

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path, names=column_names, header=None, na_values='?')
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df

def check_df_info(df):
    print("DataFrame Info:")
    print(df.info())
    print("\nDataFrame Description:")
    print(df.describe())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nDataFrame Shape:")
    print(df.shape)
    print('\nDataframe Columns:')
    print(df.columns)
    print('\nDataframe Head:')
    print(df.head())
    print('\nDataframe Tail:')
    print(df.tail())
    print('\nDataframe Sample:')
    print(df.sample(5)) 
    print('\nDataframe length:')
    print(len(df))
    return 0

def load_all_data(file_paths):
    dataframes = []
    for file_path in file_paths:
        df = load_data(file_path)
        dataframes.append(df)
    combined_df = pd.concat(dataframes, ignore_index=True)
    return combined_df

if __name__ == "__main__":    
    combined_df = load_all_data(file_path_names)
    print("\nCombined DataFrame Info:")
    check_df_info(combined_df)