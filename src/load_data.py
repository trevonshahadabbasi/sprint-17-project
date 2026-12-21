import pandas as pd
import numpy as np
import yaml

# using config instead of hardcoding file paths
with open("configs/train_config.yaml", "r") as f:
    config = yaml.safe_load(f)


# new.data
with open(config['paths']['new_data']) as f:
    tokens = f.read().split()

chunk_size = 90
records = []

for i in range(0, len(tokens), chunk_size):
    record = tokens[i:i + chunk_size]
    records.append(record)

positions = [3,4,9,10,12,16,19,32,38,40,41,44,51,58]

parsed_records = []
for record in records:
    wanted = []
    for p in positions:
        temp = record[p-1]
        wanted.append(temp)
    parsed_records.append(wanted)

for i in range(len(parsed_records)):
    for j in range(len(parsed_records[i])):
        if parsed_records[i][j] == '-9':
            parsed_records[i][j] = np.nan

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

new_data_df = pd.DataFrame(parsed_records, columns=column_names)
new_data_df = new_data_df.apply(pd.to_numeric, errors='coerce')  # Convert all columns to numeric, coercing errors to NaN

file_path_names = config['paths']['processed_data']

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path, names=column_names, header=None, na_values='?')
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df

def check_df_info(df):
    print("DataFrame Info:")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nDataFrame Shape:")
    print(df.shape)
    print('\nDataframe Columns:')
    print(df.columns)
    print('\nDataframe Sample:')
    print(df.sample(5)) 
    return 0

def load_all_data(file_paths):
    dataframes = []
    for file_path in file_paths:
        df = load_data(file_path)
        dataframes.append(df)
    dataframes.append(new_data_df)  # Append the new data DataFrame
    combined_df = pd.concat(dataframes, ignore_index=True)

    # checking number of rows before duplication and after and dropping duplicates
    print(f"NUMBER OF ROWS BEFORE DROP_DUPLICATES(): {combined_df.shape[0]}")
    combined_df = combined_df.drop_duplicates()
    print(f"NUMBER OF ROWS AFTER DROP_DUPLICATES(): {combined_df.shape[0]}")

    # converting categorical column dtypes to str
    print("Converting categorical column's dtypes to str")
    categorical_columns = ['sex', 'cp', 'restecg', 'exang', 'slope', 'thal', 'fbs']
    combined_df[categorical_columns] = combined_df[categorical_columns].astype(str)
    
    return combined_df

if __name__ == "__main__":    
    combined_df = load_all_data(file_path_names)
    print("\nCombined DataFrame Info:")
    check_df_info(combined_df)
