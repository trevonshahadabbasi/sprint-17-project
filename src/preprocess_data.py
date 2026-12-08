from load_data import load_data, check_df_info, load_all_data, file_path_names

numerical_columns = ['trestbps', 'chol', 'thalach', 'oldpeak']
categorical_columns = ['fbs', 'exang', 'slope', 'ca', 'thal', 'restecg']

def handle_missing_values(df):
    print("Handling missing values...")
    for num in numerical_columns:
        median_value = df[num].median()
        df[num] = df[num].fillna(median_value)
        print(f"Filled missing values in '{num}' with median: {median_value}")
    for cat in categorical_columns:
        mode_value = df[cat].mode()[0]
        df[cat] = df[cat].fillna(mode_value)
        print(f"Filled missing values in '{cat}' with mode: {mode_value}")
    return df


if __name__ == "__main__":
    combined_df = load_all_data(file_path_names)
    print("\nCombined DataFrame Info Before Handling Missing Values:")
    check_df_info(combined_df)
    
    combined_missing_handled_df = handle_missing_values(combined_df)
    
    print("\nCombined DataFrame Info After Handling Missing Values:")
    check_df_info(combined_missing_handled_df)


