import sys
import yaml
from preprocess_data import handle_missing_values, encode_categorical_values, scale_features
from load_data import load_all_data, file_path_names, check_df_info
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score
import mlflow
import mlflow.sklearn
from sklearn.preprocessing import StandardScaler


with open("configs/train_config.yaml", "r") as f:
    config = yaml.safe_load(f)

# test
print(config)

# loading the dataframes into one dataframe and checking info
df = load_all_data(file_path_names)
print("\nDataFrame Info Before Handling Missing Values:")
check_df_info(df)

# handling missing values and checking info
df = handle_missing_values(df)
print("\nDataFrame Info After Handling Missing Values:")
check_df_info(df)

# organizing dataframe into features and target
x = df.drop(columns=['target'])
y = df['target']

# splitting into training and test sets
x_train, x_test, y_train, y_test = train_test_split(x,
                                                    y,
                                                    test_size=config['data']['test_size'],
                                                    random_state=config['data']['random_state'])

# encoding categorical values
categorical_columns = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
numerical_columns = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

x_train_scaled_df, x_test_scaled_df = scale_features(x_train, x_test, numerical_columns)
x_train_encoded_df, x_test_encoded_df = encode_categorical_values(x_train, x_test)

# concatenate the encoded columns with the remaining features
x_train_combined_df = pd.concat([x_train_scaled_df, x_train_encoded_df], axis=1)
x_test_combined_df = pd.concat([x_test_scaled_df, x_test_encoded_df], axis=1)

params = config['model']['params']

# function definition
def train_model(params, x_train_combined_df, y_train):
    model = LogisticRegression(**params)
    model.fit(x_train_combined_df, y_train)
    return model

# training the model
model = train_model(params, x_train_combined_df, y_train)

# predicting on the test set
y_pred = model.predict(x_test_combined_df)

# evaluating the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")
precision = precision_score(y_test, y_pred, average = 'weighted')
print(f"Precision: {precision}")
recall = recall_score(y_test, y_pred, average = 'weighted')
print(f"Recall: {recall}")

with open("data/heart+disease.dvc", "r") as f:
    dvc_config = yaml.safe_load(f)
    md5_hash = dvc_config['outs'][0]['md5']

# logging the config's data information also
data = config['data']

mlflow.set_experiment("heart_disease_prediction")

with mlflow.start_run():
    mlflow.log_params(params)
    mlflow.log_params(data)
    mlflow.log_param("data_version", md5_hash)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.sklearn.log_model(model, "model")

print("Test set class distribution:")
print(y.value_counts())

MIN_ACCURACY = 0.50

if accuracy < MIN_ACCURACY:
    print(f'Model accuracy {accuracy} is below threshold {MIN_ACCURACY}')
    sys.exit(1)
else:
    print(f'Model accuracy {accuracy} meets threshold {MIN_ACCURACY}')