import yaml
from preprocess_data import handle_missing_values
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



# instantiate the OneHotEncoder
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

# fit on the training data
encoder.fit(x_train[categorical_columns])

# transform both training and test data
x_train_encoded = encoder.transform(x_train[categorical_columns])
x_test_encoded = encoder.transform(x_test[categorical_columns])

# convert the encoded arrays back to dataframes
x_train_encoded_df = pd.DataFrame(x_train_encoded, columns=encoder.get_feature_names_out(categorical_columns))
x_test_encoded_df = pd.DataFrame(x_test_encoded, columns=encoder.get_feature_names_out(categorical_columns))

# drop the original categorical columns from the training and test sets
x_train = x_train.drop(columns=categorical_columns)
x_test = x_test.drop(columns=categorical_columns)

# reset the index of the training and test sets to avoid index misalignment
x_train_reset = x_train.reset_index(drop=True)
x_test_reset = x_test.reset_index(drop=True)

# instantiate the StandardScaler
scaler = StandardScaler()

# fit on the training data and transform both training and test data
x_train_reset = scaler.fit_transform(x_train_reset)
x_test_reset = scaler.transform(x_test_reset)         

x_train_reset = pd.DataFrame(x_train_reset, columns=numerical_columns)
x_test_reset = pd.DataFrame(x_test_reset, columns=numerical_columns)

# concatenate the encoded columns with the remaining features
x_train = pd.concat([x_train_reset, x_train_encoded_df], axis=1)
x_test = pd.concat([x_test_reset, x_test_encoded_df], axis=1)

# training the model
params = config['model']['params']
model = LogisticRegression(**params)
model.fit(x_train, y_train)

# predicting on the test set
y_pred = model.predict(x_test)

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