from sklearn.metrics import accuracy_score, recall_score, precision_score

def evaluate_model(model, x_test_combined_df, y_test):

    # predicting on the test set
    y_pred = model.predict(x_test_combined_df)

    # evaluating the model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    precision = precision_score(y_test, y_pred, average = 'weighted')
    print(f"Precision: {precision}")
    recall = recall_score(y_test, y_pred, average = 'weighted')
    print(f"Recall: {recall}")

    return accuracy, precision, recall