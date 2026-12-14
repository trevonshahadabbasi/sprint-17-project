import mlflow

runs = mlflow.search_runs(experiment_names = ['heart_disease_prediction'])
best_run = runs.sort_values("metrics.accuracy", ascending=False).iloc[0]
print(best_run)