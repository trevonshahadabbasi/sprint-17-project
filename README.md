Short project description: The dataset used in this project is the Heart Disease Prediction from UCI Machine Learning Repository. It is a classification task with numeric and categorical features, missing values and a clear target variable. This project is a MLOps pipeline.

Setup Instructions:
    step 1: run 
    ```bash
    git clone https://github.com/trevonshahadabbasi/sprint-17-project.git
    ```
    step 2: run 
    ```bash 
    pip install -r "requirements.txt"
    ```
    step 3: run 
    ```bash 
    dvc pull
    ```

How to run training:
    step 1: run 
    ```bash 
    python src/train.py
    ```

How to run tests:
    step 1: run 
    ```bash 
    pytest tests/ -v
    ```

How to view experiment runs:
    step 1: run 
    ```bash 
    mlflow ui
    ```
    step 2: open the link it prints (usually http://127.0.0.1:5000) in your browser
    step 3: Look for comparing accuracy, parameters, or run history across experiments

How to run drift monitoring:
    step 1: run 
    ```bash 
    python src/monitor_drift.py
    ```
    step 2: output lands in reports/reference_vs_production.html