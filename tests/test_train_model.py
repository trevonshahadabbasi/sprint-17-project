import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import pytest
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np
from train import train_model
from sklearn.metrics import accuracy_score



@pytest.fixture
def trained_model():
    fake_sample_x = pd.DataFrame({
        'sex' : [0.33, 2.27, -1, 0, .25, 2.21],
        'cp' : [2.17, -1.3, 2.45, 1, 2, -0.03],
        'fbs' : [-1.3, -1.5, -1.4, 2.1, 1.17, 2.1],
        'restecg' : [1, 2, -1, -2, 0, 0],
        'exang' : [1.5, 2.2, -1.4, 0.33, -0.33, 2.4],
        'slope' : [0.33, 2.27, -1, 0, .25, 2.21],
        'thal' : [0.33, 2.27, -1, 0, .25, 2.21],
        'age' : [2.17, -1.3, 2.45, 1, 2, -0.03],
        'trestbps' : [-1.3, -1.5, -1.4, 2.1, 1.17, 2.1],
        'chol' : [1, 2, -1, -2, 0, 0],
        'thalach' : [1.6, 2.3, -1.7, -0.7, 2.2, -2.2],
        'oldpeak' : [2.17, -1.3, 2.45, 1, 2, -0.03],
        'ca' : [0.33, 2.27, -1, 0, .25, 2.21]
    })
    fake_sample_y = pd.Series([4,1,2,1,0,3])

    params = {
        'max_iter' : 1000,
        'C' : 0.5,
        'solver' : 'lbfgs'
    }

    model = train_model(params, fake_sample_x, fake_sample_y)

    return model, fake_sample_x, fake_sample_y

def test_predictions_have_correct_type_and_shape(trained_model):
    model, fake_sample_x, fake_sample_y = trained_model
    predictions = model.predict(fake_sample_x)
    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == (6,)

def test_model_meets_minimum_performance_threshold(trained_model):
    model, fake_sample_x, fake_sample_y = trained_model
    predictions = model.predict(fake_sample_x)
    accuracy = accuracy_score(fake_sample_y, predictions)
    assert accuracy >= 0.33

