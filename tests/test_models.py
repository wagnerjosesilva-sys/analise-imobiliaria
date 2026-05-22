import pandas as pd
import numpy as np
from src.models import train_model, evaluate_model

def test_train_model():
    X_train = pd.DataFrame({'sqft': [1000, 2000, 3000]})
    y_train = pd.Series([100000, 200000, 300000])
    model = train_model(X_train, y_train)
    assert hasattr(model, 'predict')

def test_evaluate_model():
    X_train = pd.DataFrame({'sqft': [1000, 2000, 3000]})
    y_train = pd.Series([100000, 200000, 300000])
    model = train_model(X_train, y_train)

    X_test = pd.DataFrame({'sqft': [1500, 2500]})
    y_test = pd.Series([150000, 250000])

    metrics = evaluate_model(model, X_test, y_test)
    assert 'MAE' in metrics
    assert 'R2' in metrics
    assert metrics['R2'] > 0.9  # Should be perfect or near perfect for this linear data
