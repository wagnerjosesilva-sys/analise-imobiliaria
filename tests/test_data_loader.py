import pandas as pd
import pytest
from src.data_loader import preprocess_data, split_data

def test_preprocess_data():
    df = pd.DataFrame({
        'sqft': [1000, 2000],
        'price': [100000, 200000]
    })
    X, y = preprocess_data(df)
    assert 'price' not in X.columns
    assert 'sqft' in X.columns
    assert len(y) == 2

def test_split_data():
    X = pd.DataFrame({'a': range(10)})
    y = pd.Series(range(10))
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    assert len(X_train) == 8
    assert len(X_test) == 2
