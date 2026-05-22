import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(filepath):
    """Load data from a CSV file."""
    return pd.read_csv(filepath)

def preprocess_data(df):
    """Simple preprocessing: separate features and target."""
    X = df.drop('price', axis=1)
    y = df['price']
    return X, y

def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
