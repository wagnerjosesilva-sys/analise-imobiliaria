import pandas as pd

def get_summary_statistics(df):
    """Return summary statistics of the dataframe."""
    return df.describe()

def get_correlations(df):
    """Return correlation matrix of the dataframe."""
    return df.corr()
