import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_price_distribution(df, output_dir='data'):
    """Plot distribution of property prices."""
    plt.figure(figsize=(10, 6))
    sns.histplot(df['price'], kde=True)
    plt.title('Distribution of Property Prices')
    plt.xlabel('Price')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(output_dir, 'price_distribution.png'))
    plt.close()

def plot_correlation_heatmap(df, output_dir='data'):
    """Plot correlation heatmap of features."""
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()

def plot_sqft_vs_price(df, output_dir='data'):
    """Plot square footage vs price."""
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='sqft', y='price', data=df)
    plt.title('Square Footage vs Price')
    plt.xlabel('Square Footage')
    plt.ylabel('Price')
    plt.savefig(os.path.join(output_dir, 'sqft_vs_price.png'))
    plt.close()
