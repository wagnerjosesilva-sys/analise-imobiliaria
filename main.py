import os
from src.generate_data import generate_real_estate_data
from src.data_loader import preprocess_data, split_data
from src.analysis import get_summary_statistics, get_correlations
from src.visualization import plot_price_distribution, plot_correlation_heatmap, plot_sqft_vs_price
from src.models import train_model, evaluate_model

def main():
    # 1. Generate Data
    print("Generating synthetic data...")
    df = generate_real_estate_data(n_samples=1000)
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/synthetic_data.csv', index=False)

    # 2. Analyze Data
    print("Analyzing data...")
    stats = get_summary_statistics(df)
    print("\nSummary Statistics:")
    print(stats)

    corrs = get_correlations(df)
    print("\nCorrelation Matrix:")
    print(corrs)

    # 3. Visualize Data
    print("\nGenerating visualizations...")
    plot_price_distribution(df)
    plot_correlation_heatmap(df)
    plot_sqft_vs_price(df)
    print("Visualizations saved to data/ directory.")

    # 4. Model Training and Evaluation
    print("\nTraining model...")
    X, y = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    print("\nModel Evaluation Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

if __name__ == "__main__":
    main()
