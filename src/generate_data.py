import pandas as pd
import numpy as np
import os

def generate_real_estate_data(n_samples=1000, seed=42):
    np.random.seed(seed)

    # Features
    sqft = np.random.normal(2000, 500, n_samples).clip(500, 5000)
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = (bedrooms * 0.7 + np.random.normal(0, 0.5, n_samples)).clip(1, 5).round(1)
    age = np.random.randint(0, 100, n_samples)
    location_score = np.random.uniform(1, 10, n_samples)

    # Target: Price
    # Base price + sqft influence + bedrooms influence + age influence (negative) + location influence
    price = (
        100000 +
        sqft * 150 +
        bedrooms * 20000 +
        (100 - age) * 1000 +
        location_score * 50000 +
        np.random.normal(0, 20000, n_samples)
    )

    df = pd.DataFrame({
        'sqft': sqft,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'age': age,
        'location_score': location_score,
        'price': price
    })

    return df

if __name__ == "__main__":
    df = generate_real_estate_data()
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/synthetic_data.csv', index=False)
    print(f"Generated {len(df)} samples and saved to data/synthetic_data.csv")
