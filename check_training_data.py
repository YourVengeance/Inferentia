# check_training_data.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle

# Load your Excel data
df = pd.read_excel('./data/measurements.xlsx')
measurement_names = ['Oblique body length (cm)', 'Withers height(cm)',
                    'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)']

# Check the actual data
print("📊 ACTUAL DATA STATISTICS:")
for name in measurement_names:
    print(f"{name}:")
    print(f"  Mean: {df[name].mean():.2f}")
    print(f"  Std: {df[name].std():.2f}")
    print(f"  Min: {df[name].min():.2f}")
    print(f"  Max: {df[name].max():.2f}")
    print()

# Refit scaler on actual data
measurements_data = df[measurement_names].values
scaler = StandardScaler()
scaler.fit(measurements_data)

print("🔧 CORRECT SCALER STATISTICS:")
print(f"Means: {scaler.mean_}")
print(f"Scales: {scaler.scale_}")

# Test normalization/denormalization
test_sample = df[measurement_names].iloc[0].values  # First row
print(f"\n🧪 NORMALIZATION TEST:")
print(f"Original: {test_sample}")
normalized = scaler.transform(test_sample.reshape(1, -1))[0]
print(f"Normalized: {normalized}")
denormalized = scaler.inverse_transform(normalized.reshape(1, -1))[0]
print(f"Denormalized: {denormalized}")
print(f"Match: {np.allclose(test_sample, denormalized)}")

# Save correct scaler
with open('measurement_scaler_fixed.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✅ Fixed scaler saved as measurement_scaler_fixed.pkl")
