import pandas as pd

print("Loading dataset...")

data = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")
print("Dataset loaded successfully!")

print("Dataset shape:", data.shape)

print("\nColumn names:")
print(data.columns.tolist())

print("\nFirst 5 rows:")
print(data.head())

print("\nLabel distribution:")
print(data["label"].value_counts())