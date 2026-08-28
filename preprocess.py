import pandas as pd

# Load dataset
data = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

print("Original dataset shape:", data.shape)

# Remove unnecessary column
if "FILENAME" in data.columns:
    data = data.drop("FILENAME", axis=1)

# Separate features and target
X = data.drop("label", axis=1)
y = data["label"]

# Keep only numerical features
X = X.select_dtypes(include=["int64", "float64"])

# Handle missing values
X = X.fillna(0)

print("Processed data shape:", X.shape)
print("Number of features:", X.shape[1])

print("\nTarget distribution:")
print(y.value_counts())

print("\nData preparation completed!")