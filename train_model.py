import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

print("Loading dataset...")

data = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

print("Dataset loaded successfully!")

# Remove unnecessary column
if "FILENAME" in data.columns:
    data = data.drop("FILENAME", axis=1)

# Separate features and target
X = data.drop("label", axis=1)
y = data["label"]

# Use numerical features
X = X.select_dtypes(include=["int64", "float64"])

# Handle missing values
X = X.fillna(0)

print("Number of features:", X.shape[1])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train
print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(f"{accuracy * 100:.2f}%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "phishing_model.pkl")

print("\nModel saved as phishing_model.pkl")