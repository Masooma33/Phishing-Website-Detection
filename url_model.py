import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("Loading dataset...")

data = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

# Keep only URL and label
data = data[["URL", "label"]].dropna()

X = data["URL"].astype(str)
y = data["label"]

print("Dataset loaded!")
print("Total URLs:", len(X))

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Convert URLs into numerical features
vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    max_features=50000
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("URL features created!")

# Create model
model = LogisticRegression(
    max_iter=1000
)

print("Training URL model...")

model.fit(X_train_vectorized, y_train)

print("Training completed!")

# Test model
y_pred = model.predict(X_test_vectorized)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", f"{accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model and vectorizer
joblib.dump(model, "url_model.pkl")
joblib.dump(vectorizer, "url_vectorizer.pkl")

print("\nURL model saved successfully!")