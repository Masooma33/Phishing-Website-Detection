import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Load dataset
data = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

# Remove unnecessary column
if "FILENAME" in data.columns:
    data = data.drop("FILENAME", axis=1)

# Features and target
X = data.drop("label", axis=1)
y = data["label"]

# Numerical features only
X = X.select_dtypes(include=["int64", "float64"])
X = X.fillna(0)

# Same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load("phishing_model.pkl")

# Predictions
y_pred = model.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

# Plot
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.show()