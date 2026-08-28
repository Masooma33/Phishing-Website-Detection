import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

# Graph 1: Phishing vs Legitimate
plt.figure(figsize=(7, 5))

sns.countplot(x="label", data=data)

plt.title("Phishing vs Legitimate Websites")
plt.xlabel("Label (0 = Phishing, 1 = Legitimate)")
plt.ylabel("Number of Websites")

plt.show()


# Graph 2: URL Length
plt.figure(figsize=(8, 5))

sns.histplot(
    data=data,
    x="URLLength",
    hue="label",
    bins=50
)

plt.title("URL Length Distribution")
plt.xlabel("URL Length")
plt.ylabel("Number of Websites")

plt.show()