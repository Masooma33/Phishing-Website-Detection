import pandas as pd

data = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

phishing = data[data["label"] == 0]

print("Here is a phishing URL from the dataset:")
print(phishing["URL"].iloc[0])