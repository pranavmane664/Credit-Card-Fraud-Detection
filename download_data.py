import pandas as pd
from sklearn.datasets import fetch_openml

print("Downloading Credit Card Dataset...")

data = fetch_openml(
    "creditcard",
    version=1,
    as_frame=True
)

df = data.frame

df["Class"] = df["Class"].astype(int)

df.to_csv("data/creditcard.csv", index=False)

print("Dataset Downloaded Successfully!")
print("Dataset Shape:", df.shape)
print(df.head())