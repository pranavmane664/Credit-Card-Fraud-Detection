
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load Dataset
df = pd.read_csv("data/creditcard.csv")

print("CREDIT CARD FRAUD DATA ANALYSIS")
print("-" * 40)

# Dataset Information
print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum().sum())

# Fraud and Genuine Transactions
print("\nTransaction Counts:")
print(df["Class"].value_counts())

# Fraud Percentage
fraud_percentage = (df["Class"].sum() / len(df)) * 100
print("\nFraud Percentage:", fraud_percentage)

# Create Outputs Folder
os.makedirs("outputs", exist_ok=True)

# Transaction Distribution Chart
df["Class"].value_counts().plot(
    kind="bar",
    title="Genuine vs Fraud Transactions"
)

plt.xlabel("Transaction Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.tight_layout()

plt.savefig("outputs/transaction_distribution.png")
plt.close()

print("\nAnalysis Completed Successfully!")
print("Chart saved in outputs folder.")
