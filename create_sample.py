
import pandas as pd

df = pd.read_csv("data/creditcard.csv")

# Select 10 Genuine Transactions
genuine = df[df["Class"] == 0].sample(
    n=10,
    random_state=42
)

# Select 10 Fraud Transactions
fraud = df[df["Class"] == 1].sample(
    n=10,
    random_state=42
)

# Combine Transactions
sample = pd.concat([genuine, fraud])

# Remove actual target column
sample = sample.drop(columns=["Class"])

# Save Test CSV
sample.to_csv(
    "outputs/sample_transactions.csv",
    index=False
)

print("Balanced Test Dataset Created!")
print("Total Transactions:", len(sample))
print("Genuine Transactions:", len(genuine))
print("Fraud Transactions:", len(fraud))
