
import sqlite3
import pandas as pd

conn = sqlite3.connect("fraud_detection.db")

df = pd.read_sql(
    "SELECT * FROM transactions",
    conn
)

print("SQL DATABASE VERIFICATION")
print("-------------------------")

print("Total Saved Records:", len(df))

print("\nSaved Transactions:")
print(df.head(10))

conn.close()

print("\nDatabase Checked Successfully!")
