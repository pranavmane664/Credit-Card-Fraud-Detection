
import sqlite3
import pandas as pd

def save_predictions(results):

    conn = sqlite3.connect("fraud_detection.db")

    results.to_sql(
        "transactions",
        conn,
        if_exists="append",
        index=False
    )

    conn.close()

    print("Predictions Saved to SQL Database!")

def get_predictions():

    conn = sqlite3.connect("fraud_detection.db")

    df = pd.read_sql(
        "SELECT * FROM transactions",
        conn
    )

    conn.close()

    return df
