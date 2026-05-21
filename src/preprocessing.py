import sqlite3
import pandas as pd
import numpy as np
import os

def load_and_engineer_features(db_path):

    conn = sqlite3.connect(db_path)

    try:
        df = pd.read_sql_query("SELECT * FROM raw_customers", conn)
    except Exception as e:
        raise ValueError("Could not load raw_customers table") from e

    print("Engineering behavioral financial features...")

    payment_cols = ['pay_0','pay_2','pay_3','pay_4','pay_5','pay_6']

    df['utilization_ratio'] = df['bill_amt1'] / (df['limit_bal'].replace(0, 1))

    df['avg_payment_delay'] = df[payment_cols].mean(axis=1)

    df['payment_ratio'] = df['pay_amt1'] / (df['bill_amt2'] + 1)

    df['payment_volatility'] = df[payment_cols].std(axis=1)

    df['debt_pressure'] = (
        df['bill_amt1'] + df['bill_amt2'] + df['bill_amt3']
    ) / (df['limit_bal'] + 1)

    df['repayment_reliability'] = (
        df['pay_amt1'] + df['pay_amt2'] + df['pay_amt3']
    ) / (
        df['bill_amt1'] + df['bill_amt2'] + df['bill_amt3'] + 1
    )

    df['recent_stress_score'] = (
        df['pay_0'] * 0.5 +
        df['pay_2'] * 0.3 +
        df['pay_3'] * 0.2
    )

    df['high_utilization_flag'] = (df['utilization_ratio'] > 0.8).astype(int)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    conn.close()

    print(f"Final dataset shape: {df.shape}")

    return df