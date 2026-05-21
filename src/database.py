import sqlite3
import pandas as pd
import os

def setup_database(csv_path, db_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    df.columns = [c.replace('.', '_').lower() for c in df.columns]

    with sqlite3.connect(db_path) as conn:
        df.to_sql('raw_customers', conn, if_exists='replace', index=False)

    print(f"Successfully migrated {len(df)} rows to SQLite table 'raw_customers'.")

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    CSV_FILE = os.path.join(BASE_DIR, 'data', 'credit_card_data.csv')
    DB_FILE = os.path.join(BASE_DIR, 'data', 'lender.db')

    setup_database(CSV_FILE, DB_FILE)