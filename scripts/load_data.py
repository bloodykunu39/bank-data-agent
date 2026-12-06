"""Download the Berka (PKDD'99) Czech bank dataset and build data/bank.duckdb.

Source: public CTU Relational Learning Repository, database `financial`
(https://relational.fel.cvut.cz/dataset/Financial).

Cleaning steps:
  * translate Czech code values to English (e.g. PRIJEM -> credit)
  * rename cryptic columns (district A2..A16, `date`, `order`, `trans`)
  * add derived columns: loan.is_default, client.birth_year
"""
from pathlib import Path

import duckdb
import pandas as pd
import pymysql
import pymysql.cursors

from build_agent_db import main as build_agent_db

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "bank.duckdb"

CTU = dict(host="relational.fel.cvut.cz", port=3306, user="guest",
           password="ctu-relational", database="financial")

FREQUENCY = {"POPLATEK MESICNE": "monthly", "POPLATEK TYDNE": "weekly",
             "POPLATEK PO OBRATU": "after_transaction"}
DIRECTION = {"PRIJEM": "credit", "VYDAJ": "debit", "VYBER": "debit"}
OPERATION = {"VYBER KARTOU": "card_withdrawal", "VKLAD": "cash_deposit",
             "PREVOD Z UCTU": "collection_from_other_bank", "VYBER": "cash_withdrawal",
             "PREVOD NA UCET": "remittance_to_other_bank"}
PURPOSE = {"POJISTNE": "insurance_payment", "SLUZBY": "statement_fee",
           "UROK": "interest_credited", "SANKC. UROK": "penalty_interest",
           "SIPO": "household_payment", "DUCHOD": "pension", "UVER": "loan_payment",
           "LEASING": "leasing"}
LOAN_STATUS = {"A": "finished_ok", "B": "finished_default",
               "C": "running_ok", "D": "running_in_debt"}


def fetch(table: str) -> pd.DataFrame:
    conn = pymysql.connect(**CTU, cursorclass=pymysql.cursors.SSCursor, connect_timeout=30)
    with conn.cursor() as cur:
        cur.execute(f"SELECT * FROM `{table}`")
        cols = [d[0] for d in cur.description]
        rows = []
        while chunk := cur.fetchmany(100_000):
            rows.extend(chunk)
    conn.close()
    print(f"  fetched {table}: {len(rows):,} rows")
    return pd.DataFrame(rows, columns=cols)


def map_codes(s: pd.Series, mapping: dict) -> pd.Series:
    s = s.astype("string").str.strip().replace("", pd.NA)
    unknown = set(s.dropna().unique()) - set(mapping)
    assert not unknown, f"unmapped codes: {unknown}"
    return s.map(mapping, na_action="ignore")


def main() -> None:
    print("Downloading from CTU relational repository ...")
    account = fetch("account").rename(columns={"frequency": "statement_frequency", "date": "opened_date"})
    account["statement_frequency"] = map_codes(account["statement_frequency"], FREQUENCY)

    card = fetch("card").rename(columns={"type": "card_type", "issued": "issued_date"})

    client = fetch("client")
    client["birth_year"] = pd.to_datetime(client["birth_date"]).dt.year

    disposition = fetch("disp").rename(columns={"type": "disp_type"})
    disposition["disp_type"] = disposition["disp_type"].str.lower().replace({"disponent": "user"})

    district = fetch("district").rename(columns={
        "A2": "district_name", "A3": "region", "A4": "inhabitants", "A9": "n_cities",
        "A10": "urban_ratio", "A11": "avg_salary", "A12": "unemployment_1995",
        "A13": "unemployment_1996", "A14": "entrepreneurs_per_1000",
        "A15": "crimes_1995", "A16": "crimes_1996"}).drop(columns=["A5", "A6", "A7", "A8"])

    loan = fetch("loan").rename(columns={"date": "loan_date", "duration": "duration_months",
                                         "payments": "monthly_payment"})
    loan["is_default"] = loan["status"].isin(["B", "D"])
    loan["status"] = loan["status"].map(LOAN_STATUS)

    order = fetch("order").rename(columns={"bank_to": "recipient_bank",
                                           "account_to": "recipient_account", "k_symbol": "purpose"})
    order["purpose"] = map_codes(order["purpose"], PURPOSE)

    trans = fetch("trans").rename(columns={"date": "trans_date", "type": "direction",
                                           "k_symbol": "purpose", "bank": "counterparty_bank",
                                           "account": "counterparty_account"})
    trans["direction"] = map_codes(trans["direction"], DIRECTION)
    trans["operation"] = map_codes(trans["operation"], OPERATION)
    trans["purpose"] = map_codes(trans["purpose"], PURPOSE)

    DB_PATH.parent.mkdir(exist_ok=True)
    DB_PATH.unlink(missing_ok=True)
    con = duckdb.connect(str(DB_PATH))
    tables = {"account": account, "card": card, "client": client, "disposition": disposition,
              "district": district, "loan": loan, "payment_order": order, "transactions": trans}
    for name, df in tables.items():
        con.register("df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
        con.unregister("df")
    # pandas gives object dtype for MySQL DATE/DECIMAL; cast to proper types
    con.execute("""
        ALTER TABLE account ALTER opened_date TYPE DATE;
        ALTER TABLE card ALTER issued_date TYPE DATE;
        ALTER TABLE client ALTER birth_date TYPE DATE;
        ALTER TABLE loan ALTER loan_date TYPE DATE;
        ALTER TABLE loan ALTER monthly_payment TYPE DOUBLE;
        ALTER TABLE payment_order ALTER amount TYPE DOUBLE;
        ALTER TABLE transactions ALTER trans_date TYPE DATE;
        ALTER TABLE district ALTER urban_ratio TYPE DOUBLE;
        ALTER TABLE district ALTER unemployment_1995 TYPE DOUBLE;
        ALTER TABLE district ALTER unemployment_1996 TYPE DOUBLE;
    """)
    for name in tables:
        n = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        print(f"  {name:14s} {n:>9,} rows")
    con.close()
    print(f"Wrote {DB_PATH}")
    build_agent_db()  # the agent's copy, without restricted personal-data columns


if __name__ == "__main__":
    main()
