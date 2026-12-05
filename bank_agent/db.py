"""Read-only access to the bank warehouse and the schema description given to the LLM."""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
FULL_DB_PATH = ROOT / "data" / "bank.duckdb"         # everything, built by scripts/load_data.py
AGENT_DB_PATH = ROOT / "data" / "bank_agent.duckdb"  # without RESTRICTED_COLUMNS: the only DB the agent sees
MAX_ROWS = 50  # rows returned to the model per query
QUERY_TIMEOUT_S = 10

# Columns holding personal / third-party identifiers. They are physically absent from the
# agent's database (scripts/build_agent_db.py), left out of the schema shown to the model,
# and the guardrail rejects any query that names them.
RESTRICTED_COLUMNS = {
    "client": {"birth_date"},
    "payment_order": {"recipient_account"},
    "transactions": {"counterparty_account"},
}

SCHEMA_DOC = """\
Czech retail bank, data from 1993-1998. Amounts are in CZK. DuckDB SQL dialect.

account(account_id PK, district_id FK->district, statement_frequency, opened_date DATE)
  statement_frequency: 'monthly' | 'weekly' | 'after_transaction'
client(client_id PK, gender, birth_year INT, district_id FK->district)
  gender: 'M' | 'F'. These are the only facts recorded about a client.
  district_id = the district where the client lives.
disposition(disp_id PK, client_id FK->client, account_id FK->account, disp_type)
  links clients to accounts. disp_type: 'owner' (exactly one per account) | 'user'
  'owner' means the client owns the bank account (it says nothing about property or homes).
card(card_id PK, disp_id FK->disposition, card_type, issued_date DATE)
  card_type: 'classic' | 'junior' | 'gold' (only these three)
district(district_id PK, district_name, region, inhabitants, n_cities, urban_ratio,
         avg_salary, unemployment_1995, unemployment_1996, entrepreneurs_per_1000,
         crimes_1995, crimes_1996)
  district-level statistics: avg_salary is the average salary in the district, not a client's salary
  region: 'Prague','central Bohemia','south Bohemia','west Bohemia','north Bohemia',
          'east Bohemia','south Moravia','north Moravia'
loan(loan_id PK, account_id FK->account (max one loan per account), loan_date DATE, amount,
     duration_months, monthly_payment, status, is_default BOOLEAN)
  status: 'finished_ok' | 'finished_default' | 'running_ok' | 'running_in_debt' (only these four)
  is_default = status IN ('finished_default','running_in_debt')
payment_order(order_id PK, account_id FK->account, recipient_bank, amount, purpose)
  standing orders. purpose: 'household_payment' | 'insurance_payment' | 'loan_payment' | 'leasing' | NULL
transactions(trans_id PK, account_id FK->account, trans_date DATE, direction, operation,
             amount, balance, purpose, counterparty_bank)  -- 1.06M rows
  direction: 'credit' | 'debit'
  operation: 'cash_deposit' | 'collection_from_other_bank' | 'cash_withdrawal' |
             'card_withdrawal' | 'remittance_to_other_bank' | NULL (interest credits)
  purpose: 'household_payment' | 'insurance_payment' | 'loan_payment' | 'pension' |
           'interest_credited' | 'penalty_interest' | 'statement_fee' | NULL
  balance = account balance after the transaction

Join paths:
  region / district of an account: account.district_id = district.district_id
  owner of an account: disposition (disp_type = 'owner') JOIN client ON client_id
  cards of an account: card.disp_id = disposition.disp_id, then disposition.account_id
  loan of an account: loan.account_id = account.account_id
"""


_db = None


def connect() -> duckdb.DuckDBPyConnection:
    """Cursor on the agent's read-only database (no restricted columns) with file/network
    access disabled and a memory cap. Opened once; settings are locked so SQL cannot undo them."""
    global _db
    if _db is None:
        if not AGENT_DB_PATH.exists():
            raise FileNotFoundError(f"{AGENT_DB_PATH} is missing: run python scripts/build_agent_db.py")
        _db = duckdb.connect(str(AGENT_DB_PATH), read_only=True)
        _db.execute("SET enable_external_access = false")
        _db.execute("SET memory_limit = '4GB'")
        _db.execute("SET lock_configuration = true")
    return _db.cursor()
