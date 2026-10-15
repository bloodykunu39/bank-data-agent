"""Loan-default model (LightGBM) used by the agent's `predict_default` tool.

Features use only transactions dated strictly before the loan date (no look-ahead).
Every loan is scored out-of-fold, so the probability the agent reports for a loan
comes from a model that never saw that loan during training.
"""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .db import ROOT, connect

ARTIFACT = ROOT / "artifacts" / "default_model.joblib"
METRICS = ROOT / "artifacts" / "default_model_metrics.json"

FEATURE_SQL = """
WITH tx AS (
    SELECT l.loan_id,
           COUNT(*)                                             AS n_trans,
           AVG(t.balance)                                       AS avg_balance,
           MIN(t.balance)                                       AS min_balance,
           STDDEV(t.balance)                                    AS std_balance,
           arg_max(t.balance, t.trans_date)                     AS last_balance,
           GREATEST(date_diff('day', MIN(t.trans_date), l.loan_date) / 30.0, 1) AS months_history,
           SUM(t.amount) FILTER (WHERE t.direction = 'credit')  AS total_credit,
           SUM(t.amount) FILTER (WHERE t.direction = 'debit')   AS total_debit,
           COUNT(*) FILTER (WHERE t.balance < 0)                AS n_negative_balance,
           COUNT(*) FILTER (WHERE t.purpose = 'penalty_interest') AS n_penalty_interest,
           COUNT(*) FILTER (WHERE t.purpose = 'pension')        AS n_pension
    FROM loan l JOIN transactions t ON t.account_id = l.account_id AND t.trans_date < l.loan_date
    GROUP BY l.loan_id, l.loan_date
),
owner AS (
    SELECT dp.account_id, c.gender, c.birth_year,
           COUNT(*) OVER (PARTITION BY dp.account_id) AS n_dispositions
    FROM disposition dp JOIN client c USING (client_id)
    QUALIFY dp.disp_type = 'owner'
),
cards AS (
    SELECT l.loan_id, COUNT(cd.card_id) AS n_cards_before_loan
    FROM loan l
    JOIN disposition dp ON dp.account_id = l.account_id
    LEFT JOIN card cd ON cd.disp_id = dp.disp_id AND cd.issued_date < l.loan_date
    GROUP BY l.loan_id
)
SELECT l.loan_id, l.account_id, l.is_default,
       l.amount, l.duration_months, l.monthly_payment,
       a.statement_frequency,
       date_diff('day', a.opened_date, l.loan_date) AS account_age_days,
       d.avg_salary, d.unemployment_1996, d.urban_ratio, d.entrepreneurs_per_1000,
       d.crimes_1996 * 1000.0 / d.inhabitants AS crimes_per_1000,
       o.gender, year(l.loan_date) - o.birth_year AS owner_age, o.n_dispositions,
       c.n_cards_before_loan,
       tx.n_trans / tx.months_history AS trans_per_month,
       tx.avg_balance, tx.min_balance, tx.std_balance, tx.last_balance,
       tx.total_credit / tx.months_history AS avg_monthly_credit,
       tx.total_debit / tx.months_history AS avg_monthly_debit,
       l.monthly_payment / NULLIF(tx.total_credit / tx.months_history, 0) AS payment_to_income,
       tx.n_negative_balance, tx.n_penalty_interest, tx.n_pension
FROM loan l
JOIN account a USING (account_id)
JOIN district d ON d.district_id = a.district_id
JOIN owner o ON o.account_id = l.account_id
JOIN cards c ON c.loan_id = l.loan_id
JOIN tx ON tx.loan_id = l.loan_id
ORDER BY l.loan_id
"""
CATEGORICAL = ["statement_frequency", "gender"]
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=15,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              random_state=42, verbose=-1)


def load_features() -> pd.DataFrame:
    with connect() as con:
        df = con.execute(FEATURE_SQL).df()
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def train() -> dict:
    df = load_features()
    features = [c for c in df.columns if c not in ("loan_id", "account_id", "is_default")]
    X, y = df[features], df["is_default"].astype(int).to_numpy()

    oof = np.zeros(len(df))
    oof_lr = np.zeros(len(df))
    fold_auc = []
    X_num = pd.get_dummies(X, columns=CATEGORICAL, dtype=float).fillna(0)
    for train_idx, test_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        m = lgb.LGBMClassifier(**PARAMS).fit(X.iloc[train_idx], y[train_idx])
        oof[test_idx] = m.predict_proba(X.iloc[test_idx])[:, 1]
        fold_auc.append(roc_auc_score(y[test_idx], oof[test_idx]))
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        lr.fit(X_num.iloc[train_idx], y[train_idx])
        oof_lr[test_idx] = lr.predict_proba(X_num.iloc[test_idx])[:, 1]

    metrics = {
        "n_loans": int(len(df)), "n_defaults": int(y.sum()),
        "lgbm_auc_oof": round(roc_auc_score(y, oof), 4),
        "lgbm_auc_fold_mean": round(float(np.mean(fold_auc)), 4),
        "lgbm_auc_fold_std": round(float(np.std(fold_auc)), 4),
        "lgbm_pr_auc_oof": round(average_precision_score(y, oof), 4),
        "logreg_auc_oof": round(roc_auc_score(y, oof_lr), 4),
        "base_rate": round(float(y.mean()), 4),
    }
    final = lgb.LGBMClassifier(**PARAMS).fit(X, y)
    ARTIFACT.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "features": features,
                 "scores": df[["loan_id", "account_id"]].assign(oof_prob=oof),
                 "X": X.set_index(df["account_id"])}, ARTIFACT)
    METRICS.write_text(json.dumps(metrics, indent=2))
    return metrics


_cache = {}


def score_account(account_id: int) -> dict:
    """Out-of-fold default probability for the loan on `account_id`, with top drivers."""
    if "a" not in _cache:
        _cache["a"] = joblib.load(ARTIFACT)
    art = _cache["a"]
    row = art["scores"][art["scores"]["account_id"] == account_id]
    if row.empty:
        return {"account_id": account_id, "has_loan": False,
                "message": "This account has no loan, so there is nothing to score."}
    prob = float(row["oof_prob"].iloc[0])
    x = art["X"].loc[[account_id]]
    contrib = art["model"].predict(x, pred_contrib=True)[0][:-1]  # last value = bias
    order = np.argsort(-np.abs(contrib))[:3]
    drivers = [{"feature": art["features"][i],
                "value": round(float(x.iloc[0, i]), 2) if np.issubdtype(type(x.iloc[0, i]), np.number) else str(x.iloc[0, i]),
                "effect": "raises risk" if contrib[i] > 0 else "lowers risk"} for i in order]
    band = "high" if prob >= 0.3 else "medium" if prob >= 0.1 else "low"
    return {"account_id": account_id, "loan_id": int(row["loan_id"].iloc[0]), "has_loan": True,
            "default_probability": round(prob, 3), "risk_band": band, "top_drivers": drivers,
            "note": "Decision support only; a credit officer must review before any action."}


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
