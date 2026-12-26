"""
train_anomaly_model.py
-----------------------
Run this once (offline) to:
    1. Generate a realistic mock dataset of vendor transactions
       (stand-in for SROIE / real expense data you don't have labels for).
    2. Compute per-vendor and per-category average spend (used as
       features at inference time).
    3. Fit an Isolation Forest on the engineered features.
    4. Save both the model and the stats to /models so the Streamlit
       app can load them instantly without retraining.

Usage:
    python train_anomaly_model.py
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

np.random.seed(42)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# 1. Mock dataset generation
#    Each "vendor" has a category and a typical spend range. Normal
#    transactions cluster around that range; we inject a small number
#    of deliberate outliers (fraud-like) to sanity check the model.
# ---------------------------------------------------------------------
VENDORS = {
    "Starbucks":        {"category": "Coffee/Food",   "mean": 8,     "std": 3},
    "Local Cafe":       {"category": "Coffee/Food",   "mean": 6,     "std": 2},
    "Uber":             {"category": "Travel",        "mean": 25,    "std": 10},
    "Delta Airlines":   {"category": "Travel",        "mean": 350,   "std": 120},
    "Marriott Hotels":  {"category": "Lodging",        "mean": 180,   "std": 60},
    "Staples":          {"category": "Office Supplies","mean": 45,    "std": 20},
    "Best Buy":         {"category": "Electronics",   "mean": 300,   "std": 150},
    "Target":           {"category": "Retail",        "mean": 60,    "std": 30},
    "AWS":              {"category": "Software",      "mean": 500,   "std": 200},
    "Zoom":             {"category": "Software",      "mean": 15,    "std": 5},
}

N_NORMAL_PER_VENDOR = 60
N_INJECTED_ANOMALIES = 15

rows = []
for vendor, meta in VENDORS.items():
    amounts = np.random.normal(loc=meta["mean"], scale=meta["std"], size=N_NORMAL_PER_VENDOR)
    amounts = np.clip(amounts, 1, None)  # no negative spend
    for amt in amounts:
        rows.append(
            {
                "vendor": vendor,
                "category": meta["category"],
                "amount": round(float(amt), 2),
                "day_of_week": np.random.randint(0, 7),
            }
        )

# Inject clear anomalies: e.g. a coffee shop receipt for $1000+
vendors_list = list(VENDORS.keys())
for _ in range(N_INJECTED_ANOMALIES):
    vendor = np.random.choice(vendors_list)
    meta = VENDORS[vendor]
    inflated_amount = meta["mean"] * np.random.uniform(15, 40)  # wildly out of range
    rows.append(
        {
            "vendor": vendor,
            "category": meta["category"],
            "amount": round(float(inflated_amount), 2),
            "day_of_week": np.random.randint(0, 7),
        }
    )

df = pd.DataFrame(rows)
df.to_csv(os.path.join("sample_data", "mock_transactions.csv"), index=False)
print(f"Generated mock dataset with {len(df)} rows -> sample_data/mock_transactions.csv")

# ---------------------------------------------------------------------
# 2. Compute vendor/category baselines (used as features at inference)
# ---------------------------------------------------------------------
vendor_stats = df.groupby("vendor")["amount"].mean().to_dict()
category_stats = df.groupby("category")["amount"].mean().to_dict()
global_mean_amount = float(df["amount"].mean())

joblib.dump(
    {
        "vendor_stats": vendor_stats,
        "category_stats": category_stats,
        "global_mean_amount": global_mean_amount,
    },
    os.path.join(MODELS_DIR, "vendor_category_stats.joblib"),
)

# ---------------------------------------------------------------------
# 3. Feature engineering (must match anomaly_detector.py exactly)
# ---------------------------------------------------------------------
def build_features(row):
    vendor_avg = vendor_stats.get(row["vendor"], global_mean_amount)
    category_avg = category_stats.get(row["category"], global_mean_amount)
    ratio = row["amount"] / vendor_avg if vendor_avg > 0 else 1.0
    log_amount = np.log1p(row["amount"])
    return pd.Series(
        {
            "amount": row["amount"],
            "log_amount": log_amount,
            "vendor_avg": vendor_avg,
            "ratio_to_vendor_avg": ratio,
            "category_avg": category_avg,
            "day_of_week": row["day_of_week"],
        }
    )

features_df = df.apply(build_features, axis=1)

# ---------------------------------------------------------------------
# 4. Train Isolation Forest
#    contamination = expected proportion of anomalies in training data.
#    We injected 15 out of (600+15) ~= 2.4%, so we set contamination
#    slightly above that to be a bit more conservative in production.
# ---------------------------------------------------------------------
contamination = min(0.05, N_INJECTED_ANOMALIES / len(df))

model = IsolationForest(
    n_estimators=200,
    contamination=contamination,
    random_state=42,
)
model.fit(features_df.values)

joblib.dump(model, os.path.join(MODELS_DIR, "isolation_forest.joblib"))
print(f"Trained IsolationForest (contamination={contamination:.3f}) -> models/isolation_forest.joblib")

# Quick sanity check
predictions = model.predict(features_df.values)
n_flagged = (predictions == -1).sum()
print(f"Sanity check: model flagged {n_flagged} / {len(df)} transactions as anomalies.")
