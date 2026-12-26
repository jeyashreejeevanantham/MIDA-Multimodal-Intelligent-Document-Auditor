"""
anomaly_detector.py
--------------------
Step 3 of MIDA: Fraud & Anomaly Detection (the core ML)

Responsibility:
    Take the structured fields pulled out by entity_extractor.py
    (vendor, amount, category, date) and decide whether this document
    "looks like" the normal transactions the model was trained on, or
    whether it's an outlier worth a human's attention.

Why Isolation Forest:
    - Unsupervised: we don't need a labeled "fraud/not fraud" dataset,
      which realistically nobody has for a student project.
    - Isolates anomalies by randomly partitioning feature space —
      outliers require fewer splits to isolate, which is what gives
      the "anomaly score".
    - Handles mixed numeric features well and trains in milliseconds
      on a mock dataset.

Features used per transaction:
    1. amount                      (raw value)
    2. log(amount + 1)             (compress the long tail so a single
                                     $50,000 invoice doesn't dominate)
    3. vendor_avg_amount           (this vendor's historical average)
    4. amount_to_vendor_avg_ratio  (this transaction / vendor's average —
                                     the single strongest fraud signal:
                                     a coffee shop receipt for $5,000 has
                                     a ratio of ~100x)
    5. category_avg_amount         (category-level average, for unseen
                                     vendors)
    6. day_of_week                 (weekend/odd-hour submissions are
                                     mildly more suspicious in expense
                                     fraud datasets)
"""

from dataclasses import dataclass
from typing import Optional, List
import numpy as np
import pandas as pd
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "isolation_forest.joblib")
STATS_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "vendor_category_stats.joblib")


@dataclass
class AnomalyResult:
    is_anomaly: bool
    risk_score: float  # 0 (safe) to 100 (highly suspicious)
    raw_iforest_score: float
    reasons: List[str]


class AnomalyDetector:
    def __init__(self, model_path: str = MODEL_PATH, stats_path: str = STATS_PATH):
        self.model = None
        self.vendor_stats = {}
        self.category_stats = {}
        self.global_mean_amount = 0.0

        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
        if os.path.exists(stats_path):
            stats = joblib.load(stats_path)
            self.vendor_stats = stats.get("vendor_stats", {})
            self.category_stats = stats.get("category_stats", {})
            self.global_mean_amount = stats.get("global_mean_amount", 0.0)

    def _build_features(self, vendor: str, amount: float, category: str, day_of_week: int) -> np.ndarray:
        vendor_avg = self.vendor_stats.get(vendor, self.global_mean_amount)
        category_avg = self.category_stats.get(category, self.global_mean_amount)
        ratio = amount / vendor_avg if vendor_avg > 0 else 1.0
        log_amount = np.log1p(amount)

        return np.array([[amount, log_amount, vendor_avg, ratio, category_avg, day_of_week]])

    def predict(
        self,
        vendor: str,
        amount: float,
        category: str = "General",
        day_of_week: int = 0,
    ) -> AnomalyResult:
        if self.model is None:
            raise RuntimeError(
                "No trained model found. Run train_anomaly_model.py first "
                "to generate models/isolation_forest.joblib"
            )
        if amount is None:
            # Nothing to score — surface this clearly instead of guessing.
            return AnomalyResult(
                is_anomaly=True,
                risk_score=100.0,
                raw_iforest_score=0.0,
                reasons=["Could not extract a total amount from the document."],
            )

        features = self._build_features(vendor, amount, category, day_of_week)

        # decision_function: higher = more normal, lower/negative = more anomalous
        raw_score = float(self.model.decision_function(features)[0])
        prediction = int(self.model.predict(features)[0])  # 1 = normal, -1 = anomaly

        # Map decision_function (~ -0.5 to 0.5) to a 0-100 risk score.
        risk_score = float(np.clip((0.5 - raw_score) * 100, 0, 100))

        reasons = []
        vendor_avg = self.vendor_stats.get(vendor, None)
        if vendor_avg is not None and vendor_avg > 0 and amount > vendor_avg * 5:
            reasons.append(
                f"Amount is {amount / vendor_avg:.1f}x this vendor's historical average "
                f"(₹/$ {vendor_avg:,.2f})."
            )
        if vendor_avg is None:
            reasons.append("Vendor not seen in training history — no baseline to compare against.")
        if prediction == -1 and not reasons:
            reasons.append("Overall spending pattern (amount, category, vendor) is statistically unusual.")
        if prediction == 1 and not reasons:
            reasons.append("Transaction is consistent with historical patterns.")

        return AnomalyResult(
            is_anomaly=(prediction == -1),
            risk_score=round(risk_score, 1),
            raw_iforest_score=round(raw_score, 4),
            reasons=reasons,
        )
