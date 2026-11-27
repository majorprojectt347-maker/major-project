import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from typing import Dict, Any, List

class AnomalyDetector:
    def __init__(self, contamination: float = 0.05, n_estimators: int = 100, random_state: int = 42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state
        )
        self.features: List[str] = []

    def fit_predict(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict[str, Any]:
        """Runs unsupervised Isolation Forest anomaly detection."""
        self.features = feature_columns
        X = df[feature_columns].dropna()
        
        if len(X) == 0:
            raise ValueError("No valid rows remaining after dropping missing values in selected features.")

        self.model.fit(X)
        preds = self.model.predict(X) # 1 for normal, -1 for anomaly
        scores = -self.model.decision_function(X) # Higher score = more anomalous

        is_anomaly = preds == -1
        anomaly_count = int(np.sum(is_anomaly))
        normal_count = int(len(preds) - anomaly_count)

        # Build output dataframe with anomaly flags and scores
        results_df = df.loc[X.index].copy()
        results_df["anomaly"] = is_anomaly
        results_df["anomaly_score"] = np.round(scores, 4)

        score_distribution = {
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores))
        }

        # Histogram bins for anomaly score distribution
        hist, bin_edges = np.histogram(scores, bins=10)
        distribution_bins = [
            {"bin": f"{bin_edges[i]:.2f} - {bin_edges[i+1]:.2f}", "count": int(hist[i])}
            for i in range(len(hist))
        ]

        return {
            "total_records": len(X),
            "anomaly_count": anomaly_count,
            "normal_count": normal_count,
            "anomaly_percentage": round((anomaly_count / len(X)) * 100, 2),
            "score_distribution": score_distribution,
            "distribution_bins": distribution_bins,
            "records": results_df.to_dict(orient="records")
        }
