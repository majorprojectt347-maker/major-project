import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

class ConditionClassifier:
    def __init__(self, algorithm: str = "random_forest", hyperparameters: Dict[str, Any] = None):
        self.algorithm = algorithm.lower()
        self.hyperparameters = hyperparameters or {}
        self.label_encoder = LabelEncoder()
        self.feature_columns: List[str] = []
        self.model = None

    def _init_model(self):
        if self.algorithm == "random_forest":
            n_estimators = self.hyperparameters.get("n_estimators", 100)
            max_depth = self.hyperparameters.get("max_depth", None)
            min_samples_split = self.hyperparameters.get("min_samples_split", 2)
            self.model = RandomForestClassifier(
                n_estimators=int(n_estimators),
                max_depth=int(max_depth) if max_depth is not None else None,
                min_samples_split=int(min_samples_split),
                random_state=42
            )
        elif self.algorithm == "xgboost":
            n_estimators = self.hyperparameters.get("n_estimators", 100)
            max_depth = self.hyperparameters.get("max_depth", 6)
            learning_rate = self.hyperparameters.get("learning_rate", 0.1)
            self.model = XGBClassifier(
                n_estimators=int(n_estimators),
                max_depth=int(max_depth),
                learning_rate=float(learning_rate),
                random_state=42,
                eval_metric="mlogloss"
            )
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")

    def train_and_evaluate(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        target_column: str,
        test_size: float = 0.2,
        is_chronological: bool = False
    ) -> Dict[str, Any]:
        """Trains classifier and computes realistic evaluation metrics."""
        self.feature_columns = feature_columns
        self._init_model()

        # Clean null values in selected features and target
        data = df[feature_columns + [target_column]].dropna().copy()
        if len(data) < 10:
            raise ValueError("Dataset has too few records for training (< 10).")

        X = data[feature_columns]
        y_raw = data[target_column].astype(str).str.strip().str.replace("_", " ")
        y = self.label_encoder.fit_transform(y_raw)
        classes = [str(c) for c in self.label_encoder.classes_]

        if len(classes) < 2:
            raise ValueError(
                f"Target column '{target_column}' must contain at least 2 distinct classes for classification (found {len(classes)})."
            )

        # Train / Test split
        counts = pd.Series(y).value_counts()
        stratify = y if (counts >= 2).all() else None
        if is_chronological:
            split_idx = int(len(X) * (1 - test_size))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            if len(np.unique(y_train)) < len(classes) or len(X_test) == 0:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=stratify
                )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=stratify
            )

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted", zero_division=0
        )

        cm = confusion_matrix(y_test, y_pred, labels=range(len(classes)))
        cm_data = {
            "classes": classes,
            "matrix": cm.tolist()
        }

        # Feature importances
        feature_importances = []
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            feature_importances = [
                {"feature": feat, "importance": round(float(imp), 4)}
                for feat, imp in sorted(zip(feature_columns, importances), key=lambda x: x[1], reverse=True)
            ]

        # Per-class metrics
        prec_cls, rec_cls, f1_cls, supp_cls = precision_recall_fscore_support(
            y_test, y_pred, labels=range(len(classes)), zero_division=0
        )
        per_class_metrics = {}
        for idx, cls_name in enumerate(classes):
            per_class_metrics[cls_name] = {
                "precision": round(float(prec_cls[idx]), 4),
                "recall": round(float(rec_cls[idx]), 4),
                "f1_score": round(float(f1_cls[idx]), 4),
                "support": int(supp_cls[idx])
            }

        metrics = {
            "accuracy": round(acc, 4),
            "precision_macro": round(float(precision_macro), 4),
            "recall_macro": round(float(recall_macro), 4),
            "f1_macro": round(float(f1_macro), 4),
            "precision_weighted": round(float(precision_weighted), 4),
            "recall_weighted": round(float(recall_weighted), 4),
            "f1_weighted": round(float(f1_weighted), 4),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "confusion_matrix": cm_data,
            "per_class": per_class_metrics,
            "feature_importances": feature_importances
        }

        return metrics

    def predict(self, feature_values: Dict[str, Any]) -> Tuple[str, Dict[str, float]]:
        """Predicts equipment condition and class probabilities for a single record."""
        if not self.feature_columns:
            raise ValueError("Model has no configured feature columns.")
        missing = [
            f for f in self.feature_columns
            if f not in feature_values or feature_values[f] is None or str(feature_values[f]).strip() == ""
        ]
        if missing:
            raise ValueError(f"Missing required features: {', '.join(missing)}")

        try:
            row = [float(feature_values[f]) for f in self.feature_columns]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"All telemetry features must be numeric: {exc}")

        if not np.all(np.isfinite(row)):
            raise ValueError("Telemetry features must be finite numbers.")

        X = np.array([row])
        pred_idx = self.model.predict(X)[0]
        pred_label = str(self.label_encoder.classes_[pred_idx])

        probabilities = {}
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[0]
            for idx, cls_name in enumerate(self.label_encoder.classes_):
                probabilities[str(cls_name)] = round(float(probs[idx]), 4)

        return pred_label, probabilities

    def save(self, filepath: str):
        payload = {
            "model": self.model,
            "label_encoder": self.label_encoder,
            "algorithm": self.algorithm,
            "feature_columns": self.feature_columns,
            "hyperparameters": self.hyperparameters
        }
        joblib.dump(payload, filepath)

    @classmethod
    def load(cls, filepath: str) -> "ConditionClassifier":
        payload = joblib.load(filepath)
        classifier = cls(algorithm=payload["algorithm"], hyperparameters=payload.get("hyperparameters", {}))
        classifier.model = payload["model"]
        classifier.label_encoder = payload["label_encoder"]
        classifier.feature_columns = payload["feature_columns"]
        return classifier
