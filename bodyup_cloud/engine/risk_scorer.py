"""
CatBoost CVD risk scoring with SHAP explanations and model registry.

Part of bodyup_cloud.engine — V1 specification.
"""

import joblib
import shap
from typing import Dict, Optional

from bodyup_cloud import cvd


class CVDRiskScorer:
    """Cardiovascular disease risk scorer backed by a CatBoost model."""

    FEATURE_COLS = list(cvd.FEATURES)
    CAT_FEATURES = list(cvd.CATEGORICAL)

    def __init__(self, model_path: str, model_auc: float | None = None):
        self.model = joblib.load(model_path)
        self.explainer = shap.TreeExplainer(self.model)
        self._model_auc = model_auc

    def predict(self, features: dict) -> dict:
        """Run risk prediction with SHAP explanation.

        Parameters
        ----------
        features : dict
            Must contain all keys in FEATURE_COLS.

        Returns
        -------
        dict with risk_score, risk_level, feature_contributions,
        model_version, and model_auc.
        """
        df = cvd.model_row(features, self.FEATURE_COLS, self.CAT_FEATURES)
        proba = self.model.predict_proba(df)
        risk_score = float(proba[0, 1])

        shap_values = self.explainer.shap_values(df)
        # For binary classification TreeExplainer may return a list of two
        # arrays (one per class) or a single array.  We want class-1 values.
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        else:
            sv = shap_values[0]
        feature_contributions = {
            col: float(sv[i]) for i, col in enumerate(self.FEATURE_COLS)
        }

        return {
            "risk_score": risk_score,
            "risk_level": self._grade(risk_score),
            "feature_contributions": feature_contributions,
            "model_version": "2.0",
            "model_auc": self._model_auc if self._model_auc is not None else "not_evaluated",
        }

    _grade = staticmethod(cvd.risk_level)


class ModelRegistry:
    """Thread-safe registry for named CVDRiskScorer instances."""

    def __init__(self):
        self._models: Dict[str, CVDRiskScorer] = {}

    def register(self, name: str, model_path: str, model_auc: float | None = None):
        self._models[name] = CVDRiskScorer(model_path, model_auc=model_auc)

    def get(self, name: str = "default") -> CVDRiskScorer:
        if name not in self._models:
            raise KeyError(f"Model '{name}' not registered")
        return self._models[name]

    def list_models(self) -> list:
        return list(self._models.keys())
