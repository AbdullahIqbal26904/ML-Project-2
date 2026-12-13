"""Load the saved (already trained) model for inference. The app never retrains."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import ARTIFACTS_DIR, load_metadata


class FraudModel:
    """Thin wrapper around the native LightGBM / XGBoost booster saved by the training notebook."""

    def __init__(self, meta: dict | None = None, art_dir: Path | str = ARTIFACTS_DIR):
        self.meta = meta or load_metadata(art_dir)
        self.features = self.meta["feature_order"]
        self.kind = self.meta["model_type"]
        path = str(Path(art_dir) / self.meta["model_file"])
        if self.kind == "lightgbm":
            import lightgbm as lgb
            self.booster = lgb.Booster(model_file=path)
        elif self.kind == "xgboost":
            import xgboost as xgb
            self.booster = xgb.Booster()
            self.booster.load_model(path)
        else:
            raise ValueError(f"Unknown model_type {self.kind!r}")
        self.threshold = float(self.meta["threshold"])

    def _frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[self.features].astype("float64")
        X = np.atleast_2d(np.asarray(X, dtype="float64"))
        return pd.DataFrame(X, columns=self.features)

    def predict_fraud(self, X) -> np.ndarray:
        """P(fraud) for each row of an *encoded* matrix."""
        df = self._frame(X)
        if self.kind == "lightgbm":
            return np.asarray(self.booster.predict(df), dtype="float64")
        import xgboost as xgb
        return np.asarray(self.booster.predict(xgb.DMatrix(df)), dtype="float64")

    def predict_proba(self, X) -> np.ndarray:
        """[P(legit), P(fraud)]: the signature LIME expects."""
        p = self.predict_fraud(X)
        return np.column_stack([1.0 - p, p])
