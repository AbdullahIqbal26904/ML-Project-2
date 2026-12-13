"""LIME + SHAP explanations of the SAME model output: P(fraud), on the probability scale.

Shared by the Streamlit app and ``src/eval_explanations.py`` so their numbers always match.
Both explainers work on the encoded matrix where one column == one original feature, so their
results map straight back to the raw input features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.model_io import FraudModel
from src.preprocess import ARTIFACTS_DIR, FEATURE_DESCRIPTIONS, decode_value

OUTPUT_SCALE = "probability of fraud (0-1)"


def _last_label(obj, label=1):
    """LIME stores score / local_pred either as scalars/arrays or as {label: value} dicts."""
    if isinstance(obj, dict):
        obj = obj[label]
    return float(np.ravel(obj)[0])


class Explainers:
    def __init__(self, model: FraudModel, art_dir: Path | str = ARTIFACTS_DIR):
        import shap

        self.model = model
        self.meta = model.meta
        self.features = model.features
        art_dir = Path(art_dir)
        self.background = pd.read_parquet(art_dir / "shap_background.parquet")[self.features]
        self.lime_train = pd.read_parquet(art_dir / "lime_train.parquet")[self.features]

        # SHAP: interventional TreeSHAP on the probability output -> exact additivity in probability units.
        # (an explicit masker keeps all 200 background rows; shap otherwise subsamples to 100)
        masker = shap.maskers.Independent(self.background, max_samples=len(self.background))
        self.shap_explainer = shap.TreeExplainer(
            model.booster, data=masker,
            feature_perturbation="interventional", model_output="probability")

        # LIME: binary + categorical features are treated as categorical (perturbed by sampling categories).
        cat_feats = list(self.meta["categorical"]) + list(self.meta["binary"])
        self.lime_cat_idx = [self.features.index(f) for f in cat_feats]
        self.lime_cat_names = {self.features.index(f): self.meta["category_map"][f]
                               for f in self.meta["categorical"]}
        for f in self.meta["binary"]:
            self.lime_cat_names[self.features.index(f)] = ["0", "1"]
        self._lime_cache: dict[int, object] = {}

    # ------------------------------------------------------------------ LIME
    def lime_explainer(self, seed: int):
        if seed not in self._lime_cache:
            from lime.lime_tabular import LimeTabularExplainer
            self._lime_cache[seed] = LimeTabularExplainer(
                training_data=self.lime_train.values,
                feature_names=self.features,
                class_names=["legit", "fraud"],
                categorical_features=self.lime_cat_idx,
                categorical_names=self.lime_cat_names,
                discretize_continuous=True,
                mode="classification",
                random_state=seed,
            )
        return self._lime_cache[seed]

    def lime_explain(self, x_enc: pd.DataFrame | np.ndarray, seed: int = 42, num_samples: int = 5000) -> dict:
        x = np.asarray(x_enc, dtype="float64").reshape(-1)
        exp = self.lime_explainer(seed).explain_instance(
            x, self.model.predict_proba, labels=(1,),
            num_features=len(self.features), num_samples=num_samples)
        pairs = exp.as_map()[1]                      # [(feature_idx, weight), ...] sorted by |weight|
        rules = dict(exp.as_list(label=1))           # rule text -> weight (same order as as_map)
        rule_list = list(rules.keys())
        weights = pd.Series({self.features[i]: w for i, w in pairs}, dtype="float64")
        rule_by_feature = {self.features[i]: rule_list[k] for k, (i, _) in enumerate(pairs)}
        model_pred = float(self.model.predict_fraud(x)[0])
        local_pred = _last_label(exp.local_pred)
        return {
            "weights": weights.reindex(self.features),
            "rules": rule_by_feature,
            "intercept": _last_label(exp.intercept),
            "r2": _last_label(exp.score),
            "local_pred": local_pred,
            "model_pred": model_pred,
            "abs_gap": abs(local_pred - model_pred),
            "seed": seed,
            "num_samples": num_samples,
        }

    # ------------------------------------------------------------------ SHAP
    def shap_explain(self, x_enc: pd.DataFrame) -> dict:
        x_df = x_enc[self.features] if isinstance(x_enc, pd.DataFrame) else pd.DataFrame(
            np.atleast_2d(x_enc), columns=self.features)
        sv = np.asarray(self.shap_explainer.shap_values(x_df))
        if sv.ndim == 3:            # (n, features, classes) in some shap versions
            sv = sv[..., -1]
        sv = sv.reshape(-1)
        base = float(np.ravel(self.shap_explainer.expected_value)[-1])
        recon = base + float(sv.sum())
        model_pred = float(self.model.predict_fraud(x_df)[0])
        return {
            "values": pd.Series(sv, index=self.features, dtype="float64"),
            "base_value": base,
            "reconstructed": recon,
            "model_pred": model_pred,
            "abs_error": abs(recon - model_pred),
            "scale": OUTPUT_SCALE,
        }


# ---------------------------------------------------------------------- agreement
def agreement(lime_w: pd.Series, shap_v: pd.Series, k: int = 3) -> dict:
    """Top-k feature agreement (|shared| / k) and sign agreement among shared features."""
    top_l = list(lime_w.abs().sort_values(ascending=False).index[:k])
    top_s = list(shap_v.abs().sort_values(ascending=False).index[:k])
    shared = [f for f in top_l if f in top_s]
    signs = {f: (bool(np.sign(lime_w[f]) == np.sign(shap_v[f]))) for f in shared}
    rank_corr = float(pd.Series(lime_w.abs()).rank().corr(pd.Series(shap_v.abs()).rank()))
    return {
        "top_lime": top_l,
        "top_shap": top_s,
        "shared": shared,
        "topk_agreement": len(shared) / k,
        "direction_agreement": (sum(signs.values()) / len(signs)) if signs else float("nan"),
        "direction_by_feature": signs,
        "spearman_abs_importance": rank_corr,
    }


# ---------------------------------------------------------------------- plain language
def _fmt_value(feature: str, code: float, meta: dict) -> str:
    v = decode_value(feature, code, meta)
    if feature in meta.get("missing_neg1_cols", []) + meta.get("missing_negative_cols", []) and float(code) < 0:
        return "unknown"
    if feature in meta["binary"]:
        return "yes" if float(v) == 1 else "no"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def plain_language(x_enc: pd.DataFrame, shap_res: dict, lime_res: dict, agr: dict, meta: dict) -> str:
    p = shap_res["model_pred"]
    thr = float(meta["threshold"])
    base = shap_res["base_value"]
    flagged = p >= thr
    vals = shap_res["values"]
    up = vals[vals > 0].sort_values(ascending=False).head(3)
    down = vals[vals < 0].sort_values().head(3)
    row = x_enc.iloc[0]

    def one(f):
        desc, val = FEATURE_DESCRIPTIONS.get(f, f), _fmt_value(f, row[f], meta)
        # binary descriptions are statements ("the home phone number is valid"), so give the answer after them
        return f"**{f}** ({desc}: {val})" if f in meta["binary"] else f"**{f}** = {val} ({desc})"

    def describe(series):
        return "; ".join(
            f"{one(f)}, {'+' if s > 0 else '−'}{abs(s) * 100:.2f} pts" for f, s in series.items()) or "none"

    level = "much higher than" if p > 3 * base else "higher than" if p > base else "lower than"
    lines = [
        f"The model estimates a **{p:.1%} chance that this application is fraudulent**, {level} the "
        f"average application in the reference data ({base:.1%}).",
        f"Under the bank's operating rule (flag when the score is ≥ {thr:.1%}, which flags about 5% of "
        f"genuine applications), this application would be **{'flagged for manual review' if flagged else 'not flagged'}**.",
        f"- Factors that **raised** the score most: {describe(up)}.",
        f"- Factors that **lowered** the score most: {describe(down)}.",
        f"- The two explanation methods (LIME and SHAP) share **{len(agr['shared'])} of their top 3** "
        f"features; LIME's simple local model fits the black box with R² = {lime_res['r2']:.2f} "
        f"({'good' if lime_res['r2'] >= 0.5 else 'moderate' if lime_res['r2'] >= 0.2 else 'weak'} fit).",
    ]
    return "\n".join(lines)


LIMITATIONS = """
* **Association, not causation.** The explanations describe how *this model* reacts to the inputs;
  changing a value in real life would not necessarily change the true fraud risk.
* **LIME is an approximation.** It fits a simple model to random perturbations around this application;
  its results change with the random seed and can be unreliable when its fit (R²) is low.
* **SHAP depends on a reference set.** Contributions are measured against 200 training applications;
  correlated features (e.g. the three *velocity* features) can share or swap credit.
* **Rare-event scores.** Fraud is ~1% of applications, so even "high" probabilities are often small numbers;
  the score is a ranking signal, not a verdict.
* **Fairness.** Age, income and employment status are protected or sensitive attributes. If they drive a decision,
  that should be reviewed by a human. The model is a decision-support tool, not a final decision.
"""
