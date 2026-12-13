"""Explainable bank-account-fraud scoring app (BAF / Feedzai dataset).

Loads the saved model + explainer artifacts once (no retraining), accepts one application,
validates it, and shows the fraud probability with LIME and SHAP explanations, their diagnostics,
cross-method agreement and a plain-language summary.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.explain import LIMITATIONS, OUTPUT_SCALE, Explainers, agreement, plain_language
from src.model_io import FraudModel
from src.preprocess import (ARTIFACTS_DIR, FEATURE_DESCRIPTIONS, FEATURE_GROUPS, encode, load_metadata,
                            row_to_frame, validate_row)

st.set_page_config(page_title="Explainable Fraud Detection", page_icon="🔎", layout="wide")


# ----------------------------------------------------------------------------- artifacts (loaded once)
@st.cache_resource(show_spinner="Loading model and explainers…")
def load_artifacts():
    meta = load_metadata(ARTIFACTS_DIR)
    model = FraudModel(meta, ARTIFACTS_DIR)
    explainers = Explainers(model, ARTIFACTS_DIR)
    ex_path = Path(ARTIFACTS_DIR) / "app_examples.parquet"
    examples = pd.read_parquet(ex_path) if ex_path.exists() else None
    return meta, model, explainers, examples


meta, model, explainers, examples = load_artifacts()
FEATURES = meta["feature_order"]
MISSING_COLS = set(meta["missing_neg1_cols"]) | set(meta["missing_negative_cols"])


# ----------------------------------------------------------------------------- input state helpers
def set_inputs(row: dict | None = None, label: int | None = None):
    """Fill the form from a raw row (or training defaults when row is None)."""
    for f in FEATURES:
        info = meta["features"][f]
        v = info["default"] if row is None else row[f]
        if info["type"] == "categorical":
            st.session_state[f"f_{f}"] = str(v)
        elif info["type"] == "binary":
            st.session_state[f"f_{f}"] = bool(int(v))
        else:
            unknown = f in MISSING_COLS and float(v) < 0
            st.session_state[f"u_{f}"] = unknown
            st.session_state[f"f_{f}"] = float(info["default"] if unknown else v)
    st.session_state["example_label"] = label
    st.session_state.pop("result", None)


def load_example(fraud: bool):
    pool = examples[examples[meta["target"]] == int(fraud)]
    r = pool.sample(1).iloc[0]
    set_inputs(r.to_dict(), int(r[meta["target"]]))


if "initialised" not in st.session_state:
    set_inputs()
    st.session_state["initialised"] = True


def collect_row() -> dict:
    row = {}
    for f in FEATURES:
        info = meta["features"][f]
        if info["type"] == "categorical":
            row[f] = st.session_state[f"f_{f}"]
        elif info["type"] == "binary":
            row[f] = int(st.session_state[f"f_{f}"])
        elif f in MISSING_COLS and st.session_state.get(f"u_{f}", False):
            row[f] = -1.0
        else:
            row[f] = st.session_state[f"f_{f}"]
    return row


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    st.markdown(f"**{meta.get('model_name', meta['model_type'])}** trained on months 0–4 of the "
                f"Feedzai *Bank Account Fraud* dataset (temporal split).")
    st.markdown(f"Decision threshold: **{meta['threshold']:.4f}** "
                f"(*{meta.get('threshold_rule', '')}*)")
    tm = meta.get("test_metrics", {}).get(meta.get("model_name", ""), {})
    if tm:
        c1, c2 = st.columns(2)
        c1.metric("Test PR-AUC", f"{tm['pr_auc']:.3f}")
        c2.metric("Recall @5% FPR", f"{tm['recall_at_5pct_fpr']:.1%}")
    st.divider()
    st.header("Try an example")
    if examples is not None:
        b1, b2 = st.columns(2)
        b1.button("Random fraud", on_click=load_example, args=(True,), width="stretch")
        b2.button("Random legit", on_click=load_example, args=(False,), width="stretch")
        st.caption("Real held-out applications from the test months (6–7).")
    st.button("Reset to typical values", on_click=set_inputs, width="stretch")
    st.divider()
    st.header("LIME settings")
    lime_seed = st.number_input("Random seed", min_value=0, max_value=10_000, value=42, step=1)
    lime_samples = st.select_slider("Perturbation samples", options=[1000, 2000, 5000, 10000], value=5000)

# ----------------------------------------------------------------------------- header
st.title("🔎 Explainable Bank-Account Fraud Detection")
st.markdown("Enter one bank-account **opening application**. The model estimates the probability that it is "
            "fraudulent and two explanation methods, **LIME** and **SHAP**, show *why*. "
            f"All explanations are on the **{OUTPUT_SCALE}** scale.")

# ----------------------------------------------------------------------------- input form
with st.form("application"):
    tabs = st.tabs(list(FEATURE_GROUPS))
    for tab, (group, feats) in zip(tabs, FEATURE_GROUPS.items()):
        with tab:
            cols = st.columns(3)
            for j, f in enumerate(feats):
                info = meta["features"][f]
                desc = FEATURE_DESCRIPTIONS.get(f, f)
                with cols[j % 3]:
                    if info["type"] == "categorical":
                        st.selectbox(f, info["categories"], key=f"f_{f}", help=desc)
                    elif info["type"] == "binary":
                        st.checkbox(f, key=f"f_{f}", help=desc)
                    else:
                        integer = info.get("is_integer", False)
                        span = info["max"] - info["min"]
                        st.number_input(
                            f, key=f"f_{f}", step=1.0 if integer else float(max(span / 100, 1e-4)),
                            format="%.0f" if integer else "%.4f",
                            help=f"{desc}. Training range: [{info['min']:g}, {info['max']:g}]")
                        if f in MISSING_COLS:
                            st.checkbox("unknown / not provided", key=f"u_{f}",
                                        help=f"Missing in {info.get('missing_rate_train', 0):.0%} of training "
                                             "applications; encoded as -1 like in the original data.")
    submitted = st.form_submit_button("Score and explain", type="primary", width="stretch")

# ----------------------------------------------------------------------------- compute
if submitted:
    row = collect_row()
    errors = validate_row(row, meta)
    if errors:
        st.session_state.pop("result", None)
        st.error("Please fix the following inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
        st.stop()
    with st.spinner("Scoring and computing LIME + SHAP…"):
        raw = row_to_frame(row, meta)
        x = encode(raw, meta)
        lime_r = explainers.lime_explain(x, seed=int(lime_seed), num_samples=int(lime_samples))
        shap_r = explainers.shap_explain(x)
        agr = agreement(lime_r["weights"], shap_r["values"], k=3)
    st.session_state["result"] = {"raw": raw, "x": x, "lime": lime_r, "shap": shap_r, "agr": agr}

res = st.session_state.get("result")
if res is None:
    st.info("Fill in the form (or load an example from the sidebar) and press **Score and explain**.")
    st.stop()

raw, x, lime_r, shap_r, agr = res["raw"], res["x"], res["lime"], res["shap"], res["agr"]
p = shap_r["model_pred"]
flag = p >= model.threshold

# ----------------------------------------------------------------------------- 1. prediction
st.header("1 · Prediction")
c1, c2, c3, c4 = st.columns(4)
c1.metric("P(fraud)", f"{p:.2%}")
c2.metric("P(legitimate)", f"{1 - p:.2%}")
c3.metric("Decision", "⚠️ Flag for review" if flag else "✅ Not flagged",
          help=f"Flagged when P(fraud) ≥ {model.threshold:.4f} ({meta.get('threshold_rule', '')}).")
c4.metric("Average P(fraud) (SHAP baseline)", f"{shap_r['base_value']:.2%}")
st.progress(min(p / max(model.threshold * 2, 1e-9), 1.0),
            text=f"Score relative to the decision threshold ({p / model.threshold:.2f}× threshold)")
if st.session_state.get("example_label") is not None:
    st.caption(f"Loaded example. True label in the dataset: "
               f"**{'fraud' if st.session_state['example_label'] == 1 else 'legitimate'}** "
               "(edit any field to create your own scenario).")

# ----------------------------------------------------------------------------- 2. local explanations
st.header("2 · Local explanations")
st.caption("Red = pushes towards fraud, blue = pushes towards legitimate. Both explain the same output: "
           f"the model's {OUTPUT_SCALE}.")
left, right = st.columns(2)
TOPN = 10
with left:
    st.subheader("LIME")
    w = lime_r["weights"].reindex(lime_r["weights"].abs().sort_values(ascending=False).index[:TOPN])[::-1]
    labels = [lime_r["rules"].get(f, f) for f in w.index]
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * TOPN + 1))
    ax.barh(labels, w.values, color=["#c0392b" if v > 0 else "#2e86c1" for v in w.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("local surrogate weight (Δ P(fraud))")
    ax.set_title(f"Top {TOPN} LIME features (seed {lime_r['seed']}, {lime_r['num_samples']} samples)")
    st.pyplot(fig, clear_figure=True)
with right:
    st.subheader("SHAP")
    import shap
    display = [f"{v:.4g}" if isinstance(v, float) else str(v) for v in raw.iloc[0][FEATURES]]
    expl = shap.Explanation(values=shap_r["values"].values, base_values=shap_r["base_value"],
                            data=x.iloc[0].values, display_data=display, feature_names=FEATURES)
    plt.figure(figsize=(6.5, 0.42 * TOPN + 1))
    shap.plots.waterfall(expl, max_display=TOPN, show=False)
    plt.title("SHAP waterfall: baseline → this prediction")
    st.pyplot(plt.gcf(), clear_figure=True)

# ----------------------------------------------------------------------------- 3. diagnostics
st.header("3 · Diagnostics")
d1, d2 = st.columns(2)
with d1:
    st.subheader("LIME diagnostics")
    st.table(pd.DataFrame({
        "value": [f"{lime_r['r2']:.4f}", f"{lime_r['model_pred']:.6f}", f"{lime_r['local_pred']:.6f}",
                  f"{lime_r['abs_gap']:.6f}", f"{lime_r['intercept']:.6f}"]},
        index=["Local weighted fidelity R²", "Black-box prediction P(fraud)", "Surrogate prediction at x",
               "|black-box − surrogate|", "Surrogate intercept"]))
    st.caption("R² measures how well LIME's weighted linear model reproduces the black box on the "
               "perturbed neighbourhood (1 = perfect).")
with d2:
    st.subheader("SHAP diagnostics")
    st.table(pd.DataFrame({
        "value": [f"{shap_r['base_value']:.6f}", f"{shap_r['values'].sum():+.6f}",
                  f"{shap_r['reconstructed']:.6f}", f"{shap_r['model_pred']:.6f}", f"{shap_r['abs_error']:.2e}",
                  "probability"]},
        index=["Baseline E[f(x)] (expected value)", "Sum of SHAP values", "Reconstructed output = baseline + sum",
               "Model output P(fraud)", "|reconstruction error|", "Output scale"]))
    st.caption("Interventional TreeSHAP against 200 training applications, explaining the probability output "
               "(not log-odds), so the reconstruction equals the predicted probability.")

# ----------------------------------------------------------------------------- 4. agreement
st.header("4 · Agreement between LIME and SHAP")
a1, a2, a3 = st.columns(3)
a1.metric("Top-3 feature agreement", f"{agr['topk_agreement']:.2f}", help="|top-3 LIME ∩ top-3 SHAP| / 3")
a2.metric("Directional agreement (shared)",
          "n/a" if np.isnan(agr["direction_agreement"]) else f"{agr['direction_agreement']:.2f}",
          help="Share of the common top-3 features whose LIME weight and SHAP value have the same sign.")
a3.metric("Rank correlation |importance|", f"{agr['spearman_abs_importance']:.2f}",
          help="Spearman correlation of absolute importances over all features (extra).")
tbl = pd.DataFrame({
    "rank": [1, 2, 3],
    "LIME top-3": agr["top_lime"],
    "SHAP top-3": agr["top_shap"],
})
st.table(tbl.set_index("rank"))
if agr["shared"]:
    st.table(pd.DataFrame([{
        "feature": f, "LIME weight": f"{lime_r['weights'][f]:+.5f}", "SHAP value": f"{shap_r['values'][f]:+.5f}",
        "same direction": "✅" if agr["direction_by_feature"][f] else "❌"} for f in agr["shared"]]).set_index("feature"))
else:
    st.warning("LIME and SHAP share none of their top-3 features for this application.")

# ----------------------------------------------------------------------------- 5. plain language
st.header("5 · What does this mean?")
st.markdown(plain_language(x, shap_r, lime_r, agr, meta))
with st.expander("Limitations of these explanations", expanded=True):
    st.markdown(LIMITATIONS)

with st.expander("All features: raw value, LIME and SHAP"):
    st.dataframe(pd.DataFrame({
        "value": raw.iloc[0][FEATURES].astype(str).values,
        "LIME rule": [lime_r["rules"].get(f, "") for f in FEATURES],
        "LIME weight": lime_r["weights"].values,
        "SHAP value": shap_r["values"].values,
    }, index=FEATURES).sort_values("SHAP value", key=np.abs, ascending=False), width="stretch")
