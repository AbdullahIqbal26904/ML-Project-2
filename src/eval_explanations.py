"""Evaluate the LIME + SHAP explanation pipeline on held-out test observations.

Outputs (in experiments/):
  explanation_eval.csv          one row per observation (random 50; the first 30 are "the 30")
  explanation_eval_fraud10.csv  supplementary: 10 random test frauds
  explanation_summary.csv       mean / median / std / min / max per metric, per sample set
  explanation_cases.json        the three representative cases (+ why they were picked)
  explanation_cases_detail.csv  full LIME vs SHAP attributions for those cases
  seed_stability.csv            LIME on one observation with seeds 0-4 (+ sample-size sensitivity)
  seed_stability_summary.json
  figures/*.png

Run:  python -m src.eval_explanations
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.explain import Explainers, agreement
from src.model_io import FraudModel
from src.preprocess import ARTIFACTS_DIR, ROOT, encode, load_metadata

OUT = ROOT / "experiments"
FIG = OUT / "figures"
LIME_SEED = 42
NUM_SAMPLES = 5000
STABILITY_SEEDS = [0, 1, 2, 3, 4]
METRICS = ["lime_r2", "lime_abs_gap", "shap_abs_error", "top3_agreement", "direction_agreement",
           "spearman_abs_importance"]


def explain_rows(raw: pd.DataFrame, meta: dict, model: FraudModel, ex: Explainers) -> tuple[pd.DataFrame, dict]:
    X = encode(raw, meta)
    rows, details = [], {}
    for i in range(len(X)):
        x = X.iloc[[i]]
        lime_r = ex.lime_explain(x, seed=LIME_SEED, num_samples=NUM_SAMPLES)
        shap_r = ex.shap_explain(x)
        agr = agreement(lime_r["weights"], shap_r["values"], k=3)
        rows.append({
            "obs": i,
            "test_row": int(raw["test_row"].iloc[i]) if "test_row" in raw else i,
            "fraud_label": int(raw[meta["target"]].iloc[i]),
            "model_proba": shap_r["model_pred"],
            "flagged": int(shap_r["model_pred"] >= model.threshold),
            "lime_r2": lime_r["r2"],
            "lime_local_pred": lime_r["local_pred"],
            "lime_abs_gap": lime_r["abs_gap"],
            "shap_base_value": shap_r["base_value"],
            "shap_reconstructed": shap_r["reconstructed"],
            "shap_abs_error": shap_r["abs_error"],
            "top3_lime": ", ".join(agr["top_lime"]),
            "top3_shap": ", ".join(agr["top_shap"]),
            "shared_top3": ", ".join(agr["shared"]),
            "top3_agreement": agr["topk_agreement"],
            "direction_agreement": agr["direction_agreement"],
            "spearman_abs_importance": agr["spearman_abs_importance"],
        })
        details[i] = (lime_r, shap_r, agr)
        print(f"  obs {i:2d}  p={shap_r['model_pred']:.4f}  R2={lime_r['r2']:.3f}  "
              f"top3={agr['topk_agreement']:.2f}  shap_err={shap_r['abs_error']:.1e}")
    return pd.DataFrame(rows), details


def summarise(df: pd.DataFrame, name: str) -> pd.DataFrame:
    s = df[METRICS].agg(["mean", "median", "std", "min", "max"]).T
    s.insert(0, "n", df[METRICS].notna().sum().values)
    s.insert(0, "sample", name)
    return s.reset_index().rename(columns={"index": "metric"})


def pick_cases(df: pd.DataFrame) -> dict:
    """Pick the three representative cases required by the brief, avoiding duplicates."""
    used, cases = set(), {}
    c1 = df.sort_values(["top3_agreement", "direction_agreement", "lime_r2"], ascending=False).iloc[0]
    cases["high_fidelity_strong_agreement"] = int(c1.obs); used.add(int(c1.obs))
    c2 = df[~df.obs.isin(used)].sort_values("lime_r2").iloc[0]
    cases["low_lime_fidelity"] = int(c2.obs); used.add(int(c2.obs))
    c3 = df[~df.obs.isin(used)].sort_values(["top3_agreement", "spearman_abs_importance"]).iloc[0]
    cases["substantial_disagreement"] = int(c3.obs)
    return cases


def plot_case(name: str, i: int, raw_row: pd.Series, lime_r: dict, shap_r: dict, agr: dict, k: int = 10):
    feats = list(dict.fromkeys(agr["top_shap"] + agr["top_lime"] +
                               list(shap_r["values"].abs().sort_values(ascending=False).index)))[:k]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, series, title in ((axes[0], lime_r["weights"], f"LIME weights (R²={lime_r['r2']:.2f})"),
                              (axes[1], shap_r["values"], f"SHAP values (|err|={shap_r['abs_error']:.1e})")):
        vals = series[feats][::-1]
        ax.barh(vals.index, vals.values, color=["#c0392b" if v > 0 else "#2e86c1" for v in vals.values])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title)
    fig.suptitle(f"{name}: obs {i} | P(fraud)={shap_r['model_pred']:.4f} | label={int(raw_row['fraud_bool'])} | "
                 f"top-3 agreement={agr['topk_agreement']:.2f}")
    plt.tight_layout()
    plt.savefig(FIG / f"case_{name}.png", dpi=130)
    plt.close(fig)


def seed_stability(x: pd.DataFrame, ex: Explainers, seeds=STABILITY_SEEDS, k: int = 5) -> tuple[pd.DataFrame, dict]:
    rows, tops, weights = [], {}, {}
    for n_s in (1000, NUM_SAMPLES, 10000):
        for s in seeds:
            r = ex.lime_explain(x, seed=s, num_samples=n_s)
            top = list(r["weights"].abs().sort_values(ascending=False).index[:k])
            rows.append({"num_samples": n_s, "seed": s, "lime_r2": r["r2"], "local_pred": r["local_pred"],
                         "model_pred": r["model_pred"], **{f"top{j + 1}": f for j, f in enumerate(top)}})
            tops[(n_s, s)], weights[(n_s, s)] = top, r["weights"]
    df = pd.DataFrame(rows)

    summary = {}
    for n_s in sorted({n for n, _ in tops}):
        t = [set(tops[(n_s, s)]) for s in seeds]
        jacc = [len(a & b) / len(a | b) for a, b in itertools.combinations(t, 2)]
        W = pd.DataFrame({s: weights[(n_s, s)] for s in seeds})
        top_union = sorted(set().union(*t))
        sign_consistency = {f: float(max((W.loc[f] > 0).mean(), (W.loc[f] < 0).mean())) for f in top_union}
        summary[str(n_s)] = {
            "mean_pairwise_jaccard_top5": float(np.mean(jacc)),
            "features_in_all_top5": sorted(set.intersection(*t)),
            "features_in_any_top5": top_union,
            "top1_per_seed": [tops[(n_s, s)][0] for s in seeds],
            "sign_consistency": sign_consistency,
            "weight_mean": W.loc[top_union].mean(axis=1).round(6).to_dict(),
            "weight_std": W.loc[top_union].std(axis=1).round(6).to_dict(),
            "r2_mean": float(df[df.num_samples == n_s].lime_r2.mean()),
            "r2_std": float(df[df.num_samples == n_s].lime_r2.std()),
        }
    # plot weights across seeds (main setting)
    W = pd.DataFrame({f"seed {s}": weights[(NUM_SAMPLES, s)] for s in seeds})
    feats = summary[str(NUM_SAMPLES)]["features_in_any_top5"]
    W.loc[feats].plot.barh(figsize=(9, 0.5 * len(feats) + 2))
    plt.axvline(0, color="black", lw=0.8)
    plt.title(f"LIME weights for the same observation across 5 seeds ({NUM_SAMPLES} samples)")
    plt.tight_layout()
    plt.savefig(FIG / "seed_stability_weights.png", dpi=130)
    plt.close()
    return df, summary


def main(art_dir: Path = ARTIFACTS_DIR):
    FIG.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(art_dir)
    model = FraudModel(meta, art_dir)
    ex = Explainers(model, art_dir)

    sample = pd.read_parquet(Path(art_dir) / "eval_sample_50.parquet")
    print(f"Evaluating {len(sample)} random test observations ({int(sample[meta['target']].sum())} frauds)")
    ev, details = explain_rows(sample, meta, model, ex)
    # sanity: model probability must match the notebook's stored test prediction
    if "model_proba" in sample:
        drift = float(np.max(np.abs(ev.model_proba.values - sample.model_proba.values)))
        print(f"Max |local - Kaggle| prediction difference: {drift:.2e}")
        assert drift < 1e-5, "Local model does not reproduce the Kaggle predictions!"
    ev.to_csv(OUT / "explanation_eval.csv", index=False)

    summaries = [summarise(ev.iloc[:30], "random_30"), summarise(ev, "random_50")]
    fraud_path = Path(art_dir) / "eval_fraud_extra_10.parquet"
    if fraud_path.exists():
        print("Supplementary: 10 random test frauds")
        evf, _ = explain_rows(pd.read_parquet(fraud_path), meta, model, ex)
        evf.to_csv(OUT / "explanation_eval_fraud10.csv", index=False)
        summaries.append(summarise(evf, "fraud_10_supplementary"))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(OUT / "explanation_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    # distributions
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    for ax, m in zip(axes, ["lime_r2", "shap_abs_error", "top3_agreement", "direction_agreement"]):
        ax.hist(ev[m].dropna(), bins=12, color="#4c72b0")
        ax.set_title(f"{m} (n={ev[m].notna().sum()})")
    plt.tight_layout()
    plt.savefig(FIG / "explanation_metric_distributions.png", dpi=130)
    plt.close(fig)

    # representative cases
    cases = pick_cases(ev)
    case_out, detail_rows = {}, []
    for name, i in cases.items():
        lime_r, shap_r, agr = details[i]
        plot_case(name, i, sample.iloc[i], lime_r, shap_r, agr)
        case_out[name] = {**ev.iloc[i].to_dict(),
                          "direction_by_feature": agr["direction_by_feature"],
                          "lime_rules_top5": {f: lime_r["rules"][f] for f in agr["top_lime"][:5] if f in lime_r["rules"]}}
        for f in meta["feature_order"]:
            detail_rows.append({"case": name, "obs": i, "feature": f, "raw_value": sample.iloc[i][f],
                                "lime_weight": lime_r["weights"][f], "lime_rule": lime_r["rules"].get(f, ""),
                                "shap_value": shap_r["values"][f]})
    with open(OUT / "explanation_cases.json", "w") as fh:
        json.dump(case_out, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.DataFrame(detail_rows).to_csv(OUT / "explanation_cases_detail.csv", index=False)
    print("Cases:", cases)

    # seed stability on the highest-risk observation of the random sample (most signal to explain)
    stab_obs = int(ev.sort_values("model_proba", ascending=False).iloc[0].obs)
    print(f"Seed stability on obs {stab_obs} (P(fraud)={ev.iloc[stab_obs].model_proba:.4f})")
    stab_df, stab_summary = seed_stability(encode(sample.iloc[[stab_obs]], meta), ex)
    stab_df.insert(0, "obs", stab_obs)
    stab_df.to_csv(OUT / "seed_stability.csv", index=False)
    with open(OUT / "seed_stability_summary.json", "w") as fh:
        json.dump({"obs": stab_obs, **stab_summary}, fh, indent=2)
    print(json.dumps(stab_summary[str(NUM_SAMPLES)], indent=2)[:1500])


if __name__ == "__main__":
    main()
