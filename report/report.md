# Building and Deploying an Explainable ML Application: Bank-Account Fraud Detection

**Course:** Machine Learning (Masters in AI). Project 2\
**Author:** Abdullah Iqbal (26904), individual submission\
**Deployed app:** <https://fraud.189-31-47-124.sslip.io> · **GitHub:** <https://github.com/AbdullahIqbal26904/ML-Project-2>

---

## 1. Modeling workflow

### 1.1 Problem description
When a customer applies online for a new bank account, the bank must decide in real time whether the application is
genuine or fraudulent (e.g. identity theft, or accounts opened for money laundering). A missed fraud is costly. A genuine
customer who is wrongly blocked is lost revenue and a bad experience. An investigator reviewing a flagged application also
needs to know **why** it was flagged, so explanations are practically meaningful. We frame the task as **binary
classification** of `fraud_bool`, and evaluate it at an operating point that flags at most ~5% of genuine applications.

### 1.2 Dataset
We use the **Bank Account Fraud (BAF)** dataset suite from Feedzai (Jesus et al., NeurIPS 2022): a realistic,
privacy-preserving synthetic replica of a real bank-account-opening dataset. We use its `Base.csv` variant.

| Property | Value |
|---|---|
| Applications | 1,000,000 over 8 months (`month` 0–7) |
| Target | `fraud_bool`: **11,029 frauds (1.10%)**, about 1 in 90 applications |
| Input features | **29** (after dropping `device_fraud_count`, which is constant, and `month`): 18 numeric, 6 binary, 5 categorical (2–7 levels each) |
| Data quality | No NaN cells and no duplicate rows. Missing values are *encoded*: `-1` in five month/count columns, negative values in `intended_balcon_amount` |

**Exploratory analysis** (notebook `02_eda`, training months only, figures in `experiments/figures/eda_*`):

* **Imbalance and drift.** The fraud rate is 1.00% in the training months, 1.18% in month 5 and 1.34%/1.47% in months
  6/7 (`eda_month_fraud_rate.png`). Always predicting "legit" would be 99% accurate, so accuracy is not a usable metric.
  The upward drift motivates a **temporal** split.
* **Missingness is informative** (Figure 1):

| Feature | Missing (train) | Fraud rate if missing | if present | Ratio |
|---|---|---|---|---|
| `intended_balcon_amount` | 73.1% | 1.19% | 0.48% | 2.5× |
| `prev_address_months_count` | 69.6% | 1.31% | 0.28% | 4.7× |
| `bank_months_count` | 25.5% | 1.48% | 0.83% | 1.8× |
| `current_address_months_count` | 0.4% | 0.28% | 1.00% | 0.3× |

![Fraud rate when a field is missing vs present](../experiments/figures/eda_missing_fraud_rate.png)

*Figure 1. Training-month fraud rate when each field is missing (red) vs present (blue). For three of the four main fields, a missing value is a fraud signal in itself.*

* **Strong categorical effects** (Figure 2): `housing_status = BA` (3.4% fraud, 16% of applications),
  `device_os = windows` (2.3%), `employment_status = CC` (2.3%), `foreign_request = 1` (1.9%) and `keep_alive_session = 0` (1.6%)
  are well above the 1.0% training average. The fraud rate also rises steadily with `customer_age`, from 0.3% (age 10s) to
  1.9% (50s) and 7.8% (90s). Age ≥ 50 is a sensitive group, see §2.5.

![Fraud rate by category](../experiments/figures/eda_categorical_fraud_rate.png)

*Figure 2. Fraud rate per category of each categorical and binary feature, and per customer_age decade (training months; dashed line = overall rate 1.0%).*
* **Linear associations are weak:** the largest |Pearson r| with the target is only 0.066 (`credit_risk_score`), then
  `proposed_credit_limit` (0.063) and `customer_age` (0.063). This hints at non-linear and interaction effects, where tree
  ensembles should beat a linear model.
* **Correlated features:** `credit_risk_score ~ proposed_credit_limit` (r = 0.62), `customer_age ~
  date_of_birth_distinct_emails_4w` (−0.45), and the `velocity_*` features (0.24–0.36). Correlated features can split or swap
  attribution credit, which matters when comparing LIME and SHAP.

### 1.3 Preprocessing and leakage control
The pipeline is `01_data_preprocessing` (local) → `02_eda` (local) → `03_model_training_kaggle` (Kaggle GPU) → `04_explanations` (local).

* **Temporal split** (as in the BAF paper): train = months 0–4 (675,666 rows, 6,740 frauds), validation = month 5 (119,323;
  1,411), test = months 6–7 (205,011; 2,878). Validation is used for tuning, early stopping, model selection and the decision
  threshold. The test set was scored **once**, after all choices were fixed.
* **Tree models:** each categorical becomes an integer code, using a mapping learned on the training months (no unseen categories
  in validation or test). The dataset's missing codes are kept as values: a tree isolates them in one split, missingness is predictive
  (§1.2), and LIME cannot sample NaN. As a result, **each model column is exactly one original feature**, so LIME and SHAP attributions
  map back to the raw inputs with no aggregation.
* **Logistic regression:** missing codes → NaN, then median imputation with missing-indicator columns, standardisation and one-hot
  encoding, all inside an sklearn `Pipeline` fitted on the training months only.
* **Specification file:** notebook 01 stores everything learned from data (feature types, category mappings, input ranges for app
  validation) in `preprocessing.json`, computed on the training months only. Training, the app and the evaluation all read this one file.
* **Leakage checks:** no statistic is computed on validation or test data; `month` is not a feature; no resampling was done; the
  threshold comes from validation; the SHAP background and LIME training statistics are sampled from the training months.
  Month 5 is used for early stopping as well as model selection, so validation scores are slightly optimistic. That is why the
  final numbers are reported on months 6–7, which no modelling decision touched.

### 1.4 Models and hyperparameter search
| Model | Role | Search (selection metric: validation PR-AUC) |
|---|---|---|
| Logistic Regression | interpretable baseline | grid C ∈ {0.01, 0.1, 1, 10} × class_weight ∈ {none, balanced}: 8 fits |
| LightGBM (CPU) | black box | Optuna TPE, **27 trials** (15-min cap): learning rate, leaves, min child samples, row/column subsampling, L1/L2, `scale_pos_weight`; ≤2,000 rounds, early stopping 100 |
| XGBoost (T4 GPU) | black box | Optuna TPE, **40 trials**: learning rate, depth, min child weight, row/column subsampling, gamma, L1/L2, `scale_pos_weight`; same early stopping |
| Random Forest | black box (extra) | 300 trees, min_samples_leaf ∈ {20, 100}, on a 200k-row training subsample |

**Metrics.** We use PR-AUC (average precision) for selection because it focuses on the rare positive class. We also report
ROC-AUC and **recall at 5% FPR**, the BAF paper's operating metric. The decision threshold for each model is the score at which
its **validation** FPR equals 5%. All trials are logged in `artifacts/experiments/trials_*.csv`.

**Tuning findings.** Validation PR-AUC ranged from 0.144 to 0.198 across LightGBM trials, and from 0.155 to 0.198 across XGBoost
trials, so tuning mattered. Both best configurations prefer **strong regularisation and small trees** (XGBoost: `max_depth` 3,
`reg_alpha` 4.6, learning rate 0.038, 1,142 trees; LightGBM: 24 leaves, `reg_alpha` 7.7, learning rate 0.021), plus
column subsampling of about 0.5. With ~7k positive examples, complex trees overfit. Both chose **almost no class re-weighting**
(`scale_pos_weight` ≈ 1.2–1.3). That is helpful: the predicted probabilities stay close to calibrated, which makes them more
meaningful to explain. For logistic regression, `class_weight=balanced` slightly *lowered* PR-AUC (0.155 vs 0.158), and C barely
mattered. Best: C = 0.1, unweighted.

### 1.5 Results
**Validation (month 5).** Used for selection.

| Model | PR-AUC | ROC-AUC | Recall @ 5% FPR |
|---|---|---|---|
| **XGBoost** | **0.1981** | **0.8994** | **0.560** |
| LightGBM | 0.1981 | 0.8989 | 0.544 |
| Logistic Regression | 0.1583 | 0.8834 | 0.507 |
| Random Forest | 0.1504 | 0.8775 | 0.505 |

**Held-out test (months 6–7).** Scored once.

| Model | PR-AUC | ROC-AUC | Recall @ 5% FPR | Threshold (from val.) | Precision | Recall | FPR |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.2005 | 0.8954 | 0.556 | 0.0354 | 0.120 | 0.592 | 6.2% |
| **XGBoost (final)** | **0.2004** | **0.8960** | **0.553** | **0.0395** | **0.121** | **0.593** | **6.1%** |
| Logistic Regression | 0.1631 | 0.8816 | 0.508 | 0.0286 | 0.129 | 0.500 | 4.8% |
| Random Forest | 0.1551 | 0.8764 | 0.499 | 0.2461 | 0.122 | 0.508 | 5.2% |

![Precision-recall and ROC curves on the test months](../artifacts/figures/test_pr_roc_curves.png)

*Figure 3. Precision-recall (left) and ROC (right) curves of the four models on the held-out test months 6–7. The dashed line marks the 5% FPR operating point. XGBoost and LightGBM overlap almost everywhere; the gap to logistic regression is largest at high precision (low recall).*

**Final model: XGBoost.** It had the highest validation PR-AUC (a virtual tie with LightGBM, 0.19812 vs 0.19809) and better
validation recall at 5% FPR (0.560 vs 0.544). XGBoost and LightGBM are statistically indistinguishable on test. Our test recall
of **55.3% at 5% FPR** is in line with the ~50–55% Feedzai report for GBDT models on BAF. At the validation threshold, the model
catches 1,707 of 2,878 test frauds (TP 1,707, FP 12,395, FN 1,171, TN 189,738). The test FPR is **6.1%, above the 5% target**:
genuine applications in months 6–7 score somewhat higher than in month 5. This is a concrete sign of temporal drift, and in
production the threshold would need periodic recalibration.

**Global importance** (gain, Figure 4): `housing_status` (18.9%), `device_os` (11.5%),
`name_email_similarity` (5.3%), `credit_risk_score` (5.0%), `current_address_months_count`, `phone_home_valid`,
`has_other_cards` and `keep_alive_session` (4–5% each). This matches the EDA.

![XGBoost gain importance](../artifacts/figures/final_model_gain_importance.png)

*Figure 4. Global feature importance of the final XGBoost model (share of total gain).*

### 1.6 Accuracy vs. interpretability trade-off
At the same false-positive budget (5% of genuine applicants sent to review), XGBoost catches **775.6 frauds per 100,000
applications vs 713.1 for logistic regression: +62 frauds (+8.8%)**. PR-AUC improves by 23% relative (0.200 vs 0.163), while
ROC-AUC rises only 0.015. The gain is concentrated in the high-score region that matters operationally.

Is it worth losing built-in interpretability? In this application we argue **yes, conditionally**. Each extra fraud caught
is a direct monetary loss avoided, the review workload is the same, and at bank scale 62 per 100k applications adds up quickly.
The logistic model's global coefficients are easy to communicate, but its PR-AUC shows it misses the non-linear structure
(category-specific risks, missingness × other signals) that the trees exploit. The condition is that the black box's decisions can
still be explained reliably at the level of a single application. Section 2 shows that SHAP gives exact (additive) explanations
of this model, while LIME is much less reliable. So the trade-off is acceptable *with SHAP as the primary explanation tool*.
It would be harder to justify if only LIME-style approximations were available, or in a setting where regulation requires an
inherently interpretable model. Since XGBoost and LightGBM perform equally, the gain comes from tree ensembles in general,
not from one particular library.

---

## 2. Explainability findings

### 2.1 Implementation
* **Same model output:** both methods explain the deployed XGBoost booster's **P(fraud), on the probability scale**. The app
  states this scale next to every number.
* **SHAP:** `TreeExplainer` with `feature_perturbation="interventional"`, an `Independent` masker over 200 random training
  applications, and `model_output="probability"`. The SHAP baseline (expected value) is the mean predicted probability on this
  background, **1.04%**. By construction, `baseline + Σ SHAP = prediction`. (We noticed SHAP silently sub-sampled the background
  to 100 rows by default, and fixed this with an explicit masker.)
* **LIME:** `LimeTabularExplainer` fitted on 10,000 training rows; quartile discretisation of continuous features; binary and
  categorical features declared categorical; 5,000 perturbation samples; seed 42; classification mode, class "fraud".
  Fidelity = the weighted R² (`score`) of the local ridge surrogate. We also report the surrogate's prediction at x vs the black box's.
* **Agreement:** rank features by |attribution|; top-3 agreement = |top-3 LIME ∩ top-3 SHAP| / 3. Directional agreement = share of
  the shared top-3 features whose LIME weight and SHAP value have the same sign. With discretisation, a LIME weight is the effect of
  *the instance's own bin or category*, so its sign is directly comparable with SHAP's. As an extra, we report the Spearman
  correlation of absolute importances over all 29 features.
* The app and the evaluation use the same module (`src/explain.py`). Before computing anything, the evaluation checks that the
  local model reproduces the Kaggle predictions exactly (max difference 0.0).

### 2.2 Results on held-out test observations
Observations were drawn at random from the test months with seed 42. "Random 30" are the first 30 of the "random 50".

| Metric | Random 30: mean | median | Random 50: mean | median | std | min | max |
|---|---|---|---|---|---|---|---|
| LIME fidelity R² | 0.226 | 0.211 | 0.229 | 0.218 | 0.041 | 0.167 | 0.325 |
| \|black box − LIME surrogate\| at x | 0.036 | 0.010 | 0.027 | 0.010 | 0.102 | 0.0001 | 0.730 |
| SHAP \|reconstruction error\| | < 1e-8 | < 1e-8 | < 1e-8 | < 1e-8 | – | – | – |
| Top-3 feature agreement | 0.356 | 0.333 | 0.333 | 0.333 | 0.223 | 0 | 0.667 |
| Directional agreement (shared features) | 1.000 (n=25) | 1.000 | 1.000 (n=39) | 1.000 | 0 | 1 | 1 |
| Spearman \|importance\| (extra) | 0.406 | 0.419 | 0.413 | 0.427 | 0.097 | 0.170 | 0.665 |

Supplementary set of 10 random test **frauds** (because a random sample of 50 contains only **1** fraud at 1.4% prevalence):
LIME R² mean 0.277, top-3 agreement mean 0.467 (one case reaching 1.0), Spearman 0.525, directional agreement 1.0 (n=9), SHAP error < 1e-8.
(`experiments/explanation_summary.csv`; distributions in Figure 5)

![Distributions of the explanation metrics](../experiments/figures/explanation_metric_distributions.png)

*Figure 5. Distributions over the 50 random test observations of LIME fidelity R², SHAP absolute reconstruction error (scale 1e-8), top-3 agreement, and directional agreement (39 observations with at least one shared top-3 feature).*

**Interpretation.**
1. **SHAP is exact for this model.** The reconstruction error is at floating-point level for every observation, because TreeSHAP
   computes exact Shapley values of the tree ensemble with respect to the background.
2. **LIME's local fidelity is low.** R² is between 0.17 and 0.33: a linear model on binarised features explains only ~20–30% of the
   variance of the black box in LIME's perturbation neighbourhood. Fidelity is higher for riskier applications (Spearman ρ = 0.43
   between R² and P(fraud); mean R² 0.28 on the fraud set). For near-zero predictions, the neighbourhood is mostly flat, with a few
   perturbations landing in high-risk regions, which a linear surrogate cannot fit.
3. **Agreement on *which* features matter is modest, but agreement on *direction* is perfect.** Typically one of the three top
   features is shared (28/50 cases at 1/3, 11 at 2/3, 11 at 0). Whenever a feature is in both top-3 lists, both methods agree on
   whether it pushes towards or away from fraud (100%, 39/39 cases). Ranking disagreements are therefore mostly about *ordering among
   small effects*, not contradictions.
4. **The average surrogate gap hides a failure on the riskiest case.** The median gap is 0.010, but for the one true fraud in the
   sample (P(fraud) = 0.818), the LIME surrogate predicts only ~0.09 (gap 0.73). LIME's neighbourhood around an extreme point is
   dominated by low-risk perturbations, so the linear fit is pulled towards the average. This is exactly the kind of application an
   investigator would look at, so LIME's *magnitudes* should not be trusted there.

### 2.3 Representative cases
(`experiments/explanation_cases.json`, `explanation_cases_detail.csv`; Figures 6–8 plot, for each case, LIME weights (left) and SHAP values (right) for the same ten features: SHAP's top 3 and LIME's top 3 first, then the next-largest |SHAP| values)

**Case 1: High LIME fidelity with strong agreement (obs 39; genuine; P(fraud) = 9.8%, flagged).**
R² = 0.325 (the highest of the 50), surrogate 0.054 vs model 0.098. LIME top-3: `housing_status=BA`, `foreign_request=0`,
`device_os=windows`. SHAP top-3: `credit_risk_score`, `device_os`, `housing_status`. **Top-3 agreement 2/3, both shared features
pushing towards fraud.** *Why they agree:* the prediction is driven by two strong, roughly additive categorical effects. Housing
status BA (3.4% base fraud rate) and a Windows device (2.3%) are the model's two most important features overall. LIME represents
categoricals exactly (same category vs. other), so its features coincide with the splits the trees use. The remaining difference
(`credit_risk_score` in SHAP vs `foreign_request` in LIME) concerns a continuous feature, which LIME coarsens to a quartile bin.
This case is also a **false positive**, and the explanation makes clear *why* the model flagged it.

![Case 1 LIME weights and SHAP values](../experiments/figures/case_high_fidelity_strong_agreement.png)

*Figure 6. Case 1 (obs 39): high LIME fidelity, top-3 agreement 2/3. Red = towards fraud, blue = towards legitimate.*

**Case 2: Low LIME fidelity (obs 1; genuine; P(fraud) = 0.09%).**
R² = 0.167 (the lowest), and the surrogate even predicts a negative probability (−0.006). LIME top-3: `has_other_cards=0`,
`device_distinct_emails_8w ≤ 1`, `keep_alive_session=1`. SHAP top-3: `prev_address_months_count` (31 months, i.e. *present*),
`housing_status=BB`, `current_address_months_count`. **Top-3 agreement 0.** *Why:* (i) the prediction is ~10× below the baseline,
and every attribution is tiny (|SHAP| ≤ 0.003), so rankings are decided by differences of a few thousandths and are fragile;
(ii) LIME's neighbourhood is generated by sampling every feature independently from the training marginals. Most samples stay near
0, but some land in high-risk combinations (e.g. housing BA + Windows), which creates a strongly non-linear response that a linear
model fits poorly; (iii) LIME's linear model can extrapolate below 0, as seen here. Despite the different top-3, the detailed table
shows that LIME and SHAP give the **same sign** for the five largest SHAP features (all negative). Both say "this application looks
safer than average because of its stable address history and housing status", but they rank the evidence differently.

![Case 2 LIME weights and SHAP values](../experiments/figures/case_low_lime_fidelity.png)

*Figure 7. Case 2 (obs 1): lowest LIME fidelity (R² = 0.17), top-3 agreement 0. Note the small scale of all attributions.*

**Case 3: Substantial disagreement (obs 29; genuine; P(fraud) = 0.83%).**
Here the surrogate's prediction at x is almost perfect (0.0082 vs 0.0083) and R² is a typical 0.21, yet the top-3 sets are
**disjoint**: LIME ranks `source=INTERNET`, `has_other_cards=0` and `phone_home_valid=0` highest, while SHAP ranks `device_os=linux`,
`date_of_birth_distinct_emails_4w` and `housing_status=BB` highest (Spearman 0.25, among the three lowest in the sample). *Why:*
(i) **the methods answer different questions.** SHAP measures each feature's contribution relative to the 200-application
background, while LIME measures the effect of the instance's value against perturbations weighted by proximity. A good fit *at x*
does not imply that the methods rank features the same way. (ii) **Very common values are poorly identified by LIME.**
`source=INTERNET` holds for 99.3% of applications, so LIME rarely perturbs it. The few perturbed samples make its coefficient noisy, and
here it is LIME's *largest* weight (−0.0097). SHAP assigns it **exactly 0**: with an interventional background in which (almost) every row
has the same value, replacing the feature changes nothing. This is a clear example of the two methods' different reference points. (iii) **Correlated features
share credit:** `date_of_birth_distinct_emails_4w` is correlated with `customer_age` (r = −0.45), and LIME's independent sampling
breaks that dependence. (iv) As in Case 2, the attributions are all small (|SHAP| < 0.005), so small differences reorder the
ranking. Again, the features that both methods weight noticeably (`device_os`, `housing_status`, `phone_home_valid`,
`date_of_birth_distinct_emails_4w`) have the **same signs**.

![Case 3 LIME weights and SHAP values](../experiments/figures/case_substantial_disagreement.png)

*Figure 8. Case 3 (obs 29): disjoint top-3 sets despite an accurate surrogate prediction at x.*

### 2.4 LIME seed stability
We explained the riskiest application of the random sample (obs 28, a true fraud, P(fraud) = 0.818) with seeds 0–4. We also
repeated this with 1,000 and 10,000 samples (`experiments/seed_stability*.csv|json`, Figure 9).

| Samples | Mean pairwise Jaccard (top-5) | In every top-5 | Top-1 in all seeds | R² (mean ± sd) |
|---|---|---|---|---|
| 1,000 | 0.57 | `housing_status`, `device_os`, `income` | `housing_status` (5/5) | 0.295 ± 0.011 |
| **5,000** (app default) | **0.61** | `housing_status`, `device_os`, `income` | `housing_status` (5/5) | 0.328 ± 0.007 |
| 10,000 | 0.73 | + `has_other_cards` | `housing_status` (5/5) | 0.337 ± 0.011 |

With 5,000 samples, the top-3 is `housing_status, device_os, income` for 4 of 5 seeds (seed 2 swaps `income` and
`device_distinct_emails_8w`). Ranks 4–5 rotate among `has_other_cards`, `device_distinct_emails_8w`, `name_email_similarity`,
`phone_home_valid` and `foreign_request`. **Signs were 100% consistent** for every feature that appeared in any top-5. Weight standard
deviations (≤ 0.003) are small compared with the leading weights (0.013–0.020), but similar in size to the *differences* between the
weights at ranks 4–8. **Conclusion:** the dominant drivers and their directions are stable, but the tail of the ranking is
seed-dependent. More samples help (Jaccard 0.57 → 0.73) without removing the instability. In the app, users can change the seed and
sample size to see this for themselves.

![LIME weights across five seeds](../experiments/figures/seed_stability_weights.png)

*Figure 9. LIME weights for the same application (obs 28, a true fraud) with seeds 0–4 at 5,000 samples. The leading features and all signs are stable; the smaller weights move enough to reorder ranks 4–8.*

### 2.5 Overall assessment and fairness note
* For this tree model, **SHAP is the more trustworthy explanation**: it is exact, deterministic and consistent with the global
  importances. **LIME is useful as a model-agnostic cross-check of directions**, but its magnitudes and rankings should be read with
  its R² in mind.
* `customer_age` appears among the drivers of some predictions, and fraud rates rise strongly with age in this data. Age is a protected
  attribute. If it were used in practice, decisions influenced by it should be reviewed by a human and monitored for disparate false-positive
  rates across age groups (< 50 vs ≥ 50), the fairness criterion the BAF paper proposes.

---

## 3. Application and deployment

### 3.1 Interface
A single Streamlit page (`app/streamlit_app.py`), shown in Figures 10 and 11:
* **Sidebar:** a model card (test PR-AUC, recall at 5% FPR, threshold and the rule behind it); "random fraud / random legit" buttons that
  load real held-out test applications; LIME seed and sample-size controls.
* **Input form:** all 29 features in 5 tabs (Applicant, Contact & address, Application, Device & session, Activity aggregates). Each field
  has a plain-language tooltip and its training range. Fields that can be missing have an "unknown / not provided" toggle, encoded as `-1`
  like the original data. Dropdowns for categoricals, checkboxes for binary features.
* **Validation:** before scoring, the app rejects values outside the training range, non-whole numbers for count features, unknown
  categories and empty fields, each with an explicit message (e.g. *"'customer_age' must be a whole number (got 35.5)"*).
* **Output:** (1) P(fraud), P(legit), the decision at the threshold, and the SHAP baseline for context; (2) a LIME bar chart (with the rule
  for each feature) and a SHAP waterfall, side by side, coloured by direction; (3) LIME diagnostics (weighted R², black-box vs surrogate
  prediction, gap, intercept) and SHAP diagnostics (baseline, sum, reconstruction, model output, absolute error, **scale = probability**);
  (4) top-3 agreement, directional agreement with a table of the shared features, and rank correlation; (5) a generated plain-language
  summary and a limitations box, plus a full attribution table.

![App: input form, prediction and local explanations](figures/app_input_prediction_explanations.png)

*Figure 10. The app after loading a random held-out fraud (sidebar "Random fraud") and pressing "Score and explain": model card and controls (left), input form, prediction with decision, and the LIME bar chart and SHAP waterfall side by side.*

![App: diagnostics, agreement and plain-language summary](figures/app_diagnostics_agreement_summary.png)

*Figure 11. Lower part of the same page: LIME and SHAP diagnostics (with the output scale stated), LIME–SHAP agreement, and the plain-language summary with its limitations.*

### 3.2 Architecture and MLOps
```
data/Base.csv ─► 01 preprocessing (local) ─► data/processed/{train,val,test}.parquet + preprocessing.json
                                            │                    └─► 02 EDA (local)
                                            ▼  (uploaded as a private Kaggle dataset)
                              03 training notebook (Kaggle, T4 GPU)
                                            ▼
artifacts/  model_xgb.json · metadata.json · shap_background.parquet · lime_train.parquet · app_examples.parquet ·
            eval samples · versions.json · experiments/ (trial logs, comparisons) · figures/
            │                                   └─► 04 explanation evaluation (local) ─► experiments/
            ▼  committed to GitHub
VPS: Caddy (HTTPS) ─► Docker ─ app/streamlit_app.py ─ st.cache_resource (load once) ─ src/{preprocess, model_io, explain}.py
```
* **No retraining at inference.** The app only loads the saved booster and builds the explainers from saved data, once per process
  (`st.cache_resource`). It never reads the dataset. A request takes about a second (SHAP plus 5,000 LIME samples).
* **One source of truth.** Preprocessing rules come from `preprocessing.json`/`metadata.json`, and `src/explain.py` is shared by the app
  and the evaluation, so the reported numbers are what the app shows.
* **Reproducibility and versioning.** Fixed seeds (42), a recorded split, Optuna trial logs for every experiment, the training
  environment's versions in `versions.json` (Kaggle: Python 3.13, XGBoost 3.4.1, scikit-learn 1.6.1), and a pinned `requirements.txt`
  for the app (Python 3.12). The model is stored in XGBoost's **native JSON format**, not only as a pickle, so it loads across library
  versions. The notebook checks that the reloaded file reproduces the in-memory predictions (difference 0), and the local evaluation
  checks that it reproduces the Kaggle test predictions (difference 0).
* **Containerisation:** a `Dockerfile` (python:3.12-slim, pinned requirements, non-root user, HTTP health check on
  `/_stcore/health`) packages only the app, `src/` and `artifacts/` (2.4 MB build context).
* **Hosting:** a Hostinger KVM 2 VPS (Ubuntu, 8 GB RAM) that already serves another project behind that project's own Caddy
  container. `docker-compose.shared.yml` runs our app as one extra container on that project's Docker network, and one site block in the
  existing Caddyfile (`reverse_proxy baf-app:8501`) routes our subdomain to it. Caddy terminates HTTPS with automatically renewed
  Let's Encrypt certificates and proxies Streamlit's WebSockets, and the app's port is not exposed to the internet. The container restarts
  automatically, logs are rotated and memory is limited to 2 GB. For an empty server, `docker-compose.yml` starts the app together with
  its own Caddy instead.
* **Repository:** source, four notebooks, artifacts, experiment records, and a README with step-by-step reproduction. The 200 MB raw and
  processed data are excluded, with download instructions.

### 3.3 Challenges and solutions
* **Training and deployment environments differ** (Kaggle GPU, Python 3.13 vs local and the Docker image, Python 3.12). Pickled sklearn
  objects are version-sensitive. → Native model format, a version log, and prediction-equality checks after reload and on the local machine.
* **Making LIME and SHAP explain the same quantity.** TreeSHAP explains log-odds by default, while LIME explains probabilities.
  → Interventional TreeSHAP with `model_output="probability"`, which gives exact additivity in probability units. We found and fixed
  SHAP's silent sub-sampling of the background (100 instead of 200 rows) with an explicit masker.
* **Mapping explanations to original features.** One-hot encoding would split categoricals across columns.
  → Ordinal encoding for the trees: one column per original feature, so no aggregation is needed.
* **Missing values in LIME.** LIME cannot sample NaN. → Keep the dataset's native `-1` codes, exposed as "unknown" in the UI.
* **Class imbalance.** → PR-AUC for selection, a tuned `scale_pos_weight`, and a 5%-FPR operating threshold instead of 0.5. A random
  50-observation explanation sample contains only one fraud, so we added a supplementary fraud sample.
* **Compute and disk.** 1M rows. → Training on a Kaggle T4 (GPU XGBoost; LightGBM on CPU because its pip build lacks GPU support and gains
  little with 29 features), and Optuna time limits. Local disk space was limited, so only `Base.csv` was kept, and the processed data is
  stored as compressed Parquet.
* **Library deprecations** (Streamlit `use_container_width`) and **pandas 3 vs pandas 2 Parquet compatibility** (Parquet written without
  pandas-specific metadata) were found during local testing.
* **Sharing the server with a live site.** Ports 80/443 were already held by another project's Caddy container, so our own Caddy could
  not start. → An app-only Compose file that joins that project's network, plus one site block in its Caddyfile. Two pitfalls came up:
  (i) Compose registers the service name as a DNS alias on every network the container joins, so a service called `app` would have
  shared a name with the other project's `app` upstream and received part of its traffic. We renamed it to `baf-app`. (ii) Editing the
  bind-mounted Caddyfile with `sed -i` replaces the file, so the running container kept the old configuration until it was restarted.
* **No domain name.** → An sslip.io host name, which resolves to the server's IP address and can still get a Let's Encrypt certificate.
  The deployed app was then checked end to end with a headless browser (load an example, score, explain) over HTTPS.

---

## 4. Links and team notes
* **App:** <https://fraud.189-31-47-124.sslip.io>
* **Repository:** <https://github.com/AbdullahIqbal26904/ML-Project-2>
* **Contributions:** this was an individual project. Abdullah Iqbal (26904) did all of the work: data preparation and EDA, model
  training and tuning, the explanation pipeline and its evaluation, the Streamlit app, deployment, and this report.
* **AI tools declaration:** I used Claude Code (Anthropic) as a coding assistant to help plan the project, draft the notebooks,
  application code and README, and draft this report from my experiment outputs. I ran all experiments, checked every result
  against the generated output files, and can explain the implementation, results and interpretations.

## References
* S. Jesus, J. Pombal, D. Alves, A. Cruz, P. Saleiro, R. Ribeiro, J. Gama, P. Bizarro. *Turning the Tables: Biased, Imbalanced,
  Dynamic Tabular Datasets for ML Evaluation.* NeurIPS 2022 Datasets & Benchmarks Track.
* M. T. Ribeiro, S. Singh, C. Guestrin. *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* KDD 2016.
* S. M. Lundberg, S.-I. Lee. *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017.
* S. M. Lundberg et al. *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence, 2020.
