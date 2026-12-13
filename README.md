# Explainable Bank-Account Fraud Detection (BAF · Feedzai)

A machine-learning web app that scores a **bank-account opening application** for fraud and explains
each prediction with **LIME** and **SHAP**, including fidelity/reconstruction diagnostics and cross-method agreement.

- **Live app:** <https://fraud.189-31-47-124.sslip.io>
- **Repository:** <https://github.com/AbdullahIqbal26904/ML-Project-2>
- **Dataset:** [Bank Account Fraud Dataset Suite (NeurIPS 2022)](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022): `Base.csv`, 1,000,000 applications, 29 input features, 1.1% fraud.

## Repository layout

```
notebooks/01_data_preprocessing.ipynb    [local]  quality checks, missing codes, feature typing, temporal split, encoding → data/processed/
notebooks/02_eda.ipynb                   [local]  exploratory analysis on the training months → experiments/eda_*, figures
notebooks/03_model_training_kaggle.ipynb [Kaggle] LR / LightGBM / XGBoost / RF experiments, tuning, test evaluation, artifact export
notebooks/04_explanations.ipynb          [local]  evaluation of the explanations (summary stats, 3 cases, seed stability)
src/preprocess.py                        encoding + input validation driven by artifacts/metadata.json
src/model_io.py                          loads the saved native model (no retraining)
src/explain.py                           LIME + SHAP on the same output (P(fraud)), agreement, plain-language text
src/eval_explanations.py                 explanation evaluation → experiments/
app/streamlit_app.py                     the web app
artifacts/                               trained model + explainer artifacts + metadata (from the Kaggle notebook)
artifacts/experiments/, artifacts/figures/   training experiment records (Optuna trials, model comparison, plots)
experiments/                             EDA + explanation-evaluation records and figures
report/                                  project report
```

## Method in brief

| Step | Choice |
|---|---|
| Split | **Temporal**: train months 0–4, validation month 5 (tuning, early stopping, threshold), test months 6–7 (used once) |
| Features | 29 raw features; `device_fraud_count` (constant) and `month` dropped. Trees: categoricals ordinal-encoded (mapping fit on train), dataset missing codes (`-1`) kept as values → **one model column per original feature** |
| Models | Logistic Regression (interpretable baseline) vs LightGBM, XGBoost (Optuna-tuned) and Random Forest |
| Metrics | PR-AUC (selection), ROC-AUC, recall @ 5% FPR (BAF paper metric), precision/recall/F1 at the validation-chosen threshold |
| Explanations | SHAP: interventional TreeSHAP, 200 training background rows, `model_output="probability"`. LIME: `LimeTabularExplainer` (5,000 samples). **Both explain P(fraud) on the probability scale** |

## Reproduce

### 1. Environment (Python 3.12)
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions used by the app and evaluation
pip install -r requirements-dev.txt      # + Jupyter/Optuna to run the notebooks locally
# Kaggle training environment versions: artifacts/versions.json
```

### 2. Preprocess and explore (local)
Download `Base.csv` into `data/` (see `data/README.md`), then run in order:
1. `notebooks/01_data_preprocessing.ipynb` writes `data/processed/{train,val,test}.parquet` and `preprocessing.json`
   (feature types, missing codes, category mappings and input ranges, all learned on the training months only).
2. `notebooks/02_eda.ipynb` writes the EDA figures and `experiments/eda_summary.json`.

### 3. Train (Kaggle GPU, ~45–60 min)
1. On Kaggle: *Datasets → New Dataset* → upload the 4 files from `data/processed/` (e.g. name it `baf-processed`, private).
2. *New Notebook → File → Import notebook* → `notebooks/03_model_training_kaggle.ipynb`. *Add Input* → `baf-processed`.
   *Accelerator* → GPU T4 → *Run All*.
3. Download `artifacts.zip` from the *Output* panel and unzip it into `artifacts/`:
   ```bash
   unzip artifacts.zip -d artifacts/
   ```
   Training library versions are recorded in `artifacts/versions.json`. Models are stored in native LightGBM/XGBoost
   formats, so they load across library versions.

### 4. Evaluate the explanations (local)
```bash
python -m src.eval_explanations          # writes experiments/*.csv|json and experiments/figures/
```
or run `notebooks/04_explanations.ipynb`.

### 5. Run the app
```bash
streamlit run app/streamlit_app.py
```
The app loads `artifacts/` once (`st.cache_resource`) and **never retrains**. It does not need the dataset.

## Deploy
The live app runs in Docker on a VPS, behind a Caddy reverse proxy with automatic HTTPS. See **[DEPLOY.md](DEPLOY.md)**.

### Alternative: Streamlit Community Cloud
1. Push this repo to GitHub, **including `artifacts/`** (a few MB; the dataset stays out via `.gitignore`).
2. <https://share.streamlit.io> → *Create app* → pick the repo, branch `main`, main file `app/streamlit_app.py`.
3. *Advanced settings* → Python **3.12** → *Deploy*. Dependencies come from `requirements.txt`.

### Docker on a VPS
The repo includes a production container setup: `Dockerfile` (Python 3.12-slim, non-root user, health check),
`docker-compose.yml` (app + Caddy reverse proxy with automatic HTTPS, for an empty server), `docker-compose.shared.yml` (app only,
behind a reverse proxy that is already running) and `deploy/Caddyfile`. See **[DEPLOY.md](DEPLOY.md)**:
```bash
cp .env.example .env            # optionally set DOMAIN=your.domain
docker compose up -d --build
```

## App features
- Validated input form (training ranges, categories, whole numbers, "unknown" toggles for fields with missing codes) and real test examples.
- Predicted class probabilities and the decision at the validation-chosen 5%-FPR threshold.
- LIME bar chart and SHAP waterfall; LIME diagnostics (weighted R², surrogate vs black-box prediction); SHAP diagnostics
  (expected value, reconstruction, absolute error, output scale).
- Top-3 feature agreement, directional agreement on shared features, rank correlation.
- Plain-language summary and limitations for non-technical users.

## Author & AI use
Individual project by Abdullah Iqbal (26904). See the report (§4) for the AI-tool declaration.
