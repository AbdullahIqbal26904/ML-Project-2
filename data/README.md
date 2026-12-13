# Data

The dataset is **not committed** (1 GB+). Download it from Kaggle:

**Bank Account Fraud Dataset Suite (NeurIPS 2022)**, Feedzai:
<https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022>

Only `Base.csv` is used. Place it here as `data/Base.csv`:

```bash
kaggle datasets download -d sgpjesus/bank-account-fraud-dataset-neurips-2022 -f Base.csv -p data/ --unzip
```

Reference: Jesus et al., *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation*, NeurIPS 2022 (Datasets & Benchmarks track).
