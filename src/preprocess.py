"""Preprocessing shared by the app and the explanation evaluation.

Everything is driven by ``artifacts/metadata.json`` (written by the Kaggle training notebook),
so inference applies exactly the same encoding as training. Nothing here is fitted at runtime.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", ROOT / "artifacts"))

# Plain-language descriptions (from the BAF datasheet) used in the app and in explanations.
FEATURE_DESCRIPTIONS = {
    "income": "annual income of the applicant (quantile, 0.1-0.9)",
    "name_email_similarity": "similarity between the e-mail address and the applicant's name (0-1)",
    "prev_address_months_count": "months at the previous address",
    "current_address_months_count": "months at the current address",
    "customer_age": "applicant's age (in decades)",
    "days_since_request": "days since the application was started",
    "intended_balcon_amount": "initial amount the applicant intends to transfer",
    "payment_type": "credit payment plan type (anonymised)",
    "zip_count_4w": "applications from the same zip code in the last 4 weeks",
    "velocity_6h": "average applications per hour in the last 6 hours",
    "velocity_24h": "average applications per hour in the last 24 hours",
    "velocity_4w": "average applications per hour in the last 4 weeks",
    "bank_branch_count_8w": "applications at the selected bank branch in the last 8 weeks",
    "date_of_birth_distinct_emails_4w": "distinct e-mails used by applicants with the same birth date (4 weeks)",
    "employment_status": "employment status (anonymised)",
    "credit_risk_score": "internal credit risk score of the application",
    "email_is_free": "e-mail uses a free provider (not a paid domain)",
    "housing_status": "residential status (anonymised)",
    "phone_home_valid": "the home phone number is valid",
    "phone_mobile_valid": "the mobile phone number is valid",
    "bank_months_count": "age of the applicant's previous bank account (months)",
    "has_other_cards": "applicant already has other cards with this bank",
    "proposed_credit_limit": "credit limit proposed for the applicant",
    "foreign_request": "request comes from a different country than the bank",
    "source": "channel of the application (INTERNET or TELEAPP)",
    "session_length_in_minutes": "length of the banking website session (minutes)",
    "device_os": "operating system of the device used",
    "keep_alive_session": "user chose to stay logged in",
    "device_distinct_emails_8w": "distinct e-mails used from the same device in the last 8 weeks",
}

FEATURE_GROUPS = {
    "Applicant": ["customer_age", "income", "employment_status", "housing_status", "credit_risk_score",
                  "proposed_credit_limit", "has_other_cards", "bank_months_count"],
    "Contact & address": ["name_email_similarity", "email_is_free", "phone_home_valid", "phone_mobile_valid",
                          "current_address_months_count", "prev_address_months_count"],
    "Application": ["payment_type", "intended_balcon_amount", "days_since_request", "source",
                    "foreign_request"],
    "Device & session": ["device_os", "session_length_in_minutes", "keep_alive_session",
                         "device_distinct_emails_8w"],
    "Activity aggregates": ["zip_count_4w", "velocity_6h", "velocity_24h", "velocity_4w",
                            "bank_branch_count_8w", "date_of_birth_distinct_emails_4w"],
}


def load_metadata(art_dir: Path | str = ARTIFACTS_DIR) -> dict:
    with open(Path(art_dir) / "metadata.json") as f:
        return json.load(f)


def encode(raw: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Raw BAF rows -> model matrix (one column per original feature, training order).

    Identical to ``encode_for_trees`` in the training notebook: categoricals become integer codes
    from the training-month mapping; the dataset's missing codes (-1 / negatives) are kept as values.
    """
    X = raw[meta["feature_order"]].copy()
    for c in meta["categorical"]:
        mapping = {v: i for i, v in enumerate(meta["category_map"][c])}
        X[c] = X[c].astype(str).map(mapping)
    return X.astype("float64")


def decode_value(feature: str, code: float, meta: dict):
    """Encoded value -> human-readable raw value (category label for categoricals)."""
    if feature in meta["categorical"]:
        cats = meta["category_map"][feature]
        return cats[int(code)] if not pd.isna(code) and 0 <= int(code) < len(cats) else "unknown"
    return code


def is_missing(feature: str, value, meta: dict) -> bool:
    if feature in meta["missing_neg1_cols"] or feature in meta["missing_negative_cols"]:
        return value is not None and float(value) < 0
    return False


def validate_row(row: dict, meta: dict) -> list[str]:
    """Return a list of human-readable validation errors (empty list = valid)."""
    errors = []
    for f in meta["feature_order"]:
        info = meta["features"][f]
        if f not in row or row[f] is None or (isinstance(row[f], float) and np.isnan(row[f])):
            errors.append(f"'{f}' is required.")
            continue
        v = row[f]
        if info["type"] == "categorical":
            if str(v) not in info["categories"]:
                errors.append(f"'{f}' must be one of {info['categories']} (got {v!r}).")
        elif info["type"] == "binary":
            if v not in (0, 1, True, False):
                errors.append(f"'{f}' must be 0 or 1 (got {v!r}).")
        else:
            try:
                v = float(v)
            except (TypeError, ValueError):
                errors.append(f"'{f}' must be a number (got {v!r}).")
                continue
            if is_missing(f, v, meta):
                if f in meta["missing_neg1_cols"] and v != -1:
                    errors.append(f"'{f}': the only allowed negative value is -1 (= unknown).")
                continue
            if v < info["min"] or v > info["max"]:
                errors.append(f"'{f}' = {v:g} is outside the range seen in training "
                              f"[{info['min']:g}, {info['max']:g}]; the model cannot be trusted there.")
            if info.get("is_integer") and float(v) % 1 != 0:
                errors.append(f"'{f}' must be a whole number (got {v:g}).")
    return errors


def row_to_frame(row: dict, meta: dict) -> pd.DataFrame:
    return pd.DataFrame([{f: row[f] for f in meta["feature_order"]}])
