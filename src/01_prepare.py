"""Step 1: clean the Google Play apps table, dedupe and build the top-rated target."""
import json
import re

import numpy as np
import pandas as pd

from common import (
    CLEAN, RAW, REPORTS, TARGET, RATING_THRESHOLD,
    NUM_FEATURES, CAT_FEATURES, FEATURES, split_random,
)

INPUT_CSV = RAW / "googleplaystore.csv"
OUTPUT_PARQUET = CLEAN / "apps.parquet"
VALIDATION_JSON = REPORTS / "validation.json"


def parse_size(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s.startswith("Varies"):
        return np.nan
    if s.endswith("M"):
        return float(s[:-1])
    if s.endswith("k"):
        return float(s[:-1]) / 1024.0
    return np.nan


def parse_price(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lstrip("$")
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_android(x):
    if pd.isna(x):
        return np.nan
    m = re.match(r"^(\d+(?:\.\d+)?)", str(x).strip())
    return float(m.group(1)) if m else np.nan


def main():
    df = pd.read_csv(INPUT_CSV)
    print(f"Raw rows: {len(df)}")

    # One known bad row has Category "1.9"; drop it
    df = df[df["Category"] != "1.9"].copy()
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["Rating"]).reset_index(drop=True)
    print(f"Dropped {before - len(df)} rows with missing Rating")

    # Parse fields
    df["price"] = df["Price"].map(parse_price)
    df["size_mb"] = df["Size"].map(parse_size)
    df["min_android"] = df["Android Ver"].map(parse_android)

    # Name features
    df["name_len"] = df["App"].str.len()
    df["name_words"] = df["App"].str.split().str.len()
    df["name_digits"] = df["App"].str.count(r"\d")

    # Rename columns to simple names
    df = df.rename(columns={"Content Rating": "content_rating", "Type": "app_type"})

    # Dedupe by app name, keep the highest rating
    df = df.sort_values(["App", "Rating"], ascending=[True, False]) \
        .drop_duplicates("App", keep="first").reset_index(drop=True)
    df = df.rename(columns={"App": "app"})
    print(f"Unique apps after dedupe: {len(df)}")

    # Target: top-rated app (Rating >= 4.5)
    df[TARGET] = (df["Rating"] >= RATING_THRESHOLD).astype(int)

    # Checks
    assert len(df) == 8196, f"Expected 8196 unique apps, got {len(df)}"
    assert df["app"].is_unique, "Duplicate app after dedupe"
    assert df[CAT_FEATURES].isna().sum().sum() == 0, "Missing values in categorical features"
    assert df[TARGET].isna().sum() == 0, "Missing target"
    assert set(df[TARGET].unique()) <= {0, 1}, "Target is not binary"
    assert df["Rating"].between(1.0, 5.0).all(), "Rating outside 1-5"
    assert df["price"].dropna().ge(0).all(), "Negative price"
    assert df["Category"].nunique() >= 30, "Too few categories"
    rate = df[TARGET].mean()
    assert 0.2 <= rate <= 0.5, f"Top-rated rate {rate:.3f} out of expected range"

    train, test = split_random(df)
    assert len(train) + len(test) == len(df), "Split lost rows"
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.005, "Split rates differ"

    keep_cols = ["app", "Category", "content_rating", "app_type", "Rating", TARGET] + NUM_FEATURES
    df_out = df[keep_cols].copy()

    CLEAN.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"Wrote {OUTPUT_PARQUET} ({len(df_out)} rows x {len(df_out.columns)} cols)")

    validation = {
        "rows": int(len(df_out)),
        "categories": int(df_out["Category"].nunique()),
        "target": TARGET,
        "target_rule": f"Rating >= {RATING_THRESHOLD}",
        "top_rated_rate_overall": round(float(df_out[TARGET].mean()), 4),
        "top_rated_apps": int(df_out[TARGET].sum()),
        "split": "stratified random 80/20",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_top_rated_rate": round(float(train[TARGET].mean()), 4),
        "test_top_rated_rate": round(float(test[TARGET].mean()), 4),
        "n_features": len(FEATURES),
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(VALIDATION_JSON, "w") as f:
        json.dump(validation, f, indent=2)
    print(f"Wrote {VALIDATION_JSON}")
    print(f"Validation: train={validation['train_rows']} (top-rated {validation['train_top_rated_rate']:.3f}), "
          f"test={validation['test_rows']} (top-rated {validation['test_top_rated_rate']:.3f}), "
          f"features={validation['n_features']}")


if __name__ == "__main__":
    main()
