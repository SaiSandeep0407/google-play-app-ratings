# Google Play apps: what makes an app rate 4.5 stars or more?

**A6 project.** 8,196 Google Play apps with their listing facts. My question was simple: **using only what is on the store page at launch, can you tell if an app will be top-rated (4.5+ stars)?** I built 9 features from the listing (category, size, price, type, Android version and app name shape), tried five model families, and looked at what drives the rating.

## Data

- **Source:** [Google Play Store Apps on Kaggle](https://www.kaggle.com/datasets/lava18/google-play-store-apps) (public). 10,841 raw rows scraped from Google Play.
- **Download:** `python src/00_download.py` pulls the zip through the Kaggle API without login.
- **Cleaning:** I dropped the 1 known bad row (Category "1.9") and 1,474 rows with no Rating. I then kept one row per app (highest rating when a name repeated), which left **8,196 unique apps** across 33 categories.
- **What I model:** a binary target, `top_rated` = 1 if the app's rating is 4.5 or higher, else 0. **31.1% of apps are top-rated** (2,551 apps). Rating median is 4.3 stars.
- **Features (9):** 6 numeric (`price`, `size_mb`, `min_android`, `name_len`, `name_words`, `name_digits`) plus 3 categorical (`Category`, `content_rating`, `app_type`).
- **Leakage guard:** `Rating` is the target source and is not a feature. `Reviews` and `Installs` are collected after launch, so they are excluded too. The app name and developer are not features; only the length and word count of the name are used.
- **Split:** stratified random 80/20. Train = 6,556 apps (31.1% top-rated); test = 1,640 apps (31.1% top-rated).

## Results at a glance

Test set: 1,640 apps, top-rated share 31.1%. 95% ranges are bootstrap confidence intervals.

| Model | CV log loss | Test ROC-AUC | Test PR-AUC | Test Brier | Test log loss |
|---|---:|---:|---:|---:|---:|
| Base rate (one number for every app) | - | 0.500 | 0.3110 | 0.2143 | 0.6199 |
| Decision Tree | 0.6425 | 0.6195 | 0.4037 | 0.2061 | 0.6012 |
| **Extra Trees** | 0.5996 | 0.6676 | 0.4525 | 0.2014 | 0.5893 |
| Logistic Regression | 0.6013 | 0.6524 | 0.4329 | 0.2024 | 0.5915 |
| Hist Gradient Boosting | 0.6115 | 0.6600 | 0.4509 | 0.2003 | 0.5851 |
| **Random Forest (selected)** | **0.5958** | 0.6817 [0.6544, 0.7081] | **0.4655** | **0.1982** | **0.5811** |

- I tuned five models with stratified 3-fold CV on the training part. Random Forest won on **lowest CV log loss (0.5958)**, so it is the saved model.
- Signal is moderate, not strong: best test ROC-AUC is 0.68 and log loss is 0.581 against 0.620 for the base rate.
- Calibration is slightly overconfident: slope 1.55, mean prediction 0.316 vs actual 0.311.

## Main findings

- **Category is the strongest feature.** It has permutation importance 0.025 and SHAP 0.055. In the test set, BOOKS_AND_REFERENCE hits 54.5%, HEALTH_AND_FITNESS 49.0%, EVENTS 46.2% and EDUCATION 46.2%. At the bottom, COMMUNICATION gets 6.3% (3 of 48), MAPS_AND_NAVIGATION 19.0% and ENTERTAINMENT 17.9%.
- **Newer Android targets rate a bit higher.** `min_android` is the second feature in permutation (0.017) and SHAP (0.027). Partial dependence moves from about 24% top-rated at Android 2.1 to 33% at Android 5.0.
- **Longer app names do better.** `name_len` is third (permutation 0.010, SHAP 0.024). Apps with names of 10 characters or fewer are 27.8% top-rated; names over 45 characters are 43.4%. The PDP rises from 29.1% to 38.5% across name length. This looks like a keyword-stuffing effect, not a rule to follow.
- **Paid apps beat free apps.** 43.5% of paid apps are top-rated (603 apps) vs 30.1% of free apps (7,593 apps), but price itself adds little once `app_type` is known.
- **Size barely matters.** Top-rated share stays between 29% and 34% across size quartiles, and `size_mb` has permutation importance 0.006.
- **Ranking is weak but real.** The top predicted decile has a 54.9% actual top-rated share (1.77× base); the bottom decile has 7.3%.
- **Threshold tip:** at 0.40 the model flags 277 apps (16.9% of test) with 50.9% precision and 27.7% recall. At 0.50 it flags 66 apps at 54.5% precision. No test app scores above 0.70.
- **Biggest predicted hits were workout apps.** "7 minute abs workout - Daily Ab Workout" (HEALTH_AND_FITNESS, 4.8 stars) got 0.676 and hit; three more workout apps scored 0.625-0.631 and hit. **Biggest miss:** "Lullaby Add-on for Sleep as Android" (HEALTH_AND_FITNESS, 3.9 stars) got 0.638, and "HD Widgets" (PERSONALIZATION, 4.3) got 0.624.

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/00_download.py     # downloads the Google Play apps zip from Kaggle
python run_all.py             # prepare -> EDA -> models -> interpretation
```

Tested with Python 3.12 on Windows. The full pipeline took about 1 minute. Step 3 took 0.3 minutes and step 4 took 19 seconds.

## Project structure

```
a6-google-play-rating/
  run_all.py                 one entry point for steps 0-4
  requirements.txt
  src/
    00_download.py           download and extract googleplaystore.csv
    common.py                paths, features, split, plot style
    01_prepare.py            clean apps, build target, validate
    02_eda.py                EDA, 8 figures, eda_stats.json
    03_models.py             five tuned models, baseline, calibration,
                             thresholds
    04_interpret.py          permutation, SHAP, PDP, lift, category table,
                             biggest hits and misses
  reports/
    validation.json, eda_stats.json, model_comparison.csv, model_results.json,
    threshold_analysis.csv, lift_deciles.csv, category_performance.csv,
    biggest_hits.csv, biggest_misses.csv, permutation_importance.csv,
    shap_mean_abs.csv, interpretation.json
    figures/fig01 ... fig20
  models/hit_model.joblib     selected pipeline (preprocessing + Random Forest)
  data/                      raw and cleaned data (ignored by git)
```

## Model card

- **Target:** app is top-rated, 4.5+ stars (1) or not (0). **Unit:** one app listing.
- **Features (9):** listing facts known at launch: category, content rating, free/paid, price, size, minimum Android version, and name length/words/digits.
- **Leakage guard:** no rating, no reviews, no installs, no app name or developer text.
- **Selected model:** Random Forest (200 trees, max depth 16, min leaf 5) inside a median-impute + one-hot pipeline.
- **Use it for:** a quick check of which listing traits go with high ratings, and as a modest ranking. **Not for:** promising an app will be well-liked, or judging a developer.

## Limits

- Signal is moderate: 0.68 ROC-AUC. Most of the variance in app ratings is not in the listing facts.
- Ratings are a running average from the scrape date (the data looks like 2018). Ratings drift over time and the store has changed since.
- Reviews and installs are strong signals but are post-launch, so I left them out on purpose.
- Long app names raising the rating is a correlation in this data; it is not advice.
- 33 categories with small counts in some (e.g. 42 apps in BEAUTY) make category scores noisy. Test set has 1,640 apps, so all numbers carry error bars.
- No causal claims: the model shows which listing traits go with higher ratings, not what causes them.

## Credit

Data: Google Play Store Apps by `lava18` on Kaggle. All code and figures in this repo were made for this project.
