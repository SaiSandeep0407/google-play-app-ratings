"""Step 4: permutation importance, SHAP, PDP, lift, category table, hits and misses."""
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from common import (
    REPORTS, MODELS, FEATURES, NUM_FEATURES, TARGET, RANDOM_STATE,
    PALETTE, load_clean, split_random, save_fig,
)

MODEL_PATH = MODELS / "hit_model.joblib"
PERM_CSV = REPORTS / "permutation_importance.csv"
SHAP_CSV = REPORTS / "shap_mean_abs.csv"
INTERP_JSON = REPORTS / "interpretation.json"
CATEGORY_CSV = REPORTS / "category_performance.csv"
HITS_CSV = REPORTS / "biggest_hits.csv"
MISS_CSV = REPORTS / "biggest_misses.csv"
LIFT_CSV = REPORTS / "lift_deciles.csv"


def pretty(name: str) -> str:
    return name.replace("_", " ")


def main():
    t0 = time.time()
    df = load_clean()
    train, test = split_random(df)
    model = joblib.load(MODEL_PATH)
    print(f"Loaded model, test rows {len(test)}")

    X_test = test[FEATURES].reset_index(drop=True)
    y_test = test[TARGET].reset_index(drop=True)
    p_test = model.predict_proba(X_test)[:, 1]

    # ---------- permutation importance ----------
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test), size=min(1500, len(X_test)), replace=False)
    print("Permutation importance on 1500 test rows...")
    perm = permutation_importance(
        model, X_test.iloc[idx], y_test.iloc[idx],
        scoring="neg_log_loss", n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1,
    )
    perm_tbl = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    perm_tbl.to_csv(PERM_CSV, index=False)
    print(f"Wrote {PERM_CSV}")
    print(perm_tbl.to_string(index=False))

    top_all = perm_tbl.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh([pretty(f) for f in top_all["feature"]], top_all["importance_mean"],
            xerr=top_all["importance_std"], color=PALETTE["primary"], alpha=0.85)
    ax.set_xlabel("Mean drop in log loss when feature is shuffled")
    ax.set_title("Permutation importance (all features)")
    ax.tick_params(axis="y", labelsize=8)
    save_fig(fig, "fig15_permutation_importance.png")

    # ---------- SHAP ----------
    print("SHAP values on 500 test rows...")
    s_idx = rng.choice(len(X_test), size=min(500, len(X_test)), replace=False)
    X_s = X_test.iloc[s_idx].reset_index(drop=True)
    pre = model.named_steps["pre"]
    est = model.named_steps["model"]
    Xt = np.asarray(pre.transform(X_s))
    names = list(pre.get_feature_names_out())
    if hasattr(est, "coef_"):
        explainer = shap.LinearExplainer(est, Xt)
        sv = explainer.shap_values(Xt)
    else:
        explainer = shap.TreeExplainer(est)
        sv = explainer.shap_values(Xt, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    print(f"SHAP shape {sv.shape}")

    base_names = []
    for n in names:
        b = n.split("__", 1)[1]
        for pref in ("Category_", "app_type_", "content_rating_"):
            if b.startswith(pref):
                b = pref[:-1]
        base_names.append(b)
    shap_df = pd.DataFrame({"feature": base_names, "mean_abs": np.abs(sv).mean(axis=0)})
    shap_tbl = shap_df.groupby("feature", as_index=False)["mean_abs"].sum() \
        .sort_values("mean_abs", ascending=False).reset_index(drop=True)
    shap_tbl["mean_abs"] = shap_tbl["mean_abs"].round(5)
    shap_tbl.to_csv(SHAP_CSV, index=False)
    print(f"Wrote {SHAP_CSV}")
    print(shap_tbl.head(10).to_string(index=False))

    top20s = shap_tbl.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh([pretty(f) for f in top20s["feature"]], top20s["mean_abs"],
            color=PALETTE["goal"], alpha=0.85)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("SHAP importance, top 20 features")
    ax.tick_params(axis="y", labelsize=8)
    save_fig(fig, "fig16_shap_bar.png")

    num_pos = [i for i, n in enumerate(names) if n.startswith("num__")]
    col_imp = pd.Series(np.abs(sv[:, num_pos]).mean(axis=0), index=[names[i] for i in num_pos])
    top_cols = col_imp.sort_values(ascending=False).head(min(15, len(num_pos))).index.tolist()
    top_idx = [names.index(c) for c in top_cols]
    fig = plt.figure(figsize=(8.5, 4.5))
    shap.summary_plot(sv[:, top_idx], Xt[:, top_idx],
                      feature_names=[pretty(c.split("__", 1)[1]) for c in top_cols],
                      show=False, max_display=15)
    plt.title("SHAP beeswarm, numeric features", fontweight="bold")
    plt.tight_layout()
    save_fig(plt.gcf(), "fig17_shap_beeswarm.png")

    # ---------- PDP for top 3 numeric features ----------
    top_num = [f for f in perm_tbl["feature"] if f in NUM_FEATURES][:3]
    print(f"PDP features: {top_num}")
    pdp_rows = []
    X_pdp = X_test.iloc[rng.choice(len(X_test), size=min(1000, len(X_test)), replace=False)].copy()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, feat in zip(axes, top_num):
        grid = np.unique(np.quantile(X_pdp[feat].dropna(), np.linspace(0.02, 0.98, 20)))
        means = []
        for v in grid:
            X_tmp = X_pdp.copy()
            X_tmp[feat] = v
            means.append(float(model.predict_proba(X_tmp)[:, 1].mean()))
        ax.plot(grid, np.array(means) * 100, marker="o", ms=4, color=PALETTE["primary"])
        ax.axhline(y_test.mean() * 100, ls="--", color=PALETTE["muted"], lw=1)
        ax.set_xlabel(pretty(feat))
        ax.set_ylabel("Mean predicted top-rated rate (%)")
        ax.set_title(pretty(feat))
        pdp_rows.append({
            "feature": feat,
            "x_min": float(grid[0]), "x_max": float(grid[-1]),
            "p_min": round(min(means), 4), "p_max": round(max(means), 4),
        })
    fig.suptitle("Partial dependence for the top 3 numeric features", fontweight="bold", y=1.03)
    save_fig(fig, "fig18_partial_dependence.png")

    # ---------- lift by predicted decile ----------
    test_out = test.copy()
    test_out["pred"] = p_test
    test_out["decile"] = pd.qcut(test_out["pred"], 10, labels=False, duplicates="drop") + 1
    lift = test_out.groupby("decile").agg(
        apps=("pred", "size"), mean_pred=("pred", "mean"), actual=(TARGET, "mean"),
    ).reset_index()
    lift["lift"] = (lift["actual"] / lift["actual"].mean()).round(3)
    lift["mean_pred"] = lift["mean_pred"].round(4)
    lift["actual"] = lift["actual"].round(4)
    lift.to_csv(LIFT_CSV, index=False)
    print(f"Wrote {LIFT_CSV}")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot([0.5, 10.5], [y_test.mean() * 100] * 2, ls="--", color=PALETTE["muted"],
            label=f"Overall {y_test.mean() * 100:.1f}%")
    ax.plot(lift["decile"], lift["actual"] * 100, marker="o", color=PALETTE["primary"],
            label="Actual top-rated share")
    ax.plot(lift["decile"], lift["mean_pred"] * 100, marker="s", ls=":", color=PALETTE["goal"],
            label="Mean predicted")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Predicted-probability decile (1 = lowest)")
    ax.set_ylabel("Top-rated share (%)")
    ax.set_title("Top-rated share by predicted decile on the test set")
    ax.legend(fontsize=8)
    save_fig(fig, "fig19_lift_deciles.png")

    # ---------- category performance ----------
    cat_tbl = test_out.groupby("Category").agg(
        n=(TARGET, "size"), actual_hits=(TARGET, "sum"), actual_rate=(TARGET, "mean"),
        mean_pred=("pred", "mean"),
    ).reset_index()
    cat_tbl["lift"] = (cat_tbl["actual_rate"] / cat_tbl["mean_pred"]).round(3)
    cat_tbl["actual_rate"] = cat_tbl["actual_rate"].round(4)
    cat_tbl["mean_pred"] = cat_tbl["mean_pred"].round(4)
    cat_tbl = cat_tbl.sort_values("actual_rate", ascending=False)
    cat_tbl.to_csv(CATEGORY_CSV, index=False)
    print(f"Wrote {CATEGORY_CSV}")

    g_top = cat_tbl[cat_tbl["n"] >= 30].head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    yy = np.arange(len(g_top))
    ax.barh(yy - 0.2, g_top["actual_rate"] * 100, height=0.4, label="Actual", color=PALETTE["primary"])
    ax.barh(yy + 0.2, g_top["mean_pred"] * 100, height=0.4, label="Predicted", color=PALETTE["goal"])
    ax.set_yticks(yy)
    ax.set_yticklabels(g_top["Category"], fontsize=8)
    ax.set_xlabel("Top-rated share (%)")
    ax.set_title("Top 15 categories: actual vs model share (test set)")
    ax.legend(fontsize=8)
    save_fig(fig, "fig20_category_performance.png")

    # ---------- biggest hits and misses ----------
    cols = ["app", "Category", "Rating", "price", "size_mb", "min_android", "pred"]

    def fmt(frame):
        f = frame.copy()
        f["pred"] = f["pred"].round(4)
        f["app"] = f["app"].astype(str).str.slice(0, 50)
        return f[cols].reset_index(drop=True)

    hits = test_out[test_out[TARGET] == 1].sort_values("pred", ascending=False).head(12)
    fmt(hits).to_csv(HITS_CSV, index=False)
    misses = test_out[test_out[TARGET] == 0].sort_values("pred", ascending=False).head(12)
    fmt(misses).to_csv(MISS_CSV, index=False)
    print(f"Wrote {HITS_CSV} and {MISS_CSV}")

    interp = {
        "selected_permutation": perm_tbl.round(5).to_dict(orient="records"),
        "shap_top10": shap_tbl.head(10).to_dict(orient="records"),
        "pdp": pdp_rows,
        "lift_deciles": lift.to_dict(orient="records"),
        "category_top": cat_tbl.head(5).to_dict(orient="records"),
        "category_bottom": cat_tbl.tail(5).to_dict(orient="records"),
        "top_hit_apps": fmt(hits).head(5).to_dict(orient="records"),
        "top_miss_apps": fmt(misses).head(5).to_dict(orient="records"),
    }
    with open(INTERP_JSON, "w") as f:
        json.dump(interp, f, indent=2)
    print(f"Wrote {INTERP_JSON}")
    print(f"Step 4 finished in {(time.time() - t0):.0f}s")


if __name__ == "__main__":
    main()
