"""Step 2: exploratory analysis and figures for the Google Play rating study."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    REPORTS, NUM_FEATURES, TARGET, RATING_THRESHOLD, PALETTE,
    load_clean, split_random, save_fig,
)

EDA_JSON = REPORTS / "eda_stats.json"


def main():
    df = load_clean()
    print(f"Loaded {len(df)} apps, {df['Category'].nunique()} categories")

    stats = {"top_rated_rate_overall": round(float(df[TARGET].mean()), 4)}

    # ---------- fig01: target overview ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df["Rating"], bins=np.arange(1.0, 5.1, 0.1), color=PALETTE["primary"], alpha=0.85)
    axes[0].axvline(RATING_THRESHOLD, color=PALETTE["goal"], ls="--", lw=1.5,
                    label=f"Top-rated line = {RATING_THRESHOLD}")
    axes[0].set_xlabel("Average user rating")
    axes[0].set_ylabel("Apps")
    axes[0].set_title("Rating distribution")
    axes[0].legend(fontsize=8)

    counts = df[TARGET].value_counts().sort_index()
    axes[1].bar(["Under 4.5", "Top-rated (4.5+)"], [counts.get(0, 0), counts.get(1, 0)],
                color=[PALETTE["muted"], PALETTE["primary"]])
    for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        axes[1].text(i, v, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("Target balance")
    axes[1].set_ylabel("Apps")
    axes[1].set_ylim(0, counts.max() * 1.18)
    save_fig(fig, "fig01_target_overview.png")

    # ---------- fig02: top-rated rate by category ----------
    g = df.groupby("Category").agg(
        apps=(TARGET, "size"), top_rated=(TARGET, "sum"), rate=(TARGET, "mean"),
        mean_rating=("Rating", "mean"),
    )
    g_show = g[g["apps"] >= 50].sort_values("rate", ascending=False)
    top = g_show.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(top.index, top["rate"] * 100, color=PALETTE["primary"])
    ax.axvline(df[TARGET].mean() * 100, color="black", ls="--", lw=1,
               label=f"Overall {df[TARGET].mean() * 100:.1f}%")
    for i, (r, n) in enumerate(zip(top["rate"], top["apps"])):
        ax.text(r * 100 + 0.4, i, f"{r * 100:.0f}% (n={n:,})", va="center", fontsize=7.5)
    ax.set_xlabel("Top-rated share (%)")
    ax.set_title("Top-rated share by category (categories with 50+ apps)")
    ax.set_xlim(0, top["rate"].max() * 100 * 1.4)
    ax.legend(loc="lower right", fontsize=8)
    save_fig(fig, "fig02_top_rated_by_category.png")
    stats["category_top"] = g_show.head(10).round(4).reset_index().to_dict(orient="records")
    stats["category_bottom"] = g[g["apps"] >= 50].sort_values("rate").head(10).round(4).reset_index().to_dict(orient="records")

    # ---------- fig03: app type, content rating, android version ----------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col, title in [
        (axes[0], "app_type", "App type"),
        (axes[1], "content_rating", "Content rating"),
    ]:
        tbl = df.groupby(col)[TARGET].agg(["mean", "size"]).sort_values("mean")
        ax.bar(tbl.index.astype(str), tbl["mean"] * 100, color=PALETTE["primary"])
        ax.axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
        for i, (r, n) in enumerate(zip(tbl["mean"], tbl["size"])):
            ax.text(i, r * 100 + 1.5, f"{r * 100:.0f}%\nn={n:,}", ha="center", fontsize=7)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_ylim(0, tbl["mean"].max() * 100 * 1.35)
    axes[0].set_ylabel("Top-rated share (%)")

    df["_and_bin"] = pd.cut(df["min_android"], [0, 3.9, 4.3, 4.7, 9],
                            labels=["<3.9", "3.9-4.3", "4.3-4.7", "4.7+"])
    ab = df.groupby("_and_bin", observed=True)[TARGET].agg(["mean", "size"])
    axes[2].bar(ab.index.astype(str), ab["mean"] * 100, color=PALETTE["primary"])
    axes[2].axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
    for i, (r, n) in enumerate(zip(ab["mean"], ab["size"])):
        axes[2].text(i, r * 100 + 1.5, f"{r * 100:.0f}%\nn={n:,}", ha="center", fontsize=7)
    axes[2].set_title("Minimum Android version")
    axes[2].set_ylim(0, ab["mean"].max() * 100 * 1.35)
    save_fig(fig, "fig03_type_rating_android.png")
    stats["app_type"] = {str(k): {"rate": round(float(v["mean"]), 4),
                                  "apps": int(v["size"])}
                         for k, v in df.groupby("app_type")[TARGET].agg(["mean", "size"]).iterrows()}
    stats["content_rating"] = {str(k): {"rate": round(float(v["mean"]), 4),
                                        "apps": int(v["size"])}
                               for k, v in df.groupby("content_rating")[TARGET].agg(["mean", "size"]).iterrows()}

    # ---------- fig04: correlations ----------
    corr = df[NUM_FEATURES + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET)
    corr = corr.sort_values(key=np.abs, ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [PALETTE["primary"] if v > 0 else PALETTE["goal"] for v in corr.values]
    ax.barh([c.replace("_", " ") for c in corr.index][::-1], corr.values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Correlation with top-rated")
    ax.set_title("Numeric features by correlation with top-rated")
    save_fig(fig, "fig04_top_correlations.png")
    stats["top_correlations"] = [
        {"feature": c, "corr": round(float(v), 4)} for c, v in corr.items()
    ]

    # ---------- fig05: size and name length ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df["_size_bin"] = pd.qcut(df["size_mb"], 4)
    sb = df.groupby("_size_bin", observed=True)[TARGET].agg(["mean", "size"])
    xlabels = [f"{iv.left:.1f}-{iv.right:.1f} MB" for iv in sb.index]
    axes[0].bar(xlabels, sb["mean"] * 100, color=PALETTE["primary"])
    axes[0].axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
    for i, r in enumerate(sb["mean"]):
        axes[0].text(i, r * 100 + 1.5, f"{r * 100:.0f}%", ha="center", fontsize=8)
    axes[0].set_title("Top-rated share by app size")
    axes[0].set_ylabel("Top-rated share (%)")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].set_ylim(0, sb["mean"].max() * 100 * 1.3)

    df["_len_bin"] = pd.cut(df["name_len"], [0, 10, 20, 30, 45, 200],
                            labels=["<=10", "11-20", "21-30", "31-45", ">45"])
    lb = df.groupby("_len_bin", observed=True)[TARGET].agg(["mean", "size"])
    axes[1].bar(lb.index.astype(str), lb["mean"] * 100, color=PALETTE["primary"])
    axes[1].axhline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
    for i, (r, n) in enumerate(zip(lb["mean"], lb["size"])):
        axes[1].text(i, r * 100 + 1.5, f"{r * 100:.0f}%\nn={n:,}", ha="center", fontsize=7.5)
    axes[1].set_title("Top-rated share by app name length")
    axes[1].set_xlabel("Characters in app name")
    axes[1].set_ylim(0, lb["mean"].max() * 100 * 1.35)
    save_fig(fig, "fig05_size_name_length.png")
    stats["size_bins"] = {str(k): {"rate": round(float(v["mean"]), 4),
                                   "apps": int(v["size"])} for k, v in sb.iterrows()}
    stats["name_len_bins"] = {str(k): {"rate": round(float(v["mean"]), 4),
                                       "apps": int(v["size"])} for k, v in lb.iterrows()}

    # ---------- fig06: most common categories ----------
    common = g.sort_values("apps", ascending=False).head(12).sort_values("rate")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(common.index, common["rate"] * 100, color=PALETTE["primary"])
    ax.axvline(df[TARGET].mean() * 100, color="black", ls="--", lw=1)
    for i, (r, n) in enumerate(zip(common["rate"], common["apps"])):
        ax.text(r * 100 + 0.4, i, f"{r * 100:.0f}% of {n:,}", va="center", fontsize=7.5)
    ax.set_xlabel("Top-rated share (%)")
    ax.set_title("The 12 most common categories and their top-rated share")
    ax.set_xlim(0, common["rate"].max() * 100 * 1.4)
    save_fig(fig, "fig06_common_categories.png")

    # ---------- fig07: rating vs size scatter ----------
    sample = df.dropna(subset=["size_mb"]).sample(min(4000, df["size_mb"].notna().sum()), random_state=42)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(sample["size_mb"], sample["Rating"], s=5, alpha=0.2, color=PALETTE["primary"])
    ax.axhline(RATING_THRESHOLD, color=PALETTE["goal"], ls="--", lw=1.2,
               label=f"Top-rated line = {RATING_THRESHOLD}")
    ax.set_xscale("log")
    ax.set_xlabel("App size (MB, log scale)")
    ax.set_ylabel("Rating")
    ax.set_title("Rating vs app size (4k sample)")
    ax.legend(fontsize=8)
    save_fig(fig, "fig07_rating_vs_size.png")

    # ---------- fig08: rating by common categories ----------
    cats = df["Category"].value_counts().head(10).index.tolist()
    data = [df.loc[df["Category"] == c, "Rating"].values for c in cats]
    order = np.argsort([np.median(x) for x in data])
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.boxplot([data[i] for i in order], vert=False, tick_labels=[cats[i] for i in order],
               showfliers=False)
    ax.axvline(RATING_THRESHOLD, color=PALETTE["goal"], ls="--", lw=1.2, label="Top-rated line")
    ax.set_xlabel("Rating")
    ax.set_title("Rating by the 10 most common categories")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8)
    save_fig(fig, "fig08_rating_by_category.png")

    train, test = split_random(df)
    stats["rows_train"] = int(len(train))
    stats["rows_test"] = int(len(test))

    with open(EDA_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote {EDA_JSON}")
    print("EDA complete.")


if __name__ == "__main__":
    main()
