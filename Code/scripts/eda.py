"""
eda.py
Descriptive statistics, multicollinearity (correlation matrix + heatmap),
and Variance Inflation Factor (VIF) diagnostics for tabular remote-sensing features.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def prepare_clean_balanced(
    df_bal: pd.DataFrame,
    df_all: pd.DataFrame,
    feat_cols: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Replace any non-finite balanced rows with unused finite spares from the same (class, split)."""
    bal = df_bal.copy()
    all_df = df_all.copy()

    # Coerce inf/-inf to NaN for consistent handling
    bal[feat_cols] = bal[feat_cols].replace([np.inf, -np.inf], np.nan)
    all_df[feat_cols] = all_df[feat_cols].replace([np.inf, -np.inf], np.nan)

    bad_mask = bal[feat_cols].isna().any(axis=1)
    n_bad = int(bad_mask.sum())
    if n_bad == 0:
        print(f"Balanced table is already 100% finite ({len(bal)} rows, 0 NaNs).")
        return bal.reset_index(drop=True)

    used_uids = set(bal["sample_uid"].tolist())
    rng = np.random.default_rng(seed)
    replacements = []
    dropped_uids = []

    for idx, row in bal[bad_mask].iterrows():
        cid, sp = row["class_id"], row["split"]
        dropped_uids.append(int(row["sample_uid"]))
        pool = all_df[
            (all_df["class_id"] == cid)
            & (all_df["split"] == sp)
            & (~all_df["sample_uid"].isin(used_uids))
            & (~all_df[feat_cols].isna().any(axis=1))
        ]
        if len(pool) > 0:
            pick = pool.iloc[int(rng.integers(0, len(pool)))]
            used_uids.add(int(pick["sample_uid"]))
            replacements.append(pick)
            print(
                f"Replaced masked sample_uid={int(row['sample_uid'])} "
                f"({row['class_name']}, {sp}) with finite spare sample_uid={int(pick['sample_uid'])}."
            )
        else:
            print(f"Warning: No spare available for sample_uid={int(row['sample_uid'])} ({row['class_name']}, {sp}); dropping.")

    clean = bal[~bad_mask].copy()
    if replacements:
        clean = pd.concat([clean, pd.DataFrame(replacements)], ignore_index=True)

    clean = clean.sort_values(["split", "class_id", "block_id", "sample_uid"]).reset_index(drop=True)
    assert not clean[feat_cols].isna().any().any(), "Non-finite values remain after cleaning!"
    print(f"Clean balanced dataset ready: {len(clean)} rows, 0 NaNs.")
    return clean


def descriptive_stats(
    df: pd.DataFrame,
    feat_cols: list[str],
    train_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (overall_stats, per_class_mean_table) for the selected feature columns."""
    sub = df[df["split"] == "train"] if train_only else df
    overall = sub[feat_cols].describe().T
    overall["skew"] = sub[feat_cols].skew()
    overall = overall[["count", "mean", "std", "min", "25%", "50%", "75%", "max", "skew"]].round(4)

    by_class = sub.groupby(["class_id", "class_name"])[feat_cols].mean().round(4)
    return overall, by_class


def correlation_analysis(
    df: pd.DataFrame,
    feat_cols: list[str],
    threshold: float = 0.85,
    train_only: bool = True,
    save_fig: str | Path | None = None,
    title: str = "Sentinel-2 Feature Correlation Matrix (Training Set)",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Pearson correlation matrix, extract pairs with |r| >= threshold, and plot a heatmap."""
    sub = df[df["split"] == "train"] if train_only else df
    corr = sub[feat_cols].corr(method="pearson")

    # Collect unique upper-triangle pairs above threshold
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(corr.iloc[i, j])
            if abs(r) >= threshold:
                pairs.append({
                    "feature_1": cols[i],
                    "feature_2": cols[j],
                    "pearson_r": round(r, 4),
                    "abs_r": round(abs(r), 4),
                })
    high_pairs = (
        pd.DataFrame(pairs).sort_values("abs_r", ascending=False).reset_index(drop=True)
        if pairs
        else pd.DataFrame(columns=["feature_1", "feature_2", "pearson_r", "abs_r"])
    )

    # Lower-triangle annotated heatmap
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        linewidths=0.4,
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)
    plt.tight_layout()

    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved heatmap: {save_fig}")

    plt.show()
    return corr.round(3), high_pairs


def compute_vif_table(
    df: pd.DataFrame,
    feat_cols: list[str],
    train_only: bool = True,
) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) on standardized features with an intercept."""
    sub = df[df["split"] == "train"] if train_only else df
    X = sub[feat_cols].astype(float).copy()
    X_std = (X - X.mean()) / (X.std(ddof=0) + 1e-12)
    X_const = sm.add_constant(X_std, has_constant="add")

    rows = []
    for i, col in enumerate(feat_cols, start=1):  # skip constant at index 0
        vif_val = float(variance_inflation_factor(X_const.values, i))
        if vif_val >= 10.0:
            flag = "High (>=10)"
        elif vif_val >= 5.0:
            flag = "Moderate (5-10)"
        else:
            flag = "Low (<5)"
        rows.append({"feature": col, "VIF": round(vif_val, 2), "collinearity": flag})

    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def iterative_vif_prune(
    df: pd.DataFrame,
    feat_cols: list[str],
    threshold: float = 10.0,
    train_only: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Iteratively drop the highest-VIF feature until all remaining features satisfy VIF < threshold."""
    kept = list(feat_cols)
    dropped = []

    while len(kept) > 1:
        tbl = compute_vif_table(df, kept, train_only=train_only)
        top_row = tbl.iloc[0]
        if top_row["VIF"] < threshold:
            return tbl, dropped
        dropped.append((top_row["feature"], float(top_row["VIF"])))
        kept.remove(top_row["feature"])

    return compute_vif_table(df, kept, train_only=train_only), dropped


def plot_vif_bars(
    vif_df: pd.DataFrame,
    title: str = "Sentinel-2 Feature VIF (Log Scale)",
    save_fig: str | Path | None = None,
) -> None:
    """Plot a horizontal bar chart of VIF values with 5 and 10 reference thresholds."""
    df_plot = vif_df.sort_values("VIF", ascending=True)
    colors = [
        "#d73027" if v >= 10 else ("#fc8d59" if v >= 5 else "#4575b4")
        for v in df_plot["VIF"]
    ]

    fig, ax = plt.subplots(figsize=(9, max(5, 0.34 * len(df_plot))))
    ax.barh(df_plot["feature"], df_plot["VIF"], color=colors, edgecolor="none")
    ax.set_xscale("log")
    ax.axvline(5.0, color="#fc8d59", linestyle="--", linewidth=1.2, label="VIF = 5 (Moderate)")
    ax.axvline(10.0, color="#d73027", linestyle="--", linewidth=1.4, label="VIF = 10 (High)")
    ax.set_xlabel("Variance Inflation Factor (log scale)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    for y_idx, val in enumerate(df_plot["VIF"]):
        ax.text(val * 1.08, y_idx, f"{val:.1f}", va="center", fontsize=8)

    plt.tight_layout()
    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved VIF chart: {save_fig}")
    plt.show()
