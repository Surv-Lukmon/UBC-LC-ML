"""
modeling.py
Model tuning, feature ablation, spatial-leakage testing, class-imbalance
comparison, error matrices, permutation importance, and hyperparameter export.
"""

from __future__ import annotations

import ast
from itertools import product
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


SHORT_LABELS = [
    "Road",
    "Built/Paved",
    "Marine Water",
    "Deciduous",
    "Coniferous",
    "Turf/Crop",
    "Bluff/Shore",
]


class ZeroIndexedXGB(BaseEstimator, ClassifierMixin):
    """Thin wrapper around XGBClassifier so 1..7 class IDs work seamlessly."""

    def __init__(self, **xgb_params):
        self.xgb_params = xgb_params

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.sort(np.unique(y))
        self._to_idx = {c: i for i, c in enumerate(self.classes_)}
        self._from_idx = {i: c for i, c in enumerate(self.classes_)}
        y_enc = np.array([self._to_idx[v] for v in y])
        self.model_ = XGBClassifier(
            objective="multi:softprob",
            num_class=len(self.classes_),
            eval_metric="mlogloss",
            n_jobs=-1,
            **self.xgb_params,
        )
        self.model_.fit(X, y_enc, sample_weight=sample_weight)
        return self

    def predict(self, X):
        preds = self.model_.predict(X).astype(int)
        return np.array([self._from_idx[p] for p in preds])

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def _param_grid(grid_dict: dict) -> list[dict]:
    keys = list(grid_dict.keys())
    return [dict(zip(keys, vals)) for vals in product(*grid_dict.values())]


def build_model(model_name: str, params: dict, seed: int = 42, class_weight: str | None = None):
    """Instantiate one of RF, SVM (RBF kernel), XGBoost, or MLP with given hyperparameters."""
    if model_name == "RF":
        return RandomForestClassifier(
            random_state=seed,
            n_jobs=1,
            class_weight=class_weight,
            **params,
        )
    if model_name == "XGBoost":
        return ZeroIndexedXGB(random_state=seed, **params)
    if model_name in ("SVM", "SVM-RBF"):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=seed, class_weight=class_weight, **params)),
        ])
    if model_name == "MLP":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(max_iter=600, random_state=seed, **params)),
        ])
    raise ValueError(f"Unknown model: {model_name}")


DEFAULT_GRIDS = {
    "RF": {
        "n_estimators": [300],
        "max_depth": [None, 12, 20],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5],
    },
    "XGBoost": {
        "n_estimators": [200, 350],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
        "reg_lambda": [1.0, 5.0],
    },
    "SVM": {
        "C": [1.0, 10.0, 50.0, 100.0],
        "gamma": ["scale", 0.01, 0.05, 0.1],
    },
    "SVM-RBF": {
        "C": [1.0, 10.0, 50.0, 100.0],
        "gamma": ["scale", 0.01, 0.05, 0.1],
    },
    "MLP": {
        "hidden_layer_sizes": [(64,), (128,), (128, 64)],
        "alpha": [1e-3, 1e-2, 1e-1],
    },
}


def tune_and_evaluate(
    df_clean: pd.DataFrame,
    feat_cols: list[str],
    model_name: str,
    seed: int = 42,
    param_grid: dict | None = None,
) -> dict:
    """Tune on train -> val Macro-F1 only, then evaluate once on locked test."""
    tr = df_clean[df_clean["split"] == "train"]
    va = df_clean[df_clean["split"] == "val"]
    te = df_clean[df_clean["split"] == "test"]

    X_tr, y_tr = tr[feat_cols].to_numpy(dtype=float), tr["class_id"].to_numpy(dtype=int)
    X_va, y_va = va[feat_cols].to_numpy(dtype=float), va["class_id"].to_numpy(dtype=int)
    X_te, y_te = te[feat_cols].to_numpy(dtype=float), te["class_id"].to_numpy(dtype=int)

    grid = _param_grid(param_grid or DEFAULT_GRIDS[model_name])
    best_val_f1 = -1.0
    best_model = None
    best_params = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for params in grid:
            mdl = build_model(model_name, params, seed=seed)
            mdl.fit(X_tr, y_tr)
            val_f1 = f1_score(y_va, mdl.predict(X_va), average="macro")
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model = mdl
                best_params = params

    val_pred = best_model.predict(X_va)
    test_pred = best_model.predict(X_te)

    return {
        "model": model_name,
        "val_macro_f1": round(float(f1_score(y_va, val_pred, average="macro")), 4),
        "val_oa": round(float(accuracy_score(y_va, val_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_te, test_pred, average="macro")), 4),
        "test_oa": round(float(accuracy_score(y_te, test_pred)), 4),
        "test_kappa": round(float(cohen_kappa_score(y_te, test_pred)), 4),
        "best_params": best_params,
        "fitted_model": best_model,
        "test_pred": test_pred,
    }


def run_feature_ablation(
    df_clean: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    models: list[str] | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict, dict]:
    """Benchmark classifiers across each named feature set."""
    models = models or ["RF", "SVM"]
    rows = []
    fitted = {}
    preds = {}

    for fset_name, cols in feature_sets.items():
        print(f"\nRunning feature set: {fset_name} ({len(cols)} features)")
        for mname in models:
            res = tune_and_evaluate(df_clean, cols, mname, seed=seed)
            fitted[(fset_name, mname)] = res["fitted_model"]
            preds[(fset_name, mname)] = res["test_pred"]
            rows.append({
                "feature_set": fset_name,
                "n_features": len(cols),
                "model": mname,
                "val_macro_f1": res["val_macro_f1"],
                "val_oa": res["val_oa"],
                "test_macro_f1": res["test_macro_f1"],
                "test_oa": res["test_oa"],
                "test_kappa": res["test_kappa"],
                "best_params": str(res["best_params"]),
            })
            print(
                f"  {mname:<8} | Val F1: {res['val_macro_f1']:.4f} | "
                f"Test F1: {res['test_macro_f1']:.4f} | Test OA: {res['test_oa']:.4f} | Kappa: {res['test_kappa']:.4f}"
            )

    results_df = pd.DataFrame(rows)
    return results_df, fitted, preds


def per_class_f1_table(y_true: np.ndarray, preds_by_model: dict[str, np.ndarray]) -> pd.DataFrame:
    """Build a per-class F1 comparison table across models."""
    classes = list(range(1, 8))
    data = {}
    for mname, y_pred in preds_by_model.items():
        scores = f1_score(y_true, y_pred, labels=classes, average=None)
        data[mname] = [round(float(s), 4) for s in scores] + [round(float(np.mean(scores)), 4)]
    return pd.DataFrame(data, index=SHORT_LABELS + ["Macro-F1"])


def run_spatial_leakage_experiment(
    df_clean: pd.DataFrame,
    feat_cols: list[str],
    best_params_by_model: dict[str, dict],
    spatial_results: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> pd.DataFrame:
    """Compare spatially independent block test scores vs naive random 70/15/15 splits."""
    X_all = df_clean[feat_cols].to_numpy(dtype=float)
    y_all = df_clean["class_id"].to_numpy(dtype=int)

    rows = []
    for mname, params in best_params_by_model.items():
        rand_f1s, rand_oas = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for sd in seeds:
                # 70% train, 15% val (unused here), 15% test — stratified by class only
                X_tr, X_tmp, y_tr, y_tmp = train_test_split(
                    X_all, y_all, test_size=0.30, stratify=y_all, random_state=sd
                )
                _, X_te, _, y_te = train_test_split(
                    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=sd
                )
                mdl = build_model(mname, params, seed=sd)
                mdl.fit(X_tr, y_tr)
                yp = mdl.predict(X_te)
                rand_f1s.append(f1_score(y_te, yp, average="macro"))
                rand_oas.append(accuracy_score(y_te, yp))

        sp_row = spatial_results[spatial_results["model"] == mname].iloc[0]
        sp_f1 = float(sp_row["test_macro_f1"])
        sp_oa = float(sp_row["test_oa"])
        rf1_mean, rf1_std = float(np.mean(rand_f1s)), float(np.std(rand_f1s))
        roa_mean, roa_std = float(np.mean(rand_oas)), float(np.std(rand_oas))

        rows.append({
            "model": mname,
            "spatial_test_f1": round(sp_f1, 4),
            "random_test_f1_mean": round(rf1_mean, 4),
            "random_test_f1_std": round(rf1_std, 4),
            "f1_inflation": round(rf1_mean - sp_f1, 4),
            "spatial_test_oa": round(sp_oa, 4),
            "random_test_oa_mean": round(roa_mean, 4),
            "oa_inflation": round(roa_mean - sp_oa, 4),
        })

    return pd.DataFrame(rows)


def run_class_imbalance_experiment(
    df_clean: pd.DataFrame,
    df_all: pd.DataFrame,
    feat_cols: list[str],
    best_params_by_model: dict[str, dict],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compare models trained on:
      1) Raw imbalanced Phase 1 train split (unweighted)
      2) Raw imbalanced Phase 1 train split (inverse-frequency weighted)
      3) Balanced 140/class train split
    All evaluated on the exact same locked balanced spatial test set (n = 210).
    """
    te = df_clean[df_clean["split"] == "test"]
    X_te, y_te = te[feat_cols].to_numpy(dtype=float), te["class_id"].to_numpy(dtype=int)

    # Raw Phase 1 training set (drop any non-finite pixel)
    all_finite = df_all.copy()
    all_finite[feat_cols] = all_finite[feat_cols].replace([np.inf, -np.inf], np.nan)
    all_finite = all_finite.dropna(subset=feat_cols)

    p1_tr = all_finite[(all_finite["split"] == "train") & (all_finite["phase"] == "phase1")]
    bal_tr = df_clean[df_clean["split"] == "train"]

    X_p1, y_p1 = p1_tr[feat_cols].to_numpy(dtype=float), p1_tr["class_id"].to_numpy(dtype=int)
    X_bal, y_bal = bal_tr[feat_cols].to_numpy(dtype=float), bal_tr["class_id"].to_numpy(dtype=int)
    w_p1 = compute_sample_weight("balanced", y_p1)

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mname, params in best_params_by_model.items():
            configs = [
                ("Phase1_Imbalanced (Unweighted)", X_p1, y_p1, None, None),
                ("Phase1_Imbalanced (Weighted)", X_p1, y_p1, "balanced", w_p1),
                ("Balanced (140/class)", X_bal, y_bal, None, None),
            ]
            for regime, X_tr, y_tr, cw, sw in configs:
                if regime == "Phase1_Imbalanced (Weighted)" and mname in ("RF", "SVM", "SVM-RBF"):
                    mdl = build_model(mname, params, seed=seed, class_weight="balanced")
                    mdl.fit(X_tr, y_tr)
                elif regime == "Phase1_Imbalanced (Weighted)" and mname == "XGBoost":
                    mdl = build_model(mname, params, seed=seed)
                    mdl.fit(X_tr, y_tr, sample_weight=sw)
                elif regime == "Phase1_Imbalanced (Weighted)" and mname == "MLP":
                    # MLPClassifier doesn't accept sample_weight; use balanced oversampling of P1 train
                    rng = np.random.default_rng(seed)
                    idx_os = np.concatenate([
                        rng.choice(np.where(y_tr == c)[0], size=int(np.max(np.bincount(y_tr)[1:])), replace=True)
                        for c in range(1, 8)
                    ])
                    mdl = build_model(mname, params, seed=seed)
                    mdl.fit(X_tr[idx_os], y_tr[idx_os])
                else:
                    mdl = build_model(mname, params, seed=seed)
                    mdl.fit(X_tr, y_tr)

                yp = mdl.predict(X_te)
                cls_f1 = f1_score(y_te, yp, labels=list(range(1, 8)), average=None)
                rows.append({
                    "model": mname,
                    "training_regime": regime,
                    "n_train": len(y_tr),
                    "test_macro_f1": round(float(np.mean(cls_f1)), 4),
                    "test_oa": round(float(accuracy_score(y_te, yp)), 4),
                    "f1_road": round(float(cls_f1[0]), 4),
                    "f1_turf": round(float(cls_f1[5]), 4),
                    "f1_bluff": round(float(cls_f1[6]), 4),
                })

    return pd.DataFrame(rows)


def plot_ablation_bars(
    results_df: pd.DataFrame,
    models: list[str] | None = None,
    title: str = "Sentinel-2 Feature & VIF Ablation — RF vs. SVM",
    save_fig: str | Path | None = None,
) -> None:
    """Grouped bar chart of locked Test Macro-F1 by feature set and model."""
    pivot = results_df.pivot(index="feature_set", columns="model", values="test_macro_f1")
    fset_order = list(dict.fromkeys(results_df["feature_set"]))
    model_order = models or ["RF", "SVM"]
    pivot = pivot.loc[fset_order, [m for m in model_order if m in pivot.columns]]

    palette = ["#1f78b4", "#33a02c"] if len(pivot.columns) == 2 else ["#1f78b4", "#ff7f00", "#33a02c", "#e31a1c"]
    ax = pivot.plot(kind="bar", figsize=(9.5 if len(pivot.columns) == 2 else 10.5, 4.9), width=0.62, color=palette[: len(pivot.columns)], edgecolor="white")
    ax.set_ylabel("Locked Test Macro-F1 (Spatial Blocks)")
    ax.set_xlabel("")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(max(0.0, pivot.min().min() - 0.08), min(1.0, pivot.max().max() + 0.06))
    ax.tick_params(axis="x", rotation=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Classifier", ncol=len(pivot.columns), loc="upper center", bbox_to_anchor=(0.5, 1.0))

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8.5, padding=2)

    plt.tight_layout()
    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_fig}")
    plt.show()


def plot_confusion_matrices(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    title_prefix: str = "Sentinel-2 Full + GLCM (11 Features)",
    save_fig: str | Path | None = None,
) -> None:
    """Row-normalized confusion matrices (1x2 for 2 models, 2x2 for 4) with raw counts."""
    n_models = len(preds_by_model)
    if n_models <= 2:
        fig, axes = plt.subplots(1, n_models, figsize=(6.6 * n_models, 5.6))
        axes_list = [axes] if n_models == 1 else list(axes)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5))
        axes_list = list(axes.ravel())

    classes = list(range(1, 8))

    for ax, (mname, y_pred) in zip(axes_list, preds_by_model.items()):
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        annot = np.array([[f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)" for j in range(7)] for i in range(7)])

        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=SHORT_LABELS,
            yticklabels=SHORT_LABELS,
            cbar=False,
            annot_kws={"size": 8},
            ax=ax,
        )
        f1m = f1_score(y_true, y_pred, average="macro")
        oa = accuracy_score(y_true, y_pred)
        ax.set_title(f"{mname}  (Macro-F1 = {f1m:.3f}, OA = {oa:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=28, labelsize=8.5)
        ax.tick_params(axis="y", rotation=0, labelsize=8.5)

    fig.suptitle(f"{title_prefix} — Locked Spatial Test Confusion Matrices (n = {len(y_true)})", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_fig}")
    plt.show()


def plot_permutation_importance(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feat_cols: list[str],
    model_name: str = "Best Model",
    top_n: int = 15,
    seed: int = 42,
    save_fig: str | Path | None = None,
) -> pd.DataFrame:
    """Compute and plot validation permutation importance (Macro-F1 drop)."""
    perm = permutation_importance(
        model, X_val, y_val, scoring="f1_macro", n_repeats=15, random_state=seed, n_jobs=1
    )
    imp_df = pd.DataFrame({
        "feature": feat_cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    top = imp_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#2b83ba", capsize=3)
    ax.set_xlabel("Validation Macro-F1 Decrease When Permuted")
    ax.set_title(f"Top {top_n} Permutation Feature Importances ({model_name})", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_fig}")
    plt.show()

    return imp_df


def plot_spatial_leakage_comparison(leak_df: pd.DataFrame, save_fig: str | Path | None = None) -> None:
    """Side-by-side bar chart comparing Spatial Block Test vs Naive Random Split Macro-F1."""
    x = np.arange(len(leak_df))
    w = 0.34

    fig, ax = plt.subplots(figsize=(7.6 if len(leak_df) == 2 else 8.8, 4.7))
    b1 = ax.bar(x - w / 2, leak_df["spatial_test_f1"], w, label="Spatial Block Split (50 m guard)", color="#1f78b4")
    b2 = ax.bar(
        x + w / 2,
        leak_df["random_test_f1_mean"],
        w,
        yerr=leak_df["random_test_f1_std"],
        capsize=4,
        label="Naive Random Pixel Split (5-seed mean)",
        color="#e31a1c",
        alpha=0.85,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(leak_df["model"])
    ax.set_ylabel("Test Macro-F1")
    ax.set_title("Spatial Leakage Inflation: Spatial Block vs. Naive Random Split", fontsize=12, fontweight="bold")
    ax.set_ylim(max(0.0, leak_df["spatial_test_f1"].min() - 0.10), 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    ax.bar_label(b1, fmt="%.3f", fontsize=8.5, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=8.5, padding=4)

    plt.tight_layout()
    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_fig}")
    plt.show()


def build_rs_error_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Build a standard remote-sensing error matrix table:
      Rows    = Map (Predicted) classes + Total + PA (%)
      Columns = Reference (Groundtruth) classes + Total + UA (%)
    Bottom-right cells report OA (Overall Accuracy).
    """
    labels = labels or SHORT_LABELS
    classes = list(range(1, len(labels) + 1))

    # Transpose sklearn's (true x pred) matrix so rows = Predicted, cols = Reference
    cm = confusion_matrix(y_true, y_pred, labels=classes).T
    diag = np.diag(cm)
    row_tot = cm.sum(axis=1)
    col_tot = cm.sum(axis=0)
    grand_tot = int(cm.sum())

    ua_pct = np.where(row_tot > 0, 100.0 * diag / row_tot, 0.0)
    pa_pct = np.where(col_tot > 0, 100.0 * diag / col_tot, 0.0)
    oa = float(accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro"))

    df = pd.DataFrame(cm, index=labels, columns=labels).astype(object)
    df["Total"] = row_tot
    df["UA (%)"] = [round(float(v), 2) for v in ua_pct]

    total_row = {lbl: int(col_tot[i]) for i, lbl in enumerate(labels)}
    total_row["Total"] = grand_tot
    total_row["UA (%)"] = ""

    pa_row = {lbl: round(float(pa_pct[i]), 2) for i, lbl in enumerate(labels)}
    pa_row["Total"] = "OA"
    pa_row["UA (%)"] = round(oa, 4)

    df.loc["Total"] = total_row
    df.loc["PA (%)"] = pa_row
    df.index.name = "Map (Predicted) \\ Reference"

    metrics = {
        "OA": round(oa, 4),
        "OA_pct": round(oa * 100.0, 2),
        "Kappa": round(kappa, 4),
        "Macro_F1": round(macro_f1, 4),
        "N": grand_tot,
    }
    return df, metrics


def export_rs_error_matrices(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    out_dir: str | Path,
    prefix: str = "S2_ErrorMatrix",
    labels: list[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Build and export per-model remote-sensing error matrices (with PA%, UA%, OA)
    to individual CSVs plus one combined CSV and an OA/Kappa/Macro-F1 summary CSV.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {}
    summary_rows = []
    combined_blocks = []

    for mname, y_pred in preds_by_model.items():
        em_df, met = build_rs_error_matrix(y_true, y_pred, labels=labels)
        tables[mname] = em_df

        safe = mname.replace("-", "").replace(" ", "_")
        csv_path = out_dir / f"{prefix}_{safe}.csv"
        em_df.to_csv(csv_path)
        print(f"Saved: {csv_path.name}  (OA={met['OA']:.4f}, Kappa={met['Kappa']:.4f}, Macro-F1={met['Macro_F1']:.4f})")

        summary_rows.append({"Model": mname, **met})

        # Stack into one Excel-friendly combined sheet with a model header row
        block = em_df.reset_index()
        block.insert(0, "Model", mname)
        combined_blocks.append(block)

    combined_df = pd.concat(combined_blocks, ignore_index=True)
    combined_path = out_dir / f"{prefix}_AllModels.csv"
    combined_df.to_csv(combined_path, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / f"{prefix}_OA_Kappa_Summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved: {combined_path.name} & {summary_path.name}")
    return tables, summary_df


def plot_oa_kappa_bars(
    summary_df: pd.DataFrame,
    title: str = "Overall Accuracy, Kappa Index, and Macro-F1 Across Classifiers",
    save_fig: str | Path | None = None,
) -> None:
    """Grouped bar chart comparing OA, Kappa, and Macro-F1 across models (style of Fig. 3)."""
    metrics = [m for m in ["OA", "Kappa", "Macro_F1"] if m in summary_df.columns]
    metric_labels = {"OA": "Overall Accuracy (OA)", "Kappa": "Kappa Index", "Macro_F1": "Macro-F1"}
    plot_df = summary_df.set_index("Model")[metrics].T
    plot_df.index = [metric_labels[m] for m in metrics]

    colors = ["#1f78b4", "#33a02c"] if len(plot_df.columns) == 2 else ["#4472c4", "#ed7d31", "#a5a5a5", "#ffc000"]
    ax = plot_df.plot(kind="bar", figsize=(8.2 if len(plot_df.columns) == 2 else 9.2, 4.7), width=0.58 if len(plot_df.columns) == 2 else 0.68, color=colors[: len(plot_df.columns)], edgecolor="white")
    ax.set_ylabel("Score (0–1)")
    ax.set_xlabel("")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_ylim(0.0, 1.02)
    ax.tick_params(axis="x", rotation=0, labelsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Classifier", ncol=len(plot_df.columns), loc="lower center", bbox_to_anchor=(0.5, -0.22), frameon=True)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8.5, padding=2)

    plt.tight_layout()
    if save_fig is not None:
        save_fig = Path(save_fig)
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_fig}")
    plt.show()


def _format_single_latex_matrix(
    em_df: pd.DataFrame,
    model_name: str,
    metrics: dict,
    labels: list[str],
    is_best_oa: bool = False,
) -> str:
    """Format one remote-sensing error matrix block as LaTeX rows."""
    n_cls = len(labels)
    ua_vals = [float(em_df.loc[lbl, "UA (%)"]) for lbl in labels]
    pa_vals = [float(em_df.loc["PA (%)", lbl]) for lbl in labels]
    min_ua = min(ua_vals)
    min_pa = min(pa_vals)

    short_hdrs = [lbl.replace("/", "/\\allowbreak ") for lbl in labels]
    lines = [
        f"\\multicolumn{{{n_cls + 4}}}{{c}}{{\\textbf{{{model_name}}} "
        f"(OA = {metrics['OA']:.3f}, $\\kappa$ = {metrics['Kappa']:.3f}, Macro-F1 = {metrics['Macro_F1']:.3f})}} \\\\",
        "\\toprule",
        " & \\textbf{Class} & " + " & ".join(f"\\textbf{{{h}}}" for h in short_hdrs) + " & \\textbf{Total} & \\textbf{UA (\\%)} \\\\",
        "\\midrule",
    ]

    for i, lbl in enumerate(labels):
        row_cells = []
        for j, col_lbl in enumerate(labels):
            val = int(em_df.loc[lbl, col_lbl])
            row_cells.append(f"\\textbf{{{val}}}" if i == j else str(val))

        tot = int(em_df.loc[lbl, "Total"])
        ua = float(em_df.loc[lbl, "UA (%)"])
        ua_str = f"\\textcolor{{red}}{{\\textbf{{{ua:.2f}}}}}" if ua == min_ua else f"{ua:.2f}"
        prefix = f"\\multirow{{{n_cls + 2}}}{{*}}{{\\rotatebox[origin=c]{{90}}{{\\textbf{{Map (Predicted)}}}}}}" if i == 0 else ""
        lines.append(f"{prefix} & {lbl} & " + " & ".join(row_cells) + f" & {tot} & {ua_str} \\\\")

    # Total row
    tot_cells = [str(int(em_df.loc["Total", col_lbl])) for col_lbl in labels]
    grand = int(em_df.loc["Total", "Total"])
    lines.append("\\midrule")
    lines.append(" & \\textbf{Total} & " + " & ".join(tot_cells) + f" & \\textbf{{{grand}}} & \\\\")

    # PA (%) row + highlighted OA cell
    pa_cells = []
    for col_lbl in labels:
        pa = float(em_df.loc["PA (%)", col_lbl])
        pa_cells.append(f"\\textcolor{{red}}{{\\textbf{{{pa:.2f}}}}}" if pa == min_pa else f"{pa:.2f}")
    oa_cell_color = "\\cellcolor{yellow!35}" if is_best_oa else "\\cellcolor{green!12}"
    oa_str = f"{oa_cell_color}\\textbf{{{metrics['OA']:.3f}}}"
    lines.append(" & \\textbf{PA (\\%)} & " + " & ".join(pa_cells) + f" & \\textbf{{OA}} & {oa_str} \\\\")
    lines.append("\\bottomrule")
    return "\n".join(lines)


def export_rs_error_matrices_latex(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    out_tex: str | Path,
    sensor_label: str = "Sentinel-2 (10 m, Full + GLCM 27 Features)",
    labels: list[str] | None = None,
) -> str:
    """
    Export publication-ready Overleaf LaTeX tables (Tables 1 & 2 style) for all
    classifiers with Reference/Map headers, bold diagonals, lowest PA/UA in red,
    and best OA highlighted.
    """
    labels = labels or SHORT_LABELS
    n_cls = len(labels)
    col_spec = "c l " + "r " * n_cls + "r r"

    matrices = {}
    metrics_map = {}
    for mname, y_pred in preds_by_model.items():
        matrices[mname], metrics_map[mname] = build_rs_error_matrix(y_true, y_pred, labels=labels)

    best_oa = max(m["OA"] for m in metrics_map.values())
    model_names = list(preds_by_model.keys())

    # Group models in pairs (2 models per table: e.g., RF+XGBoost and SVM-RBF+MLP)
    groups = [model_names[i : i + 2] for i in range(0, len(model_names), 2)]

    preamble_note = (
        "% Required packages in your Overleaf preamble:\n"
        "% \\usepackage{booktabs, multirow, graphicx}\n"
        "% \\usepackage[table]{xcolor}  % enables \\cellcolor without xcolor option clash\n\n"
    )
    table_blocks = []

    for t_idx, grp in enumerate(groups, start=1):
        grp_title = " and ".join(grp)
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            f"\\caption{{Error matrices (Reference vs.\\ Predicted) for {grp_title} on the locked spatially independent test set ($n = {len(y_true)}$, 30/class) using {sensor_label}. Lowest class PA/UA per model highlighted in red; highest OA highlighted in yellow.}}",
            f"\\label{{tab:error_matrix_{t_idx}}}",
            "\\resizebox{\\textwidth}{!}{%",
            f"\\begin{{tabular}}{{{col_spec}}}",
            f"\\multicolumn{{{n_cls + 4}}}{{c}}{{\\textbf{{Reference (Groundtruth)}}}} \\\\[3pt]",
        ]
        for b_idx, mname in enumerate(grp):
            if b_idx > 0:
                lines.append("\\addlinespace[10pt]")
            lines.append(
                _format_single_latex_matrix(
                    matrices[mname],
                    mname,
                    metrics_map[mname],
                    labels,
                    is_best_oa=(metrics_map[mname]["OA"] == best_oa),
                )
            )
        lines.extend([
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ])
        table_blocks.append("\n".join(lines))

    tex_str = preamble_note + "\n\n".join(table_blocks) + "\n"
    out_tex = Path(out_tex)
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(tex_str, encoding="utf-8")
    print(f"Saved Overleaf LaTeX tables: {out_tex}")
    return tex_str


FIXED_MODEL_SETTINGS = {
    "RF": "n_estimators=300, criterion='gini', bootstrap=True, random_state=42",
    "XGBoost": "objective='multi:softprob', subsample=0.8, colsample_bytree=0.8, eval_metric='mlogloss', random_state=42",
    "SVM": "StandardScaler (fit on train), kernel='rbf', probability=True, random_state=42",
    "SVM-RBF": "StandardScaler (fit on train), kernel='rbf', probability=True, random_state=42",
    "MLP": "StandardScaler (fit on train), activation='relu', solver='adam', max_iter=600, random_state=42",
}


def export_hyperparameter_table(
    ablation_df: pd.DataFrame,
    out_dir: str | Path,
    models: list[str] | None = None,
    primary_fset: str = "Full + GLCM (7+2+2=11)",
    prefix: str = "S2_Hyperparameters",
) -> pd.DataFrame:
    """Export hyperparameter search grid and validation-selected optima to CSV, LaTeX, and Markdown."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = models or ["RF", "SVM"]

    all_fsets = list(dict.fromkeys(ablation_df["feature_set"]))
    if primary_fset not in all_fsets:
        primary_fset = all_fsets[0]
    spec_candidates = [f for f in all_fsets if f.startswith("Spectral (")]
    secondary_fset = spec_candidates[0] if spec_candidates else all_fsets[0]

    rows = []
    for mname in models:
        sub = ablation_df[ablation_df["model"] == mname]
        if sub.empty:
            continue
        grid = DEFAULT_GRIDS[mname]
        prim_row = sub[sub["feature_set"] == primary_fset].iloc[0]
        prim_params = ast.literal_eval(prim_row["best_params"])

        spec_sub = sub[sub["feature_set"] == secondary_fset]
        spec_params = ast.literal_eval(spec_sub.iloc[0]["best_params"]) if not spec_sub.empty else {}

        grid_str = "; ".join(f"{k}: {v}" for k, v in grid.items())
        prim_str = ", ".join(f"{k}={v}" for k, v in prim_params.items())
        spec_str = ", ".join(f"{k}={v}" for k, v in spec_params.items())
        n_configs = int(np.prod([len(v) for v in grid.values()]))

        rows.append({
            "Model": mname,
            "Grid_Size": n_configs,
            "Tuned_Search_Grid": grid_str,
            f"Best ({primary_fset})": prim_str,
            f"Best ({secondary_fset})": spec_str,
            "Fixed_Settings": FIXED_MODEL_SETTINGS.get(mname, "random_state=42"),
        })

    hp_df = pd.DataFrame(rows)
    prim_col = f"Best ({primary_fset})"
    sec_col = f"Best ({secondary_fset})"

    # 1. CSV export
    csv_path = out_dir / f"{prefix}.csv"
    hp_df.to_csv(csv_path, index=False)

    # 2. GitHub README Markdown export
    md_lines = [
        "### Model Hyperparameter Search Space & Selected Settings",
        "",
        "All models were tuned strictly by maximizing **validation Macro-F1** (`train = 980`, `val = 210`; locked spatial `test = 210` untouched during tuning).",
        "",
        f"| Model | Configs | Search Grid | `{prim_col}` | `{sec_col}` | Fixed Settings |",
        "| :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
    for _, r in hp_df.iterrows():
        md_lines.append(
            f"| **{r['Model']}** | {r['Grid_Size']} | `{r['Tuned_Search_Grid']}` | "
            f"`{r[prim_col]}` | `{r[sec_col]}` | {r['Fixed_Settings']} |"
        )
    md_path = out_dir / f"{prefix}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 3. Overleaf LaTeX export
    def _esc(s: str) -> str:
        return str(s).replace("_", "\\_").replace("'", "")

    tex_lines = [
        "% Required preamble packages: booktabs, array",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        f"\\caption{{Hyperparameter search grids and validation-selected configurations (selected strictly on validation Macro-F1; $n_{{\\text{{train}}}}=980$, $n_{{\\text{{val}}}}=210$).}}",
        f"\\label{{tab:{prefix.lower()}}}",
        "\\begin{tabular}{@{}l c p{3.6cm} p{3.2cm} p{3.4cm}@{}}",
        "\\toprule",
        f"\\textbf{{Model}} & \\textbf{{\\#}} & \\textbf{{Search Grid}} & \\textbf{{Selected ({_esc(primary_fset)})}} & \\textbf{{Fixed Settings}} \\\\",
        "\\midrule",
    ]
    for _, r in hp_df.iterrows():
        tex_lines.append(
            f"\\textbf{{{_esc(r['Model'])}}} & {r['Grid_Size']} & {_esc(r['Tuned_Search_Grid'])} & "
            f"{_esc(r[prim_col])} & {_esc(r['Fixed_Settings'])} \\\\"
        )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    tex_path = out_dir / f"{prefix}.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    print(f"Saved hyperparameter tables: {csv_path.name}, {md_path.name}, {tex_path.name}")
    return hp_df

