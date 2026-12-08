"""
crash_engine.py - ATI Aquaculture Tank Crash Prediction Model (engine)

Predicts good vs bad tank crashes using water chemistry data from the
Hatchery_Robbot_analyzed Google Sheet. Prioritizes interpretability
(SHAP values) to identify chemical drivers of crash quality.

Used by src.analysis (the public Streamlit-facing API). Don't run this
module directly — call src.analysis.run_crash_analysis() instead.
"""

import os
import sys
import json

from . import config as _robbot_config

# Dependency check (informational; setup.sh installs everything via requirements.txt)
_MISSING = []
for _pkg, _import in [
    ("pandas", "pandas"), ("scikit-learn", "sklearn"), ("xgboost", "xgboost"),
    ("shap", "shap"), ("seaborn", "seaborn"), ("matplotlib", "matplotlib"),
    ("numpy", "numpy"), ("gspread", "gspread"), ("google-auth", "google.oauth2"),
]:
    try:
        __import__(_import)
    except ImportError:
        _MISSING.append(_pkg)
if _MISSING:
    raise ImportError(
        f"Missing packages: {', '.join(_MISSING)}. "
        f"Run setup.sh (or: pip install -r requirements.txt) to install dependencies."
    )

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import gspread
from google.oauth2.service_account import Credentials
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from xgboost import XGBClassifier
import shap
import base64
import io
import webbrowser
from datetime import datetime
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

# =============================================================================
# CONSTANTS
# =============================================================================
TAB_ANALYZED = _robbot_config.TAB_ANALYZED
GOOGLE_SCOPES = _robbot_config.GOOGLE_SCOPES

ID_COLUMNS = ["Sample ID", "ATI Tank ID number", "ATI Analysis ID Number"]
TARGET_COLUMN = "Run Quality"
CATEGORICAL_COLUMN = "Water Types Submitted"

ELEMENT_FEATURES = [
    "Salinity", "Carbonate_hardness", "Chloride", "Sodium", "Magnesium",
    "Sulfur", "Calcium", "Potassium", "Bromine", "Strontium", "Boron",
    "Fluorine", "Lithium", "Silicon", "Iodine", "Barium", "Molybdenum",
    "Nickel", "Rubidium", "Manganese", "Arsenic", "Beryllium", "Chrome",
    "Cobalt", "Iron", "Copper", "Selenium", "Silver", "Vanadium", "Zinc",
    "Tin", "Nitrate", "Phosphorus", "Phosphate", "Aluminium", "Antimony",
    "Bismuth", "Lead", "Cadmium", "Lanthanum", "Thallium", "Zirconium",
    "Germanium", "Gallium", "Neodym", "Niobium", "Titanium", "Tungsten",
    "Mercury", "Tellur"
]

# Default location to write generated reports / PNGs. The Streamlit caller
# overrides this per-run via run_pipeline(output_dir=...).
PLOT_DIR = _robbot_config.REPORTS_DIR


# =============================================================================
# GOOGLE SHEETS AUTH (uses central config from src.config)
# =============================================================================
def get_gspread_client():
    """Authenticate with Google Sheets using the bundled service account JSON."""
    creds_path = _robbot_config.get_credentials_path()
    if not os.path.exists(creds_path):
        print(f"ERROR: Credentials file not found at: {creds_path}")
        print("       Drop credentials.json into the credentials/ folder.")
        return None
    try:
        credentials = Credentials.from_service_account_file(
            creds_path, scopes=GOOGLE_SCOPES
        )
        return gspread.authorize(credentials)
    except Exception as e:
        print(f"ERROR: Google authentication failed: {e}")
        return None


# =============================================================================
# DATA LOADING
# =============================================================================
def fetch_analyzed_data():
    """Fetch data from the Hatchery_Robbot_analyzed tab of the shared sheet."""
    client = get_gspread_client()
    if client is None:
        return None

    spreadsheet_id = _robbot_config.SHARED_SPREADSHEET_ID

    try:
        spreadsheet = client.open_by_key(spreadsheet_id)
        print(f"Connected to: {spreadsheet.title}")

        worksheet = spreadsheet.worksheet(TAB_ANALYZED)
        records = worksheet.get_all_records()

        if not records:
            print(f"ERROR: No data found in {TAB_ANALYZED} tab.")
            return None

        df = pd.DataFrame(records)
        print(f"Fetched {len(df)} rows from {TAB_ANALYZED}")
        return df

    except gspread.WorksheetNotFound:
        print(f"ERROR: Tab '{TAB_ANALYZED}' not found. Run robbot.py to sync data first.")
        return None
    except Exception as e:
        print(f"ERROR: Could not fetch data: {e}")
        return None


# =============================================================================
# PREPROCESSING
# =============================================================================
def preprocess_data(df):
    """
    Clean, encode, and prepare features and target.

    Returns:
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Run Quality target (0-3)
        feature_names (list[str]): Feature column names
        water_type_series (pd.Series|None): Water type labels aligned to X/y
        meta (pd.DataFrame|None): Sample identifiers aligned to X/y
        Returns (None, None, None, None, None) if insufficient data.
    """
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    df_clean = df.copy()

    # Convert Run Quality to numeric, drop invalid
    df_clean[TARGET_COLUMN] = pd.to_numeric(
        df_clean[TARGET_COLUMN].astype(str).str.strip(), errors='coerce'
    )
    df_clean = df_clean.dropna(subset=[TARGET_COLUMN])

    if len(df_clean) == 0:
        print("ERROR: No rows have a valid Run Quality value.")
        return None, None, None, None, None

    # Keep Run Quality as 4-class target (0, 1, 2, 3)
    y = df_clean[TARGET_COLUMN].astype(int).clip(0, 3)

    print(f"\nTarget distribution (Run Quality scores):")
    for score in range(4):
        count = (y == score).sum()
        if count > 0:
            print(f"  Run Quality {score}: {count} samples")
    print(f"  Total samples: {len(y)}")

    if len(y) < 10:
        print("\nERROR: Fewer than 10 labeled samples. Cannot train a model.")
        return None, None, None, None, None

    if y.nunique() < 2:
        print("\nERROR: Only one Run Quality score present. Need at least 2 different scores.")
        return None, None, None, None, None

    # Convert element columns to numeric (handle European comma decimals)
    for col in ELEMENT_FEATURES:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(
                df_clean[col].astype(str).str.replace(',', '.', regex=False),
                errors='coerce'
            )

    # Fill NaN with 0 (below detection limit)
    element_cols_present = [c for c in ELEMENT_FEATURES if c in df_clean.columns]
    df_clean[element_cols_present] = df_clean[element_cols_present].fillna(0)

    # One-hot encode Water Types
    water_type_cols = []
    if CATEGORICAL_COLUMN in df_clean.columns:
        # Only encode non-empty values
        df_clean[CATEGORICAL_COLUMN] = df_clean[CATEGORICAL_COLUMN].astype(str).str.strip()
        non_empty = df_clean[CATEGORICAL_COLUMN].replace('', np.nan).dropna().nunique()
        if non_empty > 1:
            dummies = pd.get_dummies(
                df_clean[CATEGORICAL_COLUMN], prefix='WaterType', drop_first=True
            )
            # Convert boolean columns to int
            dummies = dummies.astype(int)
            water_type_cols = list(dummies.columns)
            df_clean = pd.concat([df_clean, dummies], axis=1)
            print(f"\nWater Types encoded: {non_empty} categories")

    # Remove near-zero-variance features (>95% same value)
    candidate_features = element_cols_present + water_type_cols
    retained_features = []
    dropped_features = []
    for col in candidate_features:
        if col in df_clean.columns:
            most_common_frac = df_clean[col].value_counts(normalize=True).iloc[0]
            if most_common_frac < 0.95:
                retained_features.append(col)
            else:
                dropped_features.append(col)

    if dropped_features:
        print(f"\nDropped {len(dropped_features)} near-zero-variance features:")
        for col in dropped_features[:10]:
            print(f"    {col}")
        if len(dropped_features) > 10:
            print(f"    ... and {len(dropped_features) - 10} more")

    print(f"\nRetained {len(retained_features)} features for modeling.")

    X = df_clean[retained_features].copy().reset_index(drop=True)
    y = y.reset_index(drop=True)

    # Preserve water type labels for per-type reporting in combined mode
    water_type_series = None
    if CATEGORICAL_COLUMN in df_clean.columns:
        water_type_series = (
            df_clean[CATEGORICAL_COLUMN].astype(str).str.strip()
            .reset_index(drop=True)
        )

    # Keep sample identifiers aligned with X/y for optional focus comparison
    meta_cols = {}
    for col in ID_COLUMNS + [CATEGORICAL_COLUMN]:
        if col in df_clean.columns:
            meta_cols[col] = (
                df_clean[col].astype(str).str.strip().reset_index(drop=True)
            )
    meta_cols[TARGET_COLUMN] = y.astype(int).reset_index(drop=True)
    meta = pd.DataFrame(meta_cols)

    return X, y, retained_features, water_type_series, meta


# =============================================================================
# MODEL TRAINING
# =============================================================================
def _rf_template(n_samples):
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=min(6, max(2, n_samples // 10)),
        min_samples_leaf=max(1, n_samples // 20),
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )


def _xgb_template(n_samples):
    return XGBClassifier(
        n_estimators=200,
        max_depth=min(6, max(2, n_samples // 10)),
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        eval_metric='mlogloss',
        verbosity=0,
    )


def _cv_evaluate(model_factory, X, y, feature_names, cv, sample_weight=None,
                 top_k=5):
    """
    One stratified CV pass: fold scores, out-of-fold predictions, and how often
    each feature lands in that fold's top-k importances.
    """
    classes = sorted(y.unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n = len(y)
    oof_pred = np.full(n, -1, dtype=int)
    oof_proba = np.zeros((n, len(classes)), dtype=float)
    fold_acc, fold_auc = [], []
    top_counts = {name: 0 for name in feature_names}

    y_arr = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)
    X_values = X

    for train_idx, test_idx in cv.split(X_values, y_arr):
        model = model_factory()
        X_train, X_test = X_values.iloc[train_idx], X_values.iloc[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]

        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight[train_idx]
        model.fit(X_train, y_train, **fit_kwargs)

        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)
        oof_pred[test_idx] = pred

        # Align proba columns to global class order (handles missing class in fold)
        model_classes = list(model.classes_)
        for local_j, cls in enumerate(model_classes):
            oof_proba[test_idx, class_to_idx[int(cls)]] = proba[:, local_j]

        fold_acc.append(accuracy_score(y_test, pred))
        try:
            # Need at least 2 classes in the fold for AUC
            if len(np.unique(y_test)) >= 2 and proba.shape[1] >= 2:
                fold_auc.append(
                    roc_auc_score(
                        y_test, proba,
                        multi_class="ovr",
                        labels=model_classes,
                        average="macro",
                    )
                )
            else:
                fold_auc.append(np.nan)
        except ValueError:
            fold_auc.append(np.nan)

        if hasattr(model, "feature_importances_"):
            order = np.argsort(model.feature_importances_)[::-1][:top_k]
            for idx in order:
                top_counts[feature_names[idx]] += 1

    fold_acc = np.asarray(fold_acc, dtype=float)
    fold_auc = np.asarray(fold_auc, dtype=float)
    auc_mean = float(np.nanmean(fold_auc)) if np.any(~np.isnan(fold_auc)) else 0.0
    auc_std = float(np.nanstd(fold_auc)) if np.any(~np.isnan(fold_auc)) else 0.0
    # Keep a finite array for .mean() callers (NaN folds → auc_mean placeholder)
    auc_for_mean = fold_auc.copy()
    auc_for_mean[np.isnan(auc_for_mean)] = auc_mean

    cm = confusion_matrix(y_arr, oof_pred, labels=classes)
    n_folds = cv.get_n_splits()
    stability = sorted(
        (
            {
                "name": name,
                "top_k_hits": int(hits),
                "top_k_rate": float(hits) / float(n_folds),
            }
            for name, hits in top_counts.items()
            if hits > 0
        ),
        key=lambda r: (-r["top_k_hits"], r["name"]),
    )

    return {
        "acc": fold_acc,
        "auc": auc_for_mean,
        "auc_mean": auc_mean,
        "auc_std": auc_std,
        "oof_pred": oof_pred,
        "oof_proba": oof_proba,
        "confusion_matrix": cm,
        "confusion_labels": classes,
        "driver_stability": stability[:15],
        "n_folds": n_folds,
    }


def train_models(X, y, feature_names):
    """
    Train Random Forest and XGBoost with cross-validation.

    The model with the higher mean ROC AUC is selected as the primary model
    for SHAP analysis and reporting. Both models' scores are retained for
    comparison. Also stores out-of-fold confusion and top-driver stability for
    the winning model.
    """
    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    n_samples = len(y)
    n_classes = y.nunique()
    min_class_count = int(y.value_counts().min())
    underpowered = min_class_count < 5 or n_samples < 30

    # Adaptive CV folds
    if min_class_count < 5:
        n_folds = 2
        print(f"\nWARNING: Very small dataset ({n_samples} samples, "
              f"minority class: {min_class_count}).")
        print(f"Using {n_folds}-fold CV. Results will have high variance.")
    elif n_samples < 30:
        n_folds = 3
        print(f"\nSmall dataset ({n_samples} samples). Using {n_folds}-fold CV.")
    else:
        n_folds = 5

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    # --- Random Forest ---
    print(f"\nTraining Random Forest ({n_folds}-fold stratified CV)...")
    rf_cv = _cv_evaluate(
        lambda: _rf_template(n_samples), X, y, feature_names, cv
    )
    rf = _rf_template(n_samples)
    rf.fit(X, y)
    rf_acc, rf_auc = rf_cv["acc"], rf_cv["auc"]

    print(f"  Accuracy:  {rf_acc.mean():.3f} (+/- {rf_acc.std():.3f})")
    print(f"  ROC AUC:   {rf_cv['auc_mean']:.3f} (+/- {rf_cv['auc_std']:.3f})")

    # --- XGBoost ---
    print(f"\nTraining XGBoost ({n_folds}-fold stratified CV)...")
    class_counts = y.value_counts()
    total = len(y)
    sample_weights = y.map(
        lambda c: total / (n_classes * class_counts[c])
    ).to_numpy()

    xgb_cv = _cv_evaluate(
        lambda: _xgb_template(n_samples),
        X, y, feature_names, cv,
        sample_weight=sample_weights,
    )
    xgb = _xgb_template(n_samples)
    xgb.fit(X, y, sample_weight=sample_weights)
    xgb_acc, xgb_auc = xgb_cv["acc"], xgb_cv["auc"]

    print(f"  Accuracy:  {xgb_acc.mean():.3f} (+/- {xgb_acc.std():.3f})")
    print(f"  ROC AUC:   {xgb_cv['auc_mean']:.3f} (+/- {xgb_cv['auc_std']:.3f})")

    # --- Pick best model by AUC ---
    rf_mean_auc = rf_cv["auc_mean"]
    xgb_mean_auc = xgb_cv["auc_mean"]

    if xgb_mean_auc > rf_mean_auc:
        best_name = "XGBoost"
        best_model = xgb
        best_acc = xgb_acc
        best_auc = xgb_auc
        best_cv = xgb_cv
    else:
        best_name = "Random Forest"
        best_model = rf
        best_acc = rf_acc
        best_auc = rf_auc
        best_cv = rf_cv

    print(f"\n  >>> Best model: {best_name} "
          f"(AUC {best_cv['auc_mean']:.3f} vs "
          f"{min(rf_mean_auc, xgb_mean_auc):.3f})")

    return {
        "rf_model": rf, "rf_acc": rf_acc, "rf_auc": rf_auc,
        "xgb_model": xgb, "xgb_acc": xgb_acc, "xgb_auc": xgb_auc,
        "best_name": best_name,
        "best_model": best_model,
        "best_acc": best_acc,
        "best_auc": best_auc,
        "feature_names": feature_names,
        "class_labels": sorted(y.unique().tolist()),
        "X": X,
        "y": y,
        "confusion_matrix": best_cv["confusion_matrix"],
        "confusion_labels": best_cv["confusion_labels"],
        "driver_stability": best_cv["driver_stability"],
        "n_folds": best_cv["n_folds"],
        "underpowered": underpowered,
        "min_class_count": min_class_count,
    }


# =============================================================================
# SHAP ANALYSIS
# =============================================================================
def compute_shap_values(results):
    """Compute SHAP values for the best model (one array per Run Quality class)."""
    print("\n" + "=" * 60)
    print("SHAP ANALYSIS")
    print("=" * 60)

    X = results['X']

    def normalize_shap(raw):
        """Return a list of (n_samples, n_features) arrays, one per class."""
        if isinstance(raw, list):
            return raw
        if isinstance(raw, np.ndarray) and raw.ndim == 3:
            return [raw[:, :, i] for i in range(raw.shape[2])]
        return [raw]  # binary / single-output fallback

    best = results['best_name']
    print(f"\nComputing SHAP values for {best}...")
    explainer = shap.TreeExplainer(results['best_model'])
    results['best_shap_values'] = normalize_shap(explainer.shap_values(X))

    return results


# =============================================================================
# VISUALIZATIONS
# =============================================================================
def plot_feature_importance(results, suffix=""):
    """Bar plot of top 15 features by mean |SHAP| (best model)."""
    print("\nGenerating feature importance plot...")

    feature_names = results['feature_names']
    rf_importance = np.mean([np.abs(s).mean(axis=0) for s in results['best_shap_values']], axis=0)

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': rf_importance,
    })
    importance_df = importance_df.sort_values('Importance', ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 8))
    x = np.arange(len(importance_df))

    ax.barh(x, importance_df['Importance'], color='#4CAF50')

    ax.set_yticks(x)
    ax.set_yticklabels(importance_df['Feature'])
    ax.invert_yaxis()
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title('Top 15 Features Driving Crash Quality\n(Higher = More Influential)')
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, f"crash_feature_importance{suffix}.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")

    return importance_df


def plot_shap_summary(results, suffix=""):
    """SHAP beeswarm summary plots — one per Run Quality score (Random Forest)."""
    print("\nGenerating SHAP summary plots (one per Run Quality score)...")

    rf_shap_list = results['best_shap_values']
    class_labels = results['class_labels']

    for cls_idx, shap_vals in enumerate(rf_shap_list):
        rq_score = class_labels[cls_idx]
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_vals,
            results['X'],
            feature_names=results['feature_names'],
            show=False,
            max_display=15,
        )
        plt.title(f"SHAP Summary — Run Quality {rq_score}: What drives this score?")
        plt.tight_layout()

        path = os.path.join(PLOT_DIR, f"crash_shap_summary_rq{rq_score}{suffix}.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close('all')
        print(f"  Saved: {path}")


def plot_correlation_heatmap(results, importance_df, suffix=""):
    """Correlation heatmap of top features."""
    print("\nGenerating correlation heatmap...")

    top_features = importance_df['Feature'].head(12).tolist()
    # Only use features that exist in X
    top_features = [f for f in top_features if f in results['X'].columns]

    if len(top_features) < 2:
        print("  Not enough features for correlation heatmap. Skipping.")
        return

    corr_matrix = results['X'][top_features].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Between Top Crash-Driving Features")
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, f"crash_correlation_heatmap{suffix}.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


# =============================================================================
# NEW VISUALIZATIONS FOR HTML REPORT
# =============================================================================
def _fig_to_base64(fig):
    """Convert a matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=180, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def _apply_chart_style():
    """Apply a clean, professional matplotlib style for all report charts."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Arial', 'Helvetica', 'sans-serif'],
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
    })


# -- Report chart builders (return matplotlib Figure objects) -----------------

_PALETTE = {
    'primary': '#1B4F72',
    'accent': '#2E86C1',
    'success': '#1E8449',
    'warning': '#D4AC0D',
    'danger': '#C0392B',
    'neutral': '#566573',
    'rq_colors': ['#C0392B', '#E67E22', '#F1C40F', '#27AE60'],
}


def _create_distribution_chart(results):
    """Bar chart of sample counts per Run Quality score."""
    _apply_chart_style()
    y = results['y']
    counts = y.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(
        [f"RQ {i}" for i in counts.index],
        counts.values,
        color=[_PALETTE['rq_colors'][i] for i in counts.index],
        width=0.55, edgecolor='white', linewidth=1.2,
    )
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                str(val), ha='center', va='bottom', fontweight='bold', fontsize=12)
    ax.set_ylabel('Samples')
    ax.set_title('Sample Distribution by Run Quality')
    ax.set_ylim(0, max(counts.values) * 1.25)
    plt.tight_layout()
    return fig


def _create_importance_chart(results):
    """Horizontal bar chart of top 15 features by mean |SHAP|."""
    _apply_chart_style()
    feat_names = results['feature_names']
    rf_importance = np.mean(
        [np.abs(s).mean(axis=0) for s in results['best_shap_values']], axis=0)
    imp_df = pd.DataFrame({'Feature': feat_names, 'Importance': rf_importance})
    imp_df = imp_df.sort_values('Importance', ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(
        imp_df['Feature'], imp_df['Importance'],
        color=_PALETTE['accent'], height=0.6, edgecolor='white', linewidth=0.8,
    )
    # Highlight top 3
    for bar in list(bars)[-3:]:
        bar.set_color(_PALETTE['primary'])
    ax.set_xlabel('Mean |SHAP Value|  (higher = more influential)')
    ax.set_title('Top Chemical Drivers of Run Quality')
    plt.tight_layout()
    return fig


def _create_box_plots(results, importance_df):
    """Individual box plots of top chemicals across Run Quality scores."""
    _apply_chart_style()
    X = results['X']
    y = results['y']
    top_features = [f for f in importance_df['Feature'].head(8) if f in X.columns]
    if not top_features:
        return None

    n = len(top_features)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    rq_scores = sorted(y.unique())
    for i, feat in enumerate(top_features):
        ax = axes[i]
        data_by_rq = [X.loc[y == rq, feat].values for rq in rq_scores]
        bp = ax.boxplot(
            data_by_rq, labels=[f"RQ{rq}" for rq in rq_scores],
            patch_artist=True, widths=0.5,
            medianprops={'color': 'white', 'linewidth': 1.5},
        )
        for patch, rq in zip(bp['boxes'], rq_scores):
            patch.set_facecolor(_PALETTE['rq_colors'][rq])
            patch.set_alpha(0.8)
        ax.set_title(feat, fontweight='bold', fontsize=11)
        ax.tick_params(axis='x', labelsize=9)
    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle('Chemical Levels by Run Quality Score', fontsize=14,
                 fontweight='bold', y=1.01)
    plt.tight_layout()
    return fig


def _capture_shap_plot(shap_vals, X, feature_names, rq_score):
    """Render a SHAP beeswarm plot and return the figure."""
    _apply_chart_style()
    fig = plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, X, feature_names=feature_names,
                      show=False, max_display=15)
    plt.title(f"Run Quality {rq_score} — Chemical Impact Breakdown",
              fontweight='bold', pad=12)
    plt.tight_layout()
    return fig


def _create_correlation_heatmap(results, importance_df):
    """Correlation heatmap of top features."""
    _apply_chart_style()
    top_feats = [f for f in importance_df['Feature'].head(12)
                 if f in results['X'].columns]
    if len(top_feats) < 2:
        return None
    corr_matrix = results['X'][top_feats].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, square=True, linewidths=0.8, ax=ax,
        cbar_kws={'shrink': 0.8, 'label': 'Correlation'},
        annot_kws={'size': 9},
    )
    ax.set_title("Correlation Between Top Chemical Drivers", fontweight='bold', pad=14)
    plt.tight_layout()
    return fig


def _create_pdp_plots(results, importance_df):
    """Partial Dependence Plots for top chemicals — shows the direct effect
    of increasing a chemical on the predicted Run Quality score."""
    _apply_chart_style()
    X = results['X']
    y = results['y']
    model = results['best_model']
    class_labels = results['class_labels']
    top_features = [f for f in importance_df['Feature'].head(6) if f in X.columns]
    if not top_features:
        return None

    n = len(top_features)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    # For multi-class, compute expected RQ as weighted sum of class probabilities
    for i, feat in enumerate(top_features):
        ax = axes[i]
        feat_idx = list(X.columns).index(feat)
        feat_vals = np.sort(X[feat].unique())
        # Create a grid of ~50 points across the feature range
        grid = np.linspace(feat_vals.min(), feat_vals.max(), min(50, len(feat_vals)))

        expected_rq = []
        for val in grid:
            X_temp = X.copy()
            X_temp.iloc[:, feat_idx] = val
            probs = model.predict_proba(X_temp)
            # Expected RQ = sum(class_label * mean_probability)
            avg_probs = probs.mean(axis=0)
            exp = sum(cl * p for cl, p in zip(class_labels, avg_probs))
            expected_rq.append(exp)

        ax.plot(grid, expected_rq, color=_PALETTE['primary'], linewidth=2.5)
        ax.fill_between(grid, expected_rq, alpha=0.08, color=_PALETTE['accent'])

        # Add rug plot showing actual data points
        ax.plot(X[feat].values, np.full(len(X), min(expected_rq)),
                '|', color=_PALETTE['neutral'], alpha=0.3, markersize=6)

        ax.set_xlabel(feat, fontweight='bold')
        ax.set_ylabel('Expected Run Quality')
        ax.set_title(feat, fontweight='bold', fontsize=11)
        ax.tick_params(labelsize=9)

    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle('Partial Dependence: How Each Chemical Affects Run Quality',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    return fig


def _create_model_agreement_chart(results, importance_df):
    """Heatmap showing which chemicals both RF and XGBoost agree are important."""
    _apply_chart_style()
    X = results['X']
    feat_names = results['feature_names']
    top_features = importance_df['Feature'].head(12).tolist()

    # RF importance from built-in feature_importances_
    rf_imp = results['rf_model'].feature_importances_
    rf_df = pd.DataFrame({'Feature': feat_names, 'RF': rf_imp})
    rf_df['RF'] = rf_df['RF'] / rf_df['RF'].max()  # normalize to 0-1

    # XGBoost importance
    xgb_imp = results['xgb_model'].feature_importances_
    xgb_df = pd.DataFrame({'Feature': feat_names, 'XGBoost': xgb_imp})
    xgb_df['XGBoost'] = xgb_df['XGBoost'] / xgb_df['XGBoost'].max()

    merged = rf_df.merge(xgb_df, on='Feature')
    merged = merged[merged['Feature'].isin(top_features)]
    merged['Average'] = (merged['RF'] + merged['XGBoost']) / 2
    merged = merged.sort_values('Average', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    y_pos = np.arange(len(merged))
    bar_height = 0.35

    bars_rf = ax.barh(y_pos - bar_height / 2, merged['RF'], bar_height,
                      label='Random Forest', color=_PALETTE['accent'],
                      edgecolor='white', linewidth=0.8)
    bars_xgb = ax.barh(y_pos + bar_height / 2, merged['XGBoost'], bar_height,
                       label='XGBoost', color=_PALETTE['success'],
                       edgecolor='white', linewidth=0.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(merged['Feature'])
    ax.set_xlabel('Relative Importance (normalized)')
    ax.set_title('Model Agreement: Do Both Models Agree on Key Drivers?')
    ax.legend(loc='lower right', frameon=True, fancybox=True)

    # Mark strong agreement
    for j, (_, row) in enumerate(merged.iterrows()):
        diff = abs(row['RF'] - row['XGBoost'])
        if diff < 0.15 and row['Average'] > 0.3:
            ax.text(max(row['RF'], row['XGBoost']) + 0.02, j,
                    '\u2713', fontsize=14, color=_PALETTE['success'],
                    va='center', fontweight='bold')

    plt.tight_layout()
    return fig


def _create_salinity_chart(results, conclusions):
    """Two-panel salinity visualisation:
    Left  – strip/jitter plot of salinity values coloured by Run Quality
    Right – stacked bar chart showing outcome distribution per PSU category
    """
    _apply_chart_style()
    sal = conclusions.get('salinity')
    if sal is None:
        return None

    X = results['X']
    y = results['y']
    if 'Salinity' not in X.columns:
        return None

    sal_vals = X['Salinity'].values
    rq_vals = y.values.astype(int)
    rq_scores = sorted(y.unique())
    rq_labels = {0: "Crash", 1: "Poor", 2: "Acceptable", 3: "Excellent"}
    rq_colors = _PALETTE['rq_colors']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5),
                                    gridspec_kw={'width_ratios': [1.2, 1]})

    # --- Left panel: strip / jitter plot ---
    np.random.seed(42)
    for rq in rq_scores:
        mask = rq_vals == rq
        jitter = np.random.uniform(-0.18, 0.18, size=mask.sum())
        ax1.scatter(
            sal_vals[mask], rq + jitter,
            c=rq_colors[rq], alpha=0.65, s=38, edgecolors='white',
            linewidths=0.4, label=rq_labels.get(rq, str(rq)), zorder=3,
        )
    # Mean markers (black diamonds)
    for i, rq in enumerate(rq_scores):
        mask = rq_vals == rq
        if mask.sum() > 0:
            mean_sal = sal_vals[mask].mean()
            ax1.plot(mean_sal, rq, marker='D', color='black', markersize=7,
                     zorder=5,
                     label='Mean PSU' if i == 0 else None)
            ax1.annotate(f'  {mean_sal:.1f}', (mean_sal, rq),
                         fontsize=8, fontweight='bold', va='center')

    # PSU zone shading
    ax1.axvspan(0, 12, color='#d4efdf', alpha=0.25, zorder=0)
    ax1.axvspan(12, 23, color='#fef9e7', alpha=0.25, zorder=0)
    x_max = max(sal_vals.max() * 1.05, 25)
    ax1.axvspan(23, x_max, color='#fadbd8', alpha=0.25, zorder=0)

    # Zone labels at top
    ax1.text(6, max(rq_scores) + 0.45, 'Low', ha='center', fontsize=8,
             color='#1e8449', fontstyle='italic')
    ax1.text(17.5, max(rq_scores) + 0.45, 'Moderate', ha='center', fontsize=8,
             color='#b7950b', fontstyle='italic')
    ax1.text(min(28, (23 + x_max) / 2), max(rq_scores) + 0.45, 'High',
             ha='center', fontsize=8, color='#c0392b', fontstyle='italic')

    ax1.set_xlabel('Salinity (PSU)')
    ax1.set_ylabel('Run Quality')
    ax1.set_yticks(rq_scores)
    ax1.set_yticklabels([f"{rq} – {rq_labels.get(rq, '')}" for rq in rq_scores])
    ax1.set_xlim(max(0, sal_vals.min() - 2), x_max)
    ax1.set_ylim(-0.5, max(rq_scores) + 0.7)
    ax1.set_title('Each Dot = One Hatch Run', fontsize=11, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=8, framealpha=0.9)

    # --- Right panel: stacked bar per PSU category ---
    psu_cats = sal.get('psu_categories', {})
    categories = ['Low', 'Moderate', 'High']
    cat_colors = ['#27ae60', '#f1c40f', '#e74c3c']

    bottom = np.zeros(len(categories))
    bar_x = np.arange(len(categories))
    totals = [psu_cats.get(c, {}).get('n', 0) for c in categories]

    for rq in rq_scores:
        counts = []
        for cat in categories:
            pc = psu_cats.get(cat, {})
            dist = pc.get('rq_dist', {})
            counts.append(dist.get(rq, 0))
        counts = np.array(counts, dtype=float)
        # Convert to percentages
        pcts = np.where(np.array(totals) > 0,
                        counts / np.array(totals) * 100, 0)
        ax2.bar(bar_x, pcts, bottom=bottom, width=0.55,
                color=rq_colors[rq], edgecolor='white', linewidth=0.8,
                label=rq_labels.get(rq, str(rq)))
        # Label segments > 8%
        for j, pct in enumerate(pcts):
            if pct > 8:
                ax2.text(bar_x[j], bottom[j] + pct / 2, f'{pct:.0f}%',
                         ha='center', va='center', fontsize=8,
                         fontweight='bold', color='white')
        bottom += pcts

    # Sample count labels on top
    for j, (cat, total) in enumerate(zip(categories, totals)):
        ax2.text(bar_x[j], 102, f'n={total}', ha='center', fontsize=8,
                 color='#555')

    ax2.set_xticks(bar_x)
    ax2.set_xticklabels([f'{c}\n({psu_cats.get(c, {}).get("range", "")} PSU)'
                         for c in categories], fontsize=9)
    ax2.set_ylabel('% of Runs')
    ax2.set_ylim(0, 115)
    ax2.set_title('Outcomes by Salinity Range', fontsize=11, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=7, framealpha=0.9)

    plt.tight_layout()
    return fig


# -- Conclusion generation ---------------------------------------------------

def _generate_conclusions(results, importance_df):
    """Derive plain-English conclusions from model results."""
    X = results['X']
    y = results['y']
    n_samples = len(y)
    accuracy = results['best_acc'].mean()
    auc = results['best_auc'].mean()

    if n_samples < 20:
        confidence = "Low"
        confidence_note = (
            f"This analysis is based on only {n_samples} samples. Results are preliminary "
            "and should be validated as more data becomes available."
        )
    elif n_samples < 50:
        confidence = "Moderate"
        confidence_note = (
            f"With {n_samples} samples, meaningful patterns are emerging but have not yet "
            "reached full statistical robustness. Continue collecting data to strengthen "
            "these findings."
        )
    else:
        confidence = "High"
        confidence_note = (
            f"With {n_samples} samples, the model has sufficient statistical power to "
            "identify reliable patterns in the data."
        )

    keep_low = []
    keep_high = []
    for _, row in importance_df.head(10).iterrows():
        feat = row['Feature']
        if feat not in X.columns:
            continue
        feat_vals = X[feat].values
        if np.std(feat_vals) == 0 or np.std(y.values) == 0:
            continue
        corr = np.corrcoef(feat_vals, y.values.astype(float))[0, 1]
        best_mean = X.loc[y == y.max(), feat].mean()
        worst_mean = X.loc[y == y.min(), feat].mean()
        entry = {'name': feat, 'corr': corr,
                 'bad_mean': worst_mean, 'good_mean': best_mean}
        if corr < -0.1:
            keep_low.append(entry)
        elif corr > 0.1:
            keep_high.append(entry)

    top_feat_names = [f for f in importance_df['Feature'].head(12) if f in X.columns]
    corr_groups = []
    if len(top_feat_names) >= 2:
        corr_matrix = X[top_feat_names].corr()
        visited = set()
        for i, f1 in enumerate(top_feat_names):
            if f1 in visited:
                continue
            group = [f1]
            for f2 in top_feat_names[i + 1:]:
                if f2 not in visited and abs(corr_matrix.loc[f1, f2]) > 0.7:
                    group.append(f2)
                    visited.add(f2)
            if len(group) > 1:
                visited.add(f1)
                corr_groups.append(group)

    # Top driver headline
    top_driver = importance_df.iloc[0]['Feature'] if len(importance_df) > 0 else None
    top_driver_trend = None
    if top_driver and top_driver in X.columns:
        tv = X[top_driver].values
        if np.std(tv) > 0:
            c = np.corrcoef(tv, y.values.astype(float))[0, 1]
            if c < -0.1:
                top_driver_trend = "negative"
            elif c > 0.1:
                top_driver_trend = "positive"

    # Salinity-specific analysis
    salinity_info = None
    if 'Salinity' in X.columns:
        sal_vals = X['Salinity'].values
        sal_rank = None
        for i, (_, r) in enumerate(importance_df.iterrows()):
            if r['Feature'] == 'Salinity':
                sal_rank = i + 1
                break
        sal_importance = importance_df.loc[
            importance_df['Feature'] == 'Salinity', 'Importance'
        ].values
        sal_imp_val = float(sal_importance[0]) if len(sal_importance) > 0 else 0.0

        # Correlation-based trend (secondary)
        sal_trend = "insufficient variation"
        if np.std(sal_vals) > 0 and np.std(y.values) > 0:
            sal_corr = np.corrcoef(sal_vals, y.values.astype(float))[0, 1]
            if sal_corr < -0.1:
                sal_trend = "higher salinity -> worse run quality"
            elif sal_corr > 0.1:
                sal_trend = "higher salinity -> better run quality"
            else:
                sal_trend = "no clear linear trend"
        else:
            sal_corr = 0.0

        # Per-RQ mean salinity breakdown
        present_scores = sorted(y.unique())
        sal_by_rq = {}
        for score in present_scores:
            mask = y == score
            sal_by_rq[score] = {
                'mean': X.loc[mask, 'Salinity'].mean(),
                'std': X.loc[mask, 'Salinity'].std(),
                'n': int(mask.sum()),
            }

        # --- NEW: SHAP-directional analysis per Run Quality class ---
        shap_direction = {}
        feature_names = results['feature_names']
        class_labels = results['class_labels']
        shap_list = results.get('best_shap_values', [])
        sal_feat_idx = list(feature_names).index('Salinity') if 'Salinity' in feature_names else None
        rq_labels = {0: "Crash", 1: "Poor", 2: "Acceptable", 3: "Excellent"}
        if sal_feat_idx is not None:
            for cls_idx, shap_vals in enumerate(shap_list):
                rq_score = class_labels[cls_idx] if cls_idx < len(class_labels) else cls_idx
                mean_shap = float(np.mean(shap_vals[:, sal_feat_idx]))
                if mean_shap > 0.005:
                    label = "pushes TOWARD this score"
                elif mean_shap < -0.005:
                    label = "pushes AWAY from this score"
                else:
                    label = "minimal effect on this score"
                shap_direction[rq_score] = {
                    'mean_shap': mean_shap,
                    'label': label,
                    'rq_name': rq_labels.get(rq_score, str(rq_score)),
                }

        # --- NEW: PSU category breakdown ---
        def _categorize_salinity_psu(val):
            if val < 12:
                return 'Low'
            elif val < 23:
                return 'Moderate'
            else:
                return 'High'

        psu_cats = pd.Series(sal_vals).apply(_categorize_salinity_psu)
        psu_categories = {}
        psu_ranges = {'Low': '0-11.9', 'Moderate': '12-22.9', 'High': '23+'}
        for cat in ['Low', 'Moderate', 'High']:
            cat_mask = psu_cats == cat
            n_cat = int(cat_mask.sum())
            if n_cat == 0:
                psu_categories[cat] = {
                    'range': psu_ranges[cat], 'n': 0,
                    'rq_dist': {s: 0 for s in present_scores},
                    'mean_rq': 0.0,
                }
                continue
            cat_y = y.values[cat_mask.values]
            rq_dist = {}
            for score in present_scores:
                rq_dist[score] = int((cat_y == score).sum())
            psu_categories[cat] = {
                'range': psu_ranges[cat],
                'n': n_cat,
                'rq_dist': rq_dist,
                'mean_rq': float(np.mean(cat_y.astype(float))),
            }

        salinity_info = {
            'rank': sal_rank,
            'importance': sal_imp_val,
            'trend': sal_trend,
            'corr': sal_corr,
            'by_rq': sal_by_rq,
            'overall_mean': float(np.mean(sal_vals)),
            'overall_std': float(np.std(sal_vals)),
            'shap_direction': shap_direction,
            'psu_categories': psu_categories,
        }

    return {
        'confidence': confidence,
        'confidence_note': confidence_note,
        'accuracy': accuracy,
        'auc': auc,
        'n_samples': n_samples,
        'keep_low': keep_low,
        'keep_high': keep_high,
        'corr_groups': corr_groups,
        'top_driver': top_driver,
        'top_driver_trend': top_driver_trend,
        'salinity': salinity_info,
    }


def _generate_per_water_type_findings(results, importance_df):
    """For combined mode: compute top driver trends split by water type."""
    X = results['X']
    y = results['y']
    wt = results.get('water_types')
    if wt is None:
        return {}

    water_types = [t for t in wt.unique() if t and t.lower() not in ('', 'nan')]
    if len(water_types) < 2:
        return {}

    top_features = [f for f in importance_df['Feature'].head(10) if f in X.columns]
    findings = {}

    for wtype in water_types:
        mask = wt == wtype
        X_sub = X.loc[mask]
        y_sub = y.loc[mask]
        if len(y_sub) < 5:
            continue

        chems = []
        for feat in top_features:
            vals = X_sub[feat].values
            if np.std(vals) == 0 or np.std(y_sub.values) == 0:
                chems.append({'name': feat, 'trend': 'insufficient data',
                              'corr': 0, 'bad_mean': 0, 'good_mean': 0})
                continue
            corr = np.corrcoef(vals, y_sub.values.astype(float))[0, 1]
            best_mean = X_sub.loc[y_sub == y_sub.max(), feat].mean()
            worst_mean = X_sub.loc[y_sub == y_sub.min(), feat].mean()
            if corr < -0.1:
                trend = 'keep low'
            elif corr > 0.1:
                trend = 'keep high'
            else:
                trend = 'no clear trend'
            chems.append({'name': feat, 'trend': trend, 'corr': corr,
                          'bad_mean': worst_mean, 'good_mean': best_mean})

        findings[wtype] = {
            'n_samples': int(mask.sum()),
            'rq_counts': {int(s): int((y_sub == s).sum()) for s in sorted(y_sub.unique())},
            'chemicals': chems,
        }

    return findings


def _resolve_focus_row(meta: pd.DataFrame, focus_sample: str):
    """
    Find the row index of a focus sample inside the training population meta.

    Matches ATI Analysis ID Number first, then Sample ID, then Tank ID.
    Returns None if missing / ambiguous / not in this population.
    """
    if meta is None or meta.empty or not focus_sample:
        return None
    key = str(focus_sample).strip()
    if not key:
        return None

    for col in ("ATI Analysis ID Number", "Sample ID", "ATI Tank ID number"):
        if col not in meta.columns:
            continue
        mask = meta[col].astype(str).str.strip() == key
        idxs = np.flatnonzero(mask.to_numpy())
        if len(idxs) == 1:
            return int(idxs[0])
        if len(idxs) > 1 and col == "ATI Analysis ID Number":
            # Ambiguous analysis IDs should not silently pick one row.
            return None
    return None


def _position_band(percentile: float) -> str:
    """Map a percentile (0-100) to a plain-language population band."""
    if percentile < 25:
        return "Bottom 25%"
    if percentile <= 75:
        return "Middle 50%"
    return "Top 25%"


def _build_sample_comparison(results, importance_df, focus_sample: str):
    """
    Compare one sample's chemistry to the report's training population.

    Returns dict with meta + per-chemical rows, or None if the sample is not
    in this population.
    """
    meta = results.get("meta")
    X = results.get("X")
    y = results.get("y")
    if meta is None or X is None or y is None:
        return None

    row_idx = _resolve_focus_row(meta, focus_sample)
    if row_idx is None:
        return None

    sample_meta = meta.iloc[row_idx]
    sample_x = X.iloc[row_idx]

    # Prefer the report's top drivers; always include Salinity when present.
    chem_names = []
    if importance_df is not None and len(importance_df):
        chem_names.extend(
            [c for c in importance_df["Feature"].head(10).tolist() if c in X.columns]
        )
    if "Salinity" in X.columns and "Salinity" not in chem_names:
        chem_names.insert(0, "Salinity")
    # Skip one-hot water-type columns in the comparison table
    chem_names = [c for c in chem_names if not str(c).startswith("WaterType_")]

    rows = []
    for chem in chem_names:
        pop = pd.to_numeric(X[chem], errors="coerce")
        val = float(pd.to_numeric(sample_x[chem], errors="coerce"))
        if pd.isna(val):
            continue
        valid = pop.dropna()
        if len(valid) == 0:
            continue
        pct = float((valid <= val).mean() * 100.0)
        rows.append({
            "name": chem,
            "value": val,
            "median": float(valid.median()),
            "p25": float(valid.quantile(0.25)),
            "p75": float(valid.quantile(0.75)),
            "min": float(valid.min()),
            "max": float(valid.max()),
            "percentile": pct,
            "band": _position_band(pct),
        })

    same_rq = int((y.astype(int) == int(sample_meta[TARGET_COLUMN])).sum())
    return {
        "row_idx": row_idx,
        "sample_id": str(sample_meta.get("Sample ID", "") or ""),
        "tank_id": str(sample_meta.get("ATI Tank ID number", "") or ""),
        "analysis_id": str(sample_meta.get("ATI Analysis ID Number", "") or ""),
        "water_type": str(sample_meta.get(CATEGORICAL_COLUMN, "") or ""),
        "run_quality": int(sample_meta[TARGET_COLUMN]),
        "n_population": int(len(y)),
        "n_same_rq": same_rq,
        "chemicals": rows,
    }


def _create_sample_comparison_chart(comparison):
    """Horizontal percentile chart: where this sample sits among the population."""
    if not comparison or not comparison.get("chemicals"):
        return None

    _apply_chart_style()
    chems = list(reversed(comparison["chemicals"][:10]))  # top of chart = most important
    labels = [c["name"] for c in chems]
    percentiles = [c["percentile"] for c in chems]

    fig_h = max(3.2, 0.45 * len(chems) + 1.2)
    fig, ax = plt.subplots(figsize=(8.5, fig_h))

    y_pos = np.arange(len(chems))
    ax.barh(y_pos, percentiles, height=0.55, color=_PALETTE["accent"],
            edgecolor="white", linewidth=0.8, alpha=0.9)

    # Reference bands
    ax.axvspan(0, 25, color="#fdecea", alpha=0.35, zorder=0)
    ax.axvspan(25, 75, color="#eafaf1", alpha=0.25, zorder=0)
    ax.axvspan(75, 100, color="#fef9e7", alpha=0.35, zorder=0)
    ax.axvline(50, color=_PALETTE["neutral"], linewidth=1, linestyle="--", alpha=0.7)

    for i, pct in enumerate(percentiles):
        ax.text(min(pct + 1.5, 96), i, f"{pct:.0f}th",
                va="center", fontsize=9, color=_PALETTE["primary"], fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentile within this report's population (0 = lowest, 100 = highest)")
    ax.set_title("Focus Sample vs Population")
    plt.tight_layout()
    return fig


# -- HTML report builder -----------------------------------------------------

_REPORT_CSS = """
*{margin:0;padding:0;box-sizing:border-box}
@media print{body{background:#fff!important}section{break-inside:avoid;box-shadow:none!important}
.no-print{display:none!important}}
body{font-family:'Helvetica Neue',Arial,Helvetica,sans-serif;line-height:1.7;color:#2c3e50;
max-width:960px;margin:0 auto;padding:40px 24px;background:#f7f9fb}
header{background:linear-gradient(135deg,#1B4F72 0%,#2E86C1 100%);color:#fff;
padding:40px 36px;border-radius:10px;margin-bottom:28px}
header h1{font-size:1.75em;font-weight:700;letter-spacing:-.02em;margin-bottom:4px}
header .subtitle{font-size:1em;opacity:.85;font-weight:400}
header .dateline{font-size:.85em;opacity:.65;margin-top:8px}
section{background:#fff;padding:28px 32px;border-radius:10px;margin-bottom:22px;
box-shadow:0 1px 4px rgba(0,0,0,.06)}
h2{color:#1B4F72;font-size:1.2em;font-weight:700;margin-bottom:14px;
padding-bottom:8px;border-bottom:2px solid #eaecf0}
h3{color:#2c3e50;font-size:1em;font-weight:600;margin:16px 0 8px}
p{margin-bottom:10px;color:#444}
img{max-width:100%;height:auto;border-radius:6px;margin:16px 0;display:block}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:.92em}
th,td{padding:10px 14px;text-align:left;border-bottom:1px solid #eaecf0}
th{background:#f0f4f8;font-weight:600;color:#1B4F72;text-transform:uppercase;
font-size:.8em;letter-spacing:.04em}
tr:last-child td{border-bottom:none}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
gap:14px;margin:18px 0}
.metric{background:#f0f4f8;padding:18px 14px;border-radius:8px;text-align:center}
.metric .val{font-size:2em;font-weight:700;color:#1B4F72;line-height:1.1}
.metric .lbl{font-size:.82em;color:#666;margin-top:4px;text-transform:uppercase;
letter-spacing:.03em}
.exec-summary{background:linear-gradient(to right,#f0f7ff,#f7f9fb);
border-left:4px solid #2E86C1;padding:20px 24px;border-radius:6px;margin:18px 0}
.exec-summary p{margin:0;font-size:1.02em;color:#2c3e50}
.alert-low{background:#fef2f2;border-left:4px solid #C0392B;padding:16px 20px;
border-radius:6px;margin:12px 0}
.alert-low h3{color:#922B21;margin-top:0}
.alert-high{background:#f0faf4;border-left:4px solid #1E8449;padding:16px 20px;
border-radius:6px;margin:12px 0}
.alert-high h3{color:#196F3D;margin-top:0}
ul{margin:6px 0 6px 18px}li{margin:5px 0;color:#444}
.badge{display:inline-block;padding:3px 12px;border-radius:20px;font-weight:600;
font-size:.85em}
.badge-low{background:#fdecea;color:#922B21}
.badge-mod{background:#fef9e7;color:#7D6608}
.badge-high{background:#eafaf1;color:#196F3D}
.shap-card{border:1px solid #e5e8ec;padding:20px;border-radius:8px;margin:16px 0;
background:#fafbfc}
.shap-card h3{margin-top:0}
.shap-card p{font-size:.9em;color:#666;margin-bottom:12px}
.section-guide,.shap-guide{background:#f0f7ff;border:1px solid #d6eaf8;border-radius:8px;
padding:18px 22px;margin:16px 0 20px}
.section-guide h3,.shap-guide h3{margin:16px 0 8px;color:#1a5276;font-size:1.05em}
.section-guide h3:first-child,.shap-guide h3:first-child{margin-top:0}
.section-guide p,.section-guide li,.shap-guide p,.shap-guide li{color:#2c3e50;
font-size:.95em;line-height:1.55}
.section-guide table,.shap-guide table{width:100%;border-collapse:collapse;
margin:10px 0 4px;font-size:.92em}
.section-guide th,.shap-guide th{background:#eaf2f8;text-align:left;padding:8px 10px;
border-bottom:2px solid #d5e1ec}
.section-guide td,.shap-guide td{padding:8px 10px;border-bottom:1px solid #e8eef4;
vertical-align:top}
.section-guide ol,.shap-guide ol{margin:6px 0 0 18px}
.caveat{background:#fef9e7;border-left:4px solid #D4AC0D}
.caveat h2{color:#7D6608;border-bottom-color:#f9e79f}
.corr-group{background:#f4f6f9;padding:10px 16px;border-radius:6px;margin:6px 0;
font-size:.95em}
footer{text-align:center;padding:24px 0;color:#aaa;font-size:.82em;
border-top:1px solid #eaecf0;margin-top:12px}
code{background:#f0f0f0;padding:1px 5px;border-radius:3px;font-size:.88em}
"""


def _section_guide(
    what_for,
    how_rows=None,
    example=None,
    how_to_use=None,
    extra_html="",
):
    """Plain-language reference block reused across report sections."""
    parts = ["<div class=\"section-guide\">", "<h3>What this section is for</h3>"]
    if isinstance(what_for, str):
        parts.append(f"<p>{what_for}</p>")
    else:
        parts.extend(f"<p>{p}</p>" for p in what_for)

    if how_rows:
        parts.append("<h3>How to read this</h3>")
        parts.append("<table><thead><tr><th>What you see</th>"
                     "<th>What it means</th></tr></thead><tbody>")
        for left, right in how_rows:
            parts.append(
                f"<tr><td><strong>{left}</strong></td><td>{right}</td></tr>"
            )
        parts.append("</tbody></table>")

    if example:
        parts.append("<h3>Plain example</h3>")
        parts.append(f"<p>{example}</p>")

    if how_to_use:
        parts.append("<h3>How to use it</h3>")
        if isinstance(how_to_use, str):
            parts.append(f"<p>{how_to_use}</p>")
        else:
            parts.append("<ol>")
            parts.extend(f"<li>{item}</li>" for item in how_to_use)
            parts.append("</ol>")

    if extra_html:
        parts.append(extra_html)

    parts.append("</div>")
    return "\n".join(parts)


def generate_html_report(results, importance_df, suffix="", label="All Water Types",
                         focus_sample=None):
    """Generate a self-contained, presentation-ready HTML report."""
    print("\nGenerating HTML report...")

    conclusions = _generate_conclusions(results, importance_df)
    X = results['X']
    y = results['y']
    feat_names = results['feature_names']

    # Optional: locate one sample inside this report's training population
    sample_comparison = None
    if focus_sample:
        sample_comparison = _build_sample_comparison(
            results, importance_df, focus_sample
        )
        if sample_comparison is None:
            print(f"  Focus sample '{focus_sample}' not found in this population "
                  f"— skipping comparison section.")

    # ---- Render all figures to base64 ----
    images = {}
    images['distribution'] = _fig_to_base64(_create_distribution_chart(results))
    images['importance'] = _fig_to_base64(_create_importance_chart(results))

    box_fig = _create_box_plots(results, importance_df)
    if box_fig:
        images['boxplots'] = _fig_to_base64(box_fig)

    shap_images = []
    for cls_idx, shap_vals in enumerate(results['best_shap_values']):
        rq = results['class_labels'][cls_idx]
        fig_shap = _capture_shap_plot(shap_vals, X, feat_names, rq)
        shap_images.append((rq, _fig_to_base64(fig_shap)))

    pdp_fig = _create_pdp_plots(results, importance_df)
    if pdp_fig:
        images['pdp'] = _fig_to_base64(pdp_fig)

    agreement_fig = _create_model_agreement_chart(results, importance_df)
    if agreement_fig:
        images['agreement'] = _fig_to_base64(agreement_fig)

    sal_fig = _create_salinity_chart(results, conclusions)
    if sal_fig:
        images['salinity'] = _fig_to_base64(sal_fig)

    corr_fig = _create_correlation_heatmap(results, importance_df)
    if corr_fig:
        images['correlation'] = _fig_to_base64(corr_fig)

    sample_fig = _create_sample_comparison_chart(sample_comparison)
    if sample_fig:
        images['sample_focus'] = _fig_to_base64(sample_fig)

    # ---- Build HTML fragments ----
    report_date = datetime.now().strftime("%B %d, %Y")
    report_time = datetime.now().strftime("%I:%M %p")

    # Executive summary
    exec_bullets = []
    td = conclusions['top_driver']
    if td and conclusions['top_driver_trend']:
        direction = ("lower" if conclusions['top_driver_trend'] == "negative"
                     else "higher")
        exec_bullets.append(
            f"<strong>{td}</strong> is the single most influential chemical. "
            f"Tanks with {direction} {td} tend to have worse Run Quality scores."
        )
    n_low = len(conclusions['keep_low'])
    n_high = len(conclusions['keep_high'])
    if n_low:
        names = ", ".join(c['name'] for c in conclusions['keep_low'][:3])
        exec_bullets.append(
            f"{n_low} chemical(s) correlate with poor runs when elevated ({names})."
        )
    if n_high:
        names = ", ".join(c['name'] for c in conclusions['keep_high'][:3])
        exec_bullets.append(
            f"{n_high} chemical(s) correlate with better runs when elevated ({names})."
        )
    exec_bullets.append(
        f"Best model is <strong>{results['best_name']}</strong> with "
        f"<strong>{conclusions['accuracy']:.0%}</strong> accuracy "
        f"(confidence: <strong>{conclusions['confidence']}</strong>)."
    )
    # Add salinity to executive summary
    sal = conclusions.get('salinity')
    if sal:
        rank_str = f"#{sal['rank']}" if sal['rank'] else "not ranked"
        exec_bullets.append(
            f"<strong>Salinity</strong> ranks <strong>{rank_str}</strong> among all features "
            f"({sal['trend']}). Overall mean: {sal['overall_mean']:.3f}."
        )
    exec_html = "\n".join(f"<p>&bull; {b}</p>" for b in exec_bullets)

    # Distribution table
    dist_rows = ""
    rq_labels = {0: "Crash", 1: "Poor", 2: "Acceptable", 3: "Excellent"}
    for score in sorted(y.unique()):
        count = (y == score).sum()
        pct = count / len(y) * 100
        dist_rows += (
            f"<tr><td>{score} &mdash; {rq_labels.get(score, '')}</td>"
            f"<td>{count}</td><td>{pct:.0f}%</td></tr>\n"
        )

    # Confidence badge
    badge_cls = {'Low': 'badge-low', 'Moderate': 'badge-mod',
                 'High': 'badge-high'}
    conf_badge = badge_cls.get(conclusions['confidence'], 'badge-mod')

    # Keep-low / keep-high
    def _chem_list(items, direction):
        if not items:
            return "<p style='color:#888;font-style:italic'>None identified.</p>"
        html = "<table><tr><th>Chemical</th><th>Mean in Worst Runs</th><th>Mean in Best Runs</th></tr>"
        for item in items:
            html += (
                f"<tr><td><strong>{item['name']}</strong></td>"
                f"<td>{item['bad_mean']:.3f}</td>"
                f"<td>{item['good_mean']:.3f}</td></tr>"
            )
        html += "</table>"
        return html

    keep_low_html = _chem_list(conclusions['keep_low'], 'low')
    keep_high_html = _chem_list(conclusions['keep_high'], 'high')

    # Model comparison rows
    primary_badge = '<span class="badge badge-high">Primary</span>'
    rf_status = primary_badge if results['best_name'] == 'Random Forest' else ''
    xgb_status = primary_badge if results['best_name'] == 'XGBoost' else ''
    rf_acc_str = f"{results['rf_acc'].mean():.0%} (\u00b1{results['rf_acc'].std():.0%})"
    xgb_acc_str = f"{results['xgb_acc'].mean():.0%} (\u00b1{results['xgb_acc'].std():.0%})"
    rf_auc_str = f"{results['rf_auc'].mean():.3f}"
    xgb_auc_str = f"{results['xgb_auc'].mean():.3f}"

    # Correlated groups
    corr_groups_html = ""
    for group in conclusions['corr_groups']:
        corr_groups_html += (
            f'<div class="corr-group"><strong>{", ".join(group)}</strong> '
            f"&mdash; these move together and likely represent the same underlying "
            f"water property.</div>\n"
        )
    if not corr_groups_html:
        corr_groups_html = (
            "<p style='color:#888;font-style:italic'>"
            "No strongly correlated groups found among the top drivers.</p>"
        )

    # SHAP sections
    rq_desc = {
        0: "Total Crash", 1: "Poor Run", 2: "Acceptable Run", 3: "Excellent Run",
    }
    shap_html = ""
    for rq, img_b64 in shap_images:
        desc = rq_desc.get(rq, f"Score {rq}")
        shap_html += f"""
        <div class="shap-card">
            <h3>RQ {rq} &mdash; {desc}</h3>
            <p>Same reading rules as above &mdash; this plot is only about what pushes
            toward or away from <strong>RQ {rq}</strong>.</p>
            <img src="data:image/png;base64,{img_b64}" alt="SHAP RQ{rq}">
        </div>"""

    # Optional sections
    boxplot_sec = ""
    if 'boxplots' in images:
        boxplot_guide = _section_guide(
            what_for=(
                "Shows how the <strong>actual measured levels</strong> of top chemicals "
                "differ across Run Quality scores in your labeled data &mdash; no model "
                "guesswork, just the distribution of what was observed."
            ),
            how_rows=[
                ("Each panel", "One chemical"),
                ("Boxes (RQ0&ndash;RQ3)",
                 "The middle 50% of values for that score; the line inside is the median"),
                ("Whiskers / dots",
                 "The broader spread and unusual high/low readings"),
                ("Shift left &rarr; right",
                 "If the boxes move up or down as RQ improves, that chemical tracks with outcome"),
            ],
            example=(
                "If the Nitrate box for RQ 0 sits clearly higher than the box for RQ 3, "
                "crash runs in this dataset tended to have higher nitrate than excellent runs."
            ),
            how_to_use=[
                "Pick a chemical you already care about operationally.",
                "Compare the RQ 0 box to the RQ 3 box first.",
                "Use a clear shift as supporting evidence next to the model rankings &mdash; "
                "not as a hard control limit.",
            ],
        )
        boxplot_sec = f"""
    <section>
        <h2>Chemical Distributions Across Run Quality</h2>
        {boxplot_guide}
        <img src="data:image/png;base64,{images['boxplots']}" alt="Box Plots">
    </section>"""

    corr_sec = ""
    if 'correlation' in images:
        corr_guide = _section_guide(
            what_for=(
                "Shows which top chemicals <strong>move together</strong> in this dataset. "
                "If two chemicals are highly correlated, the model (and SHAP) may share "
                "credit between them &mdash; they may share a source rather than act alone."
            ),
            how_rows=[
                ("Cell color / number",
                 "Near <strong>+1</strong> = rise and fall together; near "
                 "<strong>&minus;1</strong> = when one goes up the other goes down; "
                 "near <strong>0</strong> = little linear link"),
                ("Row / column pair", "The relationship between those two chemicals"),
            ],
            example=(
                "If Calcium and Magnesium show a dark high positive value, tanks that are "
                "high in one are usually high in the other too &mdash; treat them as a "
                "related pair when planning follow-up, not as two independent knobs."
            ),
            how_to_use=[
                "When two top drivers are strongly linked, investigate them as a group.",
                "Do not assume the higher-ranked of the pair is the only real cause.",
            ],
        )
        corr_sec = f"""
    <section>
        <h2>Chemical Correlations</h2>
        {corr_guide}
        <img src="data:image/png;base64,{images['correlation']}" alt="Correlation Heatmap">
    </section>"""

    caveat_sec = ""
    if conclusions['n_samples'] < 50:
        caveat_guide = _section_guide(
            what_for=(
                f"This run used <strong>{conclusions['n_samples']} labeled samples</strong>. "
                "With fewer than 50 observations, rankings and patterns should be treated as "
                "<strong>working hypotheses</strong>, not confirmed hatchery rules."
            ),
            how_rows=[
                ("Small n", "Fold scores and top chemicals can bounce when you add a few rows"),
                ("Re-run later",
                 "As more Run Quality labels arrive, stable trends should keep showing up"),
            ],
            how_to_use=(
                "Use this report to prioritize what to watch and discuss &mdash; then confirm "
                "with operations knowledge before changing water protocols."
            ),
        )
        caveat_sec = f"""
    <section class="caveat">
        <h2>Data Limitations</h2>
        {caveat_guide}
    </section>"""

    pdp_sec = ""
    if 'pdp' in images:
        pdp_guide = _section_guide(
            what_for=(
                "Estimates what happens to the model&rsquo;s <em>expected</em> Run Quality "
                "as one chemical rises, while other chemistry is held roughly constant. "
                "It is a &ldquo;what if we only change this dial?&rdquo; view from the model."
            ),
            how_rows=[
                ("Horizontal axis", "Concentration of that chemical"),
                ("Vertical axis", "Expected Run Quality from the model (higher = better)"),
                ("Rising curve", "Higher levels of this chemical associate with better predicted RQ"),
                ("Falling curve", "Higher levels associate with worse predicted RQ"),
                ("Tick marks at bottom", "Where your real samples actually sit"),
            ],
            example=(
                "If the Salinity curve slopes down as PSU increases, the model expects "
                "worse run quality at higher salinity in this dataset &mdash; especially "
                "in the range where most tick marks cluster."
            ),
            how_to_use=[
                "Trust the shape mainly inside the tick-mark range (where you have data).",
                "Treat steep slopes outside sparse data as less reliable.",
                "Pair with the box plots and SHAP section before acting.",
            ],
        )
        pdp_sec = f"""
    <section>
        <h2>Chemical Effect Curves (Partial Dependence)</h2>
        {pdp_guide}
        <img src="data:image/png;base64,{images['pdp']}" alt="Partial Dependence Plots">
    </section>"""

    agreement_sec = ""
    if 'agreement' in images:
        agreement_guide = _section_guide(
            what_for=(
                "Compares how <strong>Random Forest</strong> and <strong>XGBoost</strong> "
                "rank the same top chemicals. When both models agree, the driver is more "
                "trustworthy; when they disagree, treat that chemical as less settled."
            ),
            how_rows=[
                ("Each row", "One chemical"),
                ("Two bars", "Relative importance from each model (normalized)"),
                ("\u2713 mark", "Both models strongly agree this chemical matters"),
            ],
            example=(
                "If Nitrate has two long bars and a check mark, both models see it as "
                "important. If one bar is long and the other short, that ranking is less "
                "stable &mdash; dig into SHAP and the box plots before acting on it alone."
            ),
            how_to_use=[
                "Start with chemicals that have a check mark or similar bar lengths.",
                "Use disagreements as a cue to verify with the raw distributions, not to ignore them.",
            ],
        )
        agreement_sec = f"""
    <section>
        <h2>Model Agreement</h2>
        {agreement_guide}
        <img src="data:image/png;base64,{images['agreement']}" alt="Model Agreement">
    </section>"""

    # Salinity spotlight section
    salinity_sec = ""
    sal = conclusions.get('salinity')
    if sal:
        rq_labels_sal = {0: "Crash", 1: "Poor", 2: "Acceptable", 3: "Excellent"}

        # --- Generate the plain-English bottom line ---
        # Find the PSU category with the best mean RQ
        psu_cats = sal.get('psu_categories', {})
        best_cat, best_mean_rq = None, -1
        worst_cat, worst_mean_rq = None, 999
        for cat in ['Low', 'Moderate', 'High']:
            pc = psu_cats.get(cat, {})
            if pc.get('n', 0) >= 3:  # need at least 3 samples
                if pc['mean_rq'] > best_mean_rq:
                    best_mean_rq = pc['mean_rq']
                    best_cat = cat
                if pc['mean_rq'] < worst_mean_rq:
                    worst_mean_rq = pc['mean_rq']
                    worst_cat = cat

        # Build a human-readable takeaway
        sal_takeaway = ""
        if best_cat and worst_cat and best_cat != worst_cat:
            cat_ranges = {'Low': '0&ndash;12', 'Moderate': '12&ndash;23', 'High': '23+'}
            sal_takeaway = (
                f"Runs in the <strong>{best_cat}</strong> salinity range "
                f"({cat_ranges[best_cat]} PSU) had the best average outcomes "
                f"(mean RQ {best_mean_rq:.1f}), while <strong>{worst_cat}</strong> "
                f"salinity ({cat_ranges[worst_cat]} PSU) had the worst "
                f"(mean RQ {worst_mean_rq:.1f})."
            )
        else:
            sal_takeaway = (
                "There is no clear difference in outcomes across salinity ranges "
                "in the current dataset."
            )

        # Impact level description
        if sal['rank'] and sal['rank'] <= 5:
            impact_desc = (
                "Salinity is one of the <strong>top 5 most influential</strong> "
                "factors the model uses to predict run quality."
            )
            sal_badge = '<span class="badge badge-low">High Impact</span>'
        elif sal['rank'] and sal['rank'] <= 10:
            impact_desc = (
                "Salinity has a <strong>moderate influence</strong> on the model's "
                "predictions &mdash; not a top driver, but still meaningful."
            )
            sal_badge = '<span class="badge badge-mod">Moderate Impact</span>'
        else:
            impact_desc = (
                "Salinity has <strong>low influence</strong> on the model's "
                "predictions. Other chemicals are stronger drivers of outcomes "
                "in this dataset."
            )
            sal_badge = '<span class="badge badge-high">Low Impact</span>'

        rank_str = f"#{sal['rank']}" if sal['rank'] else "N/A"
        n_features = len(results['feature_names'])

        # Plain-English importance rank explanation
        if sal['rank']:
            rank_explain = (
                f"Out of the {n_features} water quality parameters measured, "
                f"salinity ranks <strong>#{sal['rank']}</strong> in how much it "
                f"influences the model's predictions. This ranking is based on "
                f"SHAP values &mdash; a method that measures how much each "
                f"parameter actually shifts the model's prediction for every "
                f"individual hatch run. A rank of #1 means the single most "
                f"influential parameter; #{n_features} means the least."
            )
        else:
            rank_explain = "Salinity importance could not be determined."

        # Chart image
        sal_chart_html = ""
        if 'salinity' in images:
            sal_chart_html = (
                f'<img src="data:image/png;base64,{images["salinity"]}" '
                f'alt="Salinity vs Run Quality" style="margin:16px 0">'
            )

        # Build the mean-salinity-per-RQ table
        sal_rows_html = ""
        for score, stats in sorted(sal['by_rq'].items()):
            sal_rows_html += (
                f"<tr><td>{score} &mdash; {rq_labels_sal.get(score, '')}</td>"
                f"<td>{stats['n']}</td>"
                f"<td>{stats['mean']:.1f} PSU</td>"
                f"<td>&plusmn; {stats['std']:.1f}</td></tr>\n"
            )

        # Build PSU category comparison table (L/M/H vs actual outcomes)
        psu_table_rows = ""
        for cat in ['Low', 'Moderate', 'High']:
            pc = psu_cats.get(cat, {})
            n_cat = pc.get('n', 0)
            rq_dist = pc.get('rq_dist', {})
            psu_range = pc.get('range', '')
            if n_cat == 0:
                psu_table_rows += (
                    f"<tr><td><strong>{cat}</strong> ({psu_range} PSU)</td>"
                    f"<td>0</td><td colspan='4' style='color:#999;font-style:italic'>"
                    f"No runs in this range</td><td>&mdash;</td></tr>\n"
                )
                continue
            cells = ""
            for rq in sorted(rq_dist.keys()):
                count = rq_dist[rq]
                pct = count / n_cat * 100 if n_cat > 0 else 0
                cells += f"<td>{count} ({pct:.0f}%)</td>"
            mean_rq = pc.get('mean_rq', 0)
            psu_table_rows += (
                f"<tr><td><strong>{cat}</strong> ({psu_range} PSU)</td>"
                f"<td>{n_cat}</td>{cells}<td>{mean_rq:.2f}</td></tr>\n"
            )

        # RQ column headers for PSU table
        present_scores = sorted(sal['by_rq'].keys())
        rq_col_headers = "".join(
            f"<th>{rq_labels_sal.get(s, str(s))}</th>" for s in present_scores
        )

        # Build SHAP direction rows (how salinity pushes each outcome)
        shap_dir = sal.get('shap_direction', {})
        shap_dir_rows = ""
        if shap_dir:
            for rq_score in sorted(shap_dir.keys()):
                info = shap_dir[rq_score]
                mean_shap = info['mean_shap']
                direction = info['label']
                rq_name = info['rq_name']
                if 'TOWARD' in direction:
                    arrow = '&#9650;'  # ▲
                    color = '#27ae60'
                elif 'AWAY' in direction:
                    arrow = '&#9660;'  # ▼
                    color = '#e74c3c'
                else:
                    arrow = '&#9644;'  # ―
                    color = '#999'
                shap_dir_rows += (
                    f"<tr><td>{rq_score} &mdash; {rq_name}</td>"
                    f"<td style='color:{color};font-weight:bold'>"
                    f"{arrow} {direction}</td>"
                    f"<td>{mean_shap:+.4f}</td></tr>\n"
                )

        shap_dir_section = ""
        if shap_dir_rows:
            shap_dir_section = f"""
        <h3>How Salinity Influences Each Outcome (SHAP Direction)</h3>
        <p>The model doesn't just say salinity is "important" &mdash; SHAP values
           reveal <em>how</em> salinity pushes each outcome. A positive SHAP value for
           a given outcome means higher salinity makes that outcome <strong>more
           likely</strong>; negative means <strong>less likely</strong>.</p>
        <table>
            <tr><th>Run Quality</th><th>Salinity Effect</th><th>Mean SHAP Value</th></tr>
            {shap_dir_rows}
        </table>
        <p style="font-size:.85em;color:#666">
            &#9650; = salinity pushes toward this outcome &nbsp;&nbsp;
            &#9660; = salinity pushes away from this outcome &nbsp;&nbsp;
            &#9644; = minimal effect
        </p>
"""

        salinity_guide = _section_guide(
            what_for=(
                "Salinity (PSU) gets its own spotlight because hatcheries often watch it "
                "closely. This section answers: <em>in this labeled dataset, does salinity "
                "appear to line up with better or worse run quality?</em>"
            ),
            how_rows=[
                ("Bottom line box", "Plain-language takeaway from Low / Moderate / High PSU bands"),
                ("Importance rank",
                 "Where salinity sits among all chemistry features for the trained model"),
                ("Left chart",
                 "Each dot is one run at its salinity; diamonds are mean PSU per RQ"),
                ("Right chart",
                 "Within each PSU band, the mix of Crash / Poor / Acceptable / Excellent"),
                ("Tables below",
                 "Category &rarr; outcomes, and the flip: outcome &rarr; average salinity"),
            ],
            example=(
                "If High PSU shows more crashes and a lower mean RQ than Moderate PSU, "
                "salinity bands in this dataset are associated with outcome differences "
                "&mdash; still a pattern to investigate, not a proven cause."
            ),
            how_to_use=[
                "Read the bottom line first, then check the right-hand stacked bars.",
                "Confirm the pattern in the two tables before changing salinity targets.",
            ],
        )
        salinity_sec = f"""
    <section>
        <h2>Salinity Spotlight</h2>
        {salinity_guide}

        <div style="background:#f0f7ff;border-left:4px solid #2E86C1;padding:14px 18px;
                    border-radius:6px;margin:16px 0">
            <strong style="color:#1B4F72">Bottom Line:</strong> {sal_takeaway}
            {impact_desc}
        </div>

        <div class="metrics">
            <div class="metric">
                <div class="val">{sal['overall_mean']:.1f} <span style="font-size:.5em">PSU</span></div>
                <div class="lbl">Average Salinity</div>
            </div>
            <div class="metric">
                <div class="val">&plusmn; {sal['overall_std']:.1f}</div>
                <div class="lbl">Variation (Std Dev)</div>
            </div>
            <div class="metric">
                <div class="val">{rank_str} of {n_features}</div>
                <div class="lbl">Importance Rank</div>
            </div>
            <div class="metric">
                <div class="val">{sal_badge}</div>
                <div class="lbl">Model Impact</div>
            </div>
        </div>
        <p style="font-size:.88em;color:#666;margin-top:2px;margin-bottom:14px">
            <strong>What does &ldquo;Importance Rank&rdquo; mean?</strong> {rank_explain}
        </p>

        {sal_chart_html}

        <p style="font-size:.88em;color:#666;margin-top:4px">
            <strong>Left chart:</strong> Each dot is one hatch run, placed at its
            salinity reading. The black diamonds (&diams;) show the average salinity
            for each outcome level (also shown in the chart legend as &ldquo;Mean
            PSU&rdquo;). Background shading marks the Low / Moderate / High PSU
            zones.<br>
            <strong>Right chart:</strong> For each salinity range, the stacked bars show
            what percentage of runs ended as Crash, Poor, Acceptable, or Excellent.
        </p>

        <h3>Your Salinity Categories vs. Actual Outcomes</h3>
        <p>You defined three salinity categories: <strong>Low</strong> (0&ndash;11.9 PSU),
           <strong>Moderate</strong> (12&ndash;22.9 PSU), and <strong>High</strong> (23+ PSU).
           The table below shows how hatch runs actually performed within each of those
           categories. If salinity matters, you should see a clear shift &mdash; e.g.,
           more crashes in one category and more excellent runs in another.</p>
        <table>
            <tr><th>Salinity Category</th><th>Total Runs</th>{rq_col_headers}<th>Mean RQ Score</th></tr>
            {psu_table_rows}
        </table>
        <p style="font-size:.85em;color:#666">
            Mean RQ Score: 0 = Crash, 1 = Poor, 2 = Acceptable, 3 = Excellent.
            A higher mean means better average outcomes in that salinity range.
        </p>

        {shap_dir_section}

        <h3>Average Salinity by Outcome</h3>
        <p>This table flips the question: instead of &ldquo;given a salinity range,
           what happened?&rdquo;, it asks &ldquo;given an outcome, what was the
           salinity?&rdquo; If salinity matters, you would expect to see different
           average values across the outcome rows below.</p>
        <table>
            <tr><th>Run Quality</th><th>Runs</th><th>Avg Salinity</th><th>Spread</th></tr>
            {sal_rows_html}
        </table>
    </section>"""

    # Per-water-type breakdown (combined mode only)
    water_type_sec = ""
    if results.get('combined_mode') and results.get('water_types') is not None:
        wt_findings = _generate_per_water_type_findings(results, importance_df)
        if wt_findings:
            wt_inner = ""
            for wtype, info in sorted(wt_findings.items()):
                rq_summary = ", ".join(
                    f"RQ{s}: {c}" for s, c in sorted(info['rq_counts'].items()))
                wt_inner += f"""
                <div class="shap-card">
                    <h3>{wtype} Water ({info['n_samples']} samples)</h3>
                    <p style="font-size:.9em;color:#666">{rq_summary}</p>
                    <table>
                        <tr><th>Chemical</th><th>Recommendation</th>
                            <th>Mean in Worst Runs</th><th>Mean in Best Runs</th></tr>"""
                for chem in info['chemicals']:
                    if chem['trend'] == 'keep low':
                        badge = '<span class="badge badge-low">Reduce</span>'
                    elif chem['trend'] == 'keep high':
                        badge = '<span class="badge badge-high">Maintain</span>'
                    else:
                        badge = '<span class="badge badge-mod">Monitor</span>'
                    wt_inner += (
                        f"<tr><td><strong>{chem['name']}</strong></td>"
                        f"<td>{badge}</td>"
                        f"<td>{chem['bad_mean']:.3f}</td>"
                        f"<td>{chem['good_mean']:.3f}</td></tr>")
                wt_inner += "</table></div>"

            water_guide = _section_guide(
                what_for=(
                    "One combined model was trained on all labeled rows (water type included "
                    "as a feature). This section splits the <em>same</em> top chemicals into "
                    "<strong>Cultured</strong> vs <strong>Incoming</strong> so you can see "
                    "whether the pattern shows up in both contexts."
                ),
                how_rows=[
                    ("Each card", "One water type and how many samples it has"),
                    ("Reduce / Maintain / Monitor",
                     "Direction of the trend for that chemical within that water type"),
                    ("Mean in worst / best runs",
                     "Average measured level among the poorest vs best RQ rows in that slice"),
                ],
                example=(
                    "If Nitrate is marked Reduce for both Cultured and Incoming, the pattern "
                    "is broader. If it only appears for Cultured, treat it as water-type "
                    "specific until more data says otherwise."
                ),
                how_to_use=[
                    "Prefer drivers that agree across water types for hatchery-wide actions.",
                    "Use type-specific rows to focus follow-up on that water stream.",
                ],
            )
            water_type_sec = f"""
    <section>
        <h2>Findings by Water Type</h2>
        {water_guide}
        {wt_inner}
    </section>"""

    # Focus sample vs population (optional)
    sample_focus_sec = ""
    if sample_comparison is not None:
        rq_labels = {0: "Crash", 1: "Poor", 2: "Acceptable", 3: "Excellent"}
        rq = sample_comparison["run_quality"]
        rq_name = rq_labels.get(rq, str(rq))
        sid = sample_comparison["sample_id"] or "—"
        aid = sample_comparison["analysis_id"] or "—"
        tid = sample_comparison["tank_id"] or "—"
        wtype = sample_comparison["water_type"] or "—"

        chem_rows = ""
        for item in sample_comparison["chemicals"]:
            chem_rows += (
                f"<tr><td><strong>{item['name']}</strong></td>"
                f"<td>{item['value']:.3f}</td>"
                f"<td>{item['median']:.3f}</td>"
                f"<td>{item['p25']:.3f} &ndash; {item['p75']:.3f}</td>"
                f"<td>{item['percentile']:.0f}th</td>"
                f"<td>{item['band']}</td></tr>\n"
            )
        if not chem_rows:
            chem_rows = (
                "<tr><td colspan='6' style='color:#888;font-style:italic'>"
                "No comparable chemical values available for this sample.</td></tr>"
            )

        chart_html = ""
        if "sample_focus" in images:
            chart_html = (
                f'<img src="data:image/png;base64,{images["sample_focus"]}" '
                f'alt="Focus sample vs population">'
            )

        focus_guide = _section_guide(
            what_for=(
                f"Places one selected sample against the <strong>{label}</strong> population "
                "used in this report. It answers: for each top chemical, is this tank "
                "<strong>low, typical, or high</strong> compared with the others?"
            ),
            how_rows=[
                ("This sample", "Measured value for that chemical"),
                ("Population median", "Typical middle value in this report&rsquo;s population"),
                ("P25&ndash;P75",
                 "The middle half of the population (interquartile range)"),
                ("Percentile",
                 "Share of the population at or below this sample (50th = middle)"),
                ("Band",
                 "Bottom 25% / Middle 50% / Top 25% &mdash; a plain-language label for that percentile"),
            ],
            example=(
                "If Phosphate is in the Top 25% band, this sample is higher than most tanks "
                "in this population for phosphate. That is a descriptive flag, not proof it "
                "caused the Run Quality score."
            ),
            how_to_use=[
                "Scan for chemicals in Bottom or Top 25% first.",
                "Cross-check those with the Key Findings and SHAP sections.",
                "Remember unlabeled RQ rows never trained the model but can still be compared here if present in the population slice.",
            ],
        )
        sample_focus_sec = f"""
    <section>
        <h2>Focus Sample vs Population</h2>
        {focus_guide}
        <div class="shap-card">
            <h3>Selected sample</h3>
            <table>
                <tr><th>Field</th><th>Value</th></tr>
                <tr><td>Sample ID</td><td><code>{sid}</code></td></tr>
                <tr><td>ATI Analysis ID</td><td><code>{aid}</code></td></tr>
                <tr><td>ATI Tank ID</td><td><code>{tid}</code></td></tr>
                <tr><td>Water Type</td><td>{wtype}</td></tr>
                <tr><td>Run Quality</td><td><strong>{rq}</strong> &mdash; {rq_name}
                    ({sample_comparison['n_same_rq']} of {sample_comparison['n_population']}
                    samples share this score)</td></tr>
            </table>
        </div>
        {chart_html}
        <table>
            <tr>
                <th>Chemical</th><th>This Sample</th><th>Population Median</th>
                <th>Typical Range (P25&ndash;P75)</th><th>Percentile</th><th>Band</th>
            </tr>
            {chem_rows}
        </table>
    </section>"""

    # ---- Shared reading guides for core sections ----
    exec_guide = _section_guide(
        what_for=(
            "A short plain-language briefing of what this analysis run found. Read this "
            "first; the charts below add detail and evidence."
        ),
        how_rows=[
            ("Each bullet", "One main takeaway: top chemical, direction, model choice, or salinity note"),
        ],
        how_to_use=[
            "Skim the bullets, then jump to Key Findings or SHAP for the chemicals named here.",
            "If a bullet surprises you, verify it in the box plots and model-agreement chart.",
        ],
    )
    dataset_guide = _section_guide(
        what_for=(
            "Describes the labeled dataset that trained this report: how many samples, "
            "how many chemistry features, and how Run Quality scores are distributed."
        ),
        how_rows=[
            ("Total samples", "Rows with a valid Run Quality used in training"),
            ("Chemical features", "ICP / water parameters retained after cleaning"),
            ("Table &amp; bar chart", "Count and share of each RQ score (0 Crash &hellip; 3 Excellent)"),
        ],
        example=(
            "If most bars sit on RQ 2 and 3 with only a few RQ 0s, crash patterns will be "
            "harder for the model to learn than excellent-run patterns."
        ),
        how_to_use=[
            "Check that each RQ score you care about has enough samples before trusting fine rankings.",
            "Rows without Run Quality never appear here &mdash; they were excluded from training.",
        ],
    )
    performance_guide = _section_guide(
        what_for=(
            "Shows how well Random Forest and XGBoost sorted Run Quality on "
            "<strong>held-out folds</strong> (cross-validation), and which model won. "
            "This is a sanity check that there is a learnable pattern &mdash; not a "
            "guarantee for the next unlabeled tank."
        ),
        how_rows=[
            ("Accuracy", "Share of fold predictions that matched the true RQ"),
            ("ROC AUC",
             "How well the model ranks better vs worse outcomes (1.0 = perfect separation; "
             "0.5 = no better than chance)"),
            ("Confidence badge", "Heuristic label based on sample size and score quality"),
            ("Primary model",
             f"The winner ({results['best_name']}) is used for SHAP and feature rankings below"),
        ],
        example=(
            "An AUC of 0.75 with Moderate confidence means the models found a useful signal, "
            "but individual tank predictions can still be wrong &mdash; especially for rare RQ scores."
        ),
        how_to_use=[
            "Use performance to decide how hard to lean on the rest of the report.",
            "Prefer driver rankings that also show up in Model Agreement and box plots.",
        ],
    )
    findings_guide = _section_guide(
        what_for=(
            "Turns model trends into two short action lists: chemicals that tend to look "
            "<strong>worse when elevated</strong>, and chemicals that tend to look "
            "<strong>better when elevated</strong>, plus groups that move together."
        ),
        how_rows=[
            ("Monitor &amp; Reduce",
             "Higher measured levels associated with poorer Run Quality in this dataset"),
            ("Maintain &amp; Protect",
             "Higher levels associated with better Run Quality"),
            ("Correlated groups",
             "Chemicals that rise/fall together &mdash; often worth managing as a set"),
        ],
        example=(
            "If Nitrate appears under Monitor &amp; Reduce, crash or poor runs tended to show "
            "higher nitrate than good runs in this data. Confirm with operations before "
            "changing a protocol."
        ),
        how_to_use=[
            "Treat these as investigation priorities, not automatic setpoints.",
            "Cross-check each name in Feature Importance, SHAP, and the box plots.",
        ],
    )
    importance_guide = _section_guide(
        what_for=(
            "Ranks chemicals by overall influence on the primary model&rsquo;s Run Quality "
            "predictions (mean |SHAP|). Longer bar = more influence across the dataset."
        ),
        how_rows=[
            ("Bar length", "How much that chemical moves predictions on average"),
            ("Top of the list", "Strongest overall drivers &mdash; start here"),
            ("Highlighted top 3", "The chemicals called out most often in the summary"),
        ],
        example=(
            "If Salinity is #1, changing salinity tends to move the model&rsquo;s output more "
            "than the other listed chemicals &mdash; for this labeled set."
        ),
        how_to_use=[
            "Use this as the shortlist of what matters overall.",
            "Open the Detailed SHAP section next to see <em>direction</em> (toward crash vs excellence).",
        ],
    )

    # ---- Assemble final HTML ----
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Crash Analysis Report &mdash; {label}</title>
<style>{_REPORT_CSS}</style>
</head>
<body>

<header>
    <h1>ATI Aquaculture Crash Analysis Report</h1>
    <div class="subtitle">{label}</div>
    <div class="dateline">{report_date} &middot; {report_time}</div>
</header>

<section>
    <h2>Executive Summary</h2>
    {exec_guide}
    <div class="exec-summary">
        {exec_html}
    </div>
</section>

<section>
    <h2>Dataset Overview</h2>
    {dataset_guide}
    <div class="metrics">
        <div class="metric"><div class="val">{conclusions['n_samples']}</div><div class="lbl">Total Samples</div></div>
        <div class="metric"><div class="val">{len(feat_names)}</div><div class="lbl">Chemical Features</div></div>
        <div class="metric"><div class="val">{len(results['class_labels'])}</div><div class="lbl">Quality Scores</div></div>
    </div>
    <table>
        <tr><th>Run Quality</th><th>Samples</th><th>Share</th></tr>
        {dist_rows}
    </table>
    <img src="data:image/png;base64,{images['distribution']}" alt="Distribution">
</section>

{sample_focus_sec}

<section>
    <h2>Model Performance</h2>
    {performance_guide}
    <div class="metrics">
        <div class="metric"><div class="val">{conclusions['accuracy']:.0%}</div><div class="lbl">Best Accuracy (CV)</div></div>
        <div class="metric"><div class="val">{conclusions['auc']:.2f}</div><div class="lbl">Best ROC AUC</div></div>
        <div class="metric"><div class="val"><span class="badge {conf_badge}">{conclusions['confidence']}</span></div><div class="lbl">Confidence</div></div>
    </div>
    <table>
        <tr><th>Model</th><th>Accuracy</th><th>ROC AUC</th><th>Status</th></tr>
        <tr><td>Random Forest</td><td>{rf_acc_str}</td><td>{rf_auc_str}</td><td>{rf_status}</td></tr>
        <tr><td>XGBoost</td><td>{xgb_acc_str}</td><td>{xgb_auc_str}</td><td>{xgb_status}</td></tr>
    </table>
    <p>The <strong>{results['best_name']}</strong> model was selected as the primary model based on
       higher cross-validated ROC AUC. All SHAP analysis and feature rankings below are based on
       this model.</p>
    <p>{conclusions['confidence_note']}</p>
</section>

<section>
    <h2>Key Findings &amp; Recommendations</h2>
    {findings_guide}

    <div class="alert-low">
        <h3>Monitor &amp; Reduce</h3>
        <p>These chemicals are associated with worse Run Quality when present at higher concentrations.</p>
        {keep_low_html}
    </div>

    <div class="alert-high">
        <h3>Maintain &amp; Protect</h3>
        <p>These chemicals are associated with better Run Quality when present at higher concentrations.</p>
        {keep_high_html}
    </div>

    <h3>Correlated Chemical Groups</h3>
    {corr_groups_html}
</section>

{salinity_sec}

{water_type_sec}

<section>
    <h2>Feature Importance</h2>
    {importance_guide}
    <img src="data:image/png;base64,{images['importance']}" alt="Feature Importance">
</section>

{agreement_sec}

{pdp_sec}

{boxplot_sec}

<section>
    <h2>Detailed SHAP Analysis ({results['best_name']})</h2>
    <div class="shap-guide">
        <h3>What this section is for</h3>
        <p>The model looks at a tank&rsquo;s chemistry and associates it with a Run Quality
           score (0 = crash &hellip; 3 = excellent). <strong>SHAP</strong> answers:
           for this outcome, which chemicals pushed the prediction that way, and in
           which direction?</p>
        <p>You get <strong>one plot per RQ score</strong>. The &ldquo;RQ 0 &mdash; Total Crash&rdquo;
           plot is only about what pushes toward or away from a crash score. The same
           idea applies for scores 1, 2, and 3. Rankings here come from the
           <strong>{results['best_name']}</strong> model.</p>

        <h3>How to read one graph</h3>
        <p>Think of each plot as a swarm of dots:</p>
        <table>
            <thead>
                <tr><th>What you see</th><th>What it means</th></tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Each row</strong></td>
                    <td>One chemical (top rows are usually more important for that RQ)</td>
                </tr>
                <tr>
                    <td><strong>Each dot</strong></td>
                    <td>One real sample / tank in this dataset</td>
                </tr>
                <tr>
                    <td><strong>Left &harr; right</strong></td>
                    <td>How that chemical affected the model&rsquo;s belief in
                        <em>this</em> RQ. Right = helped push <em>toward</em> this score;
                        left = pushed <em>away</em> from it</td>
                </tr>
                <tr>
                    <td><strong>Color</strong></td>
                    <td>How high or low that chemical was in that sample
                        (<strong style="color:#C0392B">red = high</strong>,
                         <strong style="color:#2E86C1">blue = low</strong>)</td>
                </tr>
            </tbody>
        </table>
        <p>Look for patterns like: when a chemical is red (high) and those dots sit on
           the right, high levels are associated with this RQ. If high (red) dots sit on
           the left, high levels make this RQ <em>less</em> likely.</p>

        <h3>Plain example</h3>
        <p>On the <strong>RQ 0 (Crash)</strong> plot, if Salinity dots that are
           <strong style="color:#C0392B">red</strong> sit mostly to the
           <strong>right</strong>, the model has learned that higher salinity tends to
           increase the chance of a crash score. If those red dots sit to the
           <strong>left</strong>, higher salinity tends to reduce crash likelihood.</p>
        <p>These are not lab &ldquo;safe limits.&rdquo; They show how this trained model
           used chemistry on your labeled runs.</p>

        <h3>How to use it without getting lost</h3>
        <ol>
            <li>Open the RQ you care about (usually <strong>0</strong> for crashes).</li>
            <li>Look at the <strong>top few chemicals</strong>.</li>
            <li>Ask only: when the color is high (red), are the dots right or left?</li>
            <li>Treat that as a <strong>lead to investigate</strong> with hatchery
                knowledge &mdash; not as proof that the chemical causes the outcome.</li>
        </ol>
        <p>The earlier &ldquo;Feature Importance&rdquo; chart says <em>what matters most
           overall</em>. These SHAP plots say <em>how</em> those chemicals tilt each
           specific Run Quality score.</p>
    </div>
    {shap_html}
</section>

{corr_sec}

{caveat_sec}

<footer>
    ATI Aquaculture Crash Prediction Model &middot; Report generated {report_date}
</footer>

</body>
</html>"""

    report_path = os.path.join(PLOT_DIR, f"crash_report{suffix}.html")
    with open(report_path, 'w') as f:
        f.write(html)
    print(f"  HTML report saved: {report_path}")

    # Auto-open in browser only when running as a standalone CLI script.
    # When called from the Streamlit app, the UI shows the report inline,
    # so we skip the auto-open to avoid a duplicate browser tab.
    if os.environ.get("ROBBOT_OPEN_REPORT") == "1":
        try:
            webbrowser.open(f"file://{os.path.abspath(report_path)}")
            print("  Opened report in browser.")
        except Exception:
            print("  Could not auto-open browser. Open the file manually.")

    return report_path


# =============================================================================
# SUMMARY REPORT
# =============================================================================
def print_crash_driver_summary(results, importance_df, label="All Water Types"):
    """Print per-Run-Quality breakdown of top chemical drivers."""
    print("\n" + "=" * 60)
    print(f"CRASH DRIVER ANALYSIS SUMMARY — {label.upper()}")
    print("=" * 60)

    X = results['X']
    y = results['y']
    feature_names = results['feature_names']
    present_scores = sorted(y.unique())

    print(f"\nDataset: {len(y)} samples")
    for score in present_scores:
        print(f"  Run Quality {score}: {(y == score).sum()} samples")

    print(f"\nModel Performance (cross-validated):")
    print(f"  Random Forest  -- Accuracy: {results['rf_acc'].mean():.1%}, "
          f"ROC AUC: {results['rf_auc'].mean():.2f}")
    print(f"  XGBoost        -- Accuracy: {results['xgb_acc'].mean():.1%}, "
          f"ROC AUC: {results['xgb_auc'].mean():.2f}")
    print(f"  >>> Primary model: {results['best_name']}")

    # Salinity spotlight
    if 'Salinity' in feature_names and 'Salinity' in X.columns:
        print(f"\n{'=' * 60}")
        print("SALINITY SPOTLIGHT")
        print(f"{'=' * 60}")
        sal_vals = X['Salinity'].values
        print(f"  Overall:  mean = {np.mean(sal_vals):.3f},  std = {np.std(sal_vals):.3f}")
        # Rank among features
        sal_rows = importance_df[importance_df['Feature'] == 'Salinity']
        if len(sal_rows) > 0:
            sal_rank = importance_df.index.get_loc(sal_rows.index[0]) + 1
            sal_imp = sal_rows.iloc[0]['Importance']
            print(f"  SHAP Rank: #{sal_rank} of {len(importance_df)} features  "
                  f"(importance = {sal_imp:.4f})")
        # Correlation trend (secondary)
        if np.std(sal_vals) > 0 and np.std(y.values) > 0:
            sal_corr = np.corrcoef(sal_vals, y.values.astype(float))[0, 1]
            if sal_corr < -0.1:
                trend = "higher salinity -> worse run quality"
            elif sal_corr > 0.1:
                trend = "higher salinity -> better run quality"
            else:
                trend = "no clear linear trend"
            print(f"  Correlation Trend: {trend}  (r = {sal_corr:.3f})")

        # SHAP Direction per Run Quality class
        rq_labels = {0: "Crash", 1: "Poor", 2: "Acceptable", 3: "Excellent"}
        class_labels = results.get('class_labels', [])
        shap_list = results.get('best_shap_values', [])
        sal_feat_idx = list(feature_names).index('Salinity') if 'Salinity' in feature_names else None
        if sal_feat_idx is not None and shap_list:
            print(f"\n  SHAP Direction per Run Quality (model-learned):")
            for cls_idx, shap_vals in enumerate(shap_list):
                rq_score = class_labels[cls_idx] if cls_idx < len(class_labels) else cls_idx
                mean_shap = float(np.mean(shap_vals[:, sal_feat_idx]))
                if mean_shap > 0.005:
                    direction = "high salinity pushes TOWARD this score"
                elif mean_shap < -0.005:
                    direction = "high salinity pushes AWAY from this score"
                else:
                    direction = "minimal effect on this score"
                print(f"    RQ {rq_score} ({rq_labels.get(rq_score, ''):<10s}):  "
                      f"mean SHAP = {mean_shap:+.4f}  ({direction})")

        # PSU Category Breakdown
        def _categorize_psu(val):
            if val < 12: return 'Low'
            elif val < 23: return 'Moderate'
            else: return 'High'

        psu_cats = pd.Series(sal_vals).apply(_categorize_psu)
        print(f"\n  PSU Category Breakdown:")
        print(f"    {'Category':<20s} {'n':>4s}  {'Mean RQ':>8s}  RQ Distribution")
        for cat, rng in [('Low', '0-11.9'), ('Moderate', '12-22.9'), ('High', '23+')]:
            cat_mask = psu_cats == cat
            n_cat = int(cat_mask.sum())
            if n_cat == 0:
                print(f"    {cat + ' (' + rng + ')':<20s} {n_cat:4d}  {'N/A':>8s}")
                continue
            cat_y = y.values[cat_mask.values]
            mean_rq = float(np.mean(cat_y.astype(float)))
            rq_dist = "  ".join(f"RQ{s}: {int((cat_y == s).sum())}" for s in present_scores)
            print(f"    {cat + ' (' + rng + ')':<20s} {n_cat:4d}  {mean_rq:8.2f}  [{rq_dist}]")

        # Per Run Quality mean salinity breakdown
        print(f"\n  Mean Salinity per Run Quality:")
        for score in present_scores:
            mask = y == score
            mean_val = X.loc[mask, 'Salinity'].mean()
            std_val = X.loc[mask, 'Salinity'].std()
            n = mask.sum()
            print(f"    Run Quality {score}  (n={n:2d}):  "
                  f"mean = {mean_val:.3f},  std = {std_val:.3f}")

    print(f"\n{'=' * 60}")
    print("TOP CRASH QUALITY DRIVERS (ranked by SHAP importance):")
    print("Mean chemical value broken down by Run Quality score (0=worst, 3=best)")
    print(f"{'=' * 60}")

    top_features = importance_df.head(10)
    for rank, (_, row) in enumerate(top_features.iterrows(), 1):
        feat = row['Feature']
        if feat not in feature_names:
            continue

        feat_values = X[feat].values

        # Overall trend: correlation between feature value and run quality score
        if np.std(feat_values) > 0 and np.std(y.values) > 0:
            correlation = np.corrcoef(feat_values, y.values.astype(float))[0, 1]
            if correlation > 0.1:
                trend = "higher values -> better run quality"
            elif correlation < -0.1:
                trend = "higher values -> worse run quality"
            else:
                trend = "no clear linear trend"
        else:
            trend = "insufficient variation"

        print(f"\n  #{rank}: {feat}  ({trend})")
        for score in present_scores:
            mask = y == score
            mean_val = X.loc[mask, feat].mean()
            n = mask.sum()
            print(f"       Run Quality {score}  (n={n:2d}):  mean = {mean_val:.3f}")

    if len(y) < 30:
        print(f"\n{'!' * 60}")
        print(f"CAUTION: Small dataset ({len(y)} samples).")
        print("Results are preliminary. Collect more data before making")
        print("operational decisions based on these findings.")
        print(f"{'!' * 60}")

    # Per-water-type breakdown in combined mode
    if results.get('combined_mode') and results.get('water_types') is not None:
        wt = results['water_types']
        water_types = [t for t in wt.unique() if t and t.lower() not in ('', 'nan')]
        if len(water_types) >= 2:
            print(f"\n{'=' * 60}")
            print("PER-WATER-TYPE BREAKDOWN")
            print(f"{'=' * 60}")
            for wtype in sorted(water_types):
                mask = wt == wtype
                n_wt = mask.sum()
                print(f"\n  --- {wtype} Water ({n_wt} samples) ---")
                for rank, (_, row) in enumerate(top_features.iterrows(), 1):
                    feat = row['Feature']
                    if feat not in feature_names:
                        continue
                    fv = X.loc[mask, feat].values
                    yv = y.loc[mask].values
                    if np.std(fv) > 0 and np.std(yv) > 0:
                        c = np.corrcoef(fv, yv.astype(float))[0, 1]
                        if c > 0.1:
                            trend = "keep high"
                        elif c < -0.1:
                            trend = "keep low"
                        else:
                            trend = "monitor"
                    else:
                        trend = "insufficient data"
                    print(f"    #{rank}: {feat}  ({trend})")

    print(f"\nPlots saved to: {PLOT_DIR}/")


# =============================================================================
# PIPELINE RUNNER
# =============================================================================
def run_pipeline(df, water_type_filter=None, suffix="", label="All Water Types",
                 combined_mode=False, focus_sample=None):
    """Run the full ML pipeline for a given water type filter.

    When combined_mode=True, one model is trained on all data (with water type
    as a feature) but findings are split and reported per water type.

    focus_sample: optional Sample ID / Analysis ID / Tank ID to highlight in the
    HTML report against this population.
    """

    # Filter by water type if specified
    if water_type_filter:
        df_filtered = df[
            df[CATEGORICAL_COLUMN].astype(str).str.strip() == water_type_filter
        ].copy()
        print(f"\nFiltered to '{water_type_filter}': {len(df_filtered)} rows")
        if len(df_filtered) == 0:
            print(f"ERROR: No rows found with Water Types Submitted = '{water_type_filter}'")
            return
    else:
        df_filtered = df

    # Preprocess
    print(f"\n[Preprocessing — {label}]")
    X, y, feature_names, water_types, meta = preprocess_data(df_filtered)
    if X is None:
        return

    # Train models
    print(f"\n[Training — {label}]")
    results = train_models(X, y, feature_names)

    # Store water type info for combined-mode reporting
    results['water_types'] = water_types
    results['combined_mode'] = combined_mode
    results['meta'] = meta

    # SHAP analysis
    print(f"\n[SHAP Analysis — {label}]")
    results = compute_shap_values(results)

    # Visualize and summarize
    print(f"\n[Visualizations — {label}]")
    importance_df = plot_feature_importance(results, suffix=suffix)
    plot_shap_summary(results, suffix=suffix)
    plot_correlation_heatmap(results, importance_df, suffix=suffix)
    print_crash_driver_summary(results, importance_df, label=label)

    # Generate HTML report
    print(f"\n[HTML Report — {label}]")
    report_path = generate_html_report(
        results, importance_df, suffix=suffix, label=label,
        focus_sample=focus_sample,
    )

    top_drivers = []
    if importance_df is not None and len(importance_df):
        for _, row in importance_df.head(5).iterrows():
            top_drivers.append({
                "name": str(row["Feature"]),
                "importance": float(row["Importance"]),
            })

    cm = results.get("confusion_matrix")
    labels = results.get("confusion_labels") or []
    confusion = None
    if cm is not None and len(labels):
        confusion = {
            "labels": [f"RQ {c}" for c in labels],
            "matrix": cm.astype(int).tolist(),
        }

    summary = {
        "label": label,
        "best_name": results.get("best_name"),
        "accuracy": float(results["best_acc"].mean()) if results.get("best_acc") is not None else None,
        "auc": float(results["best_auc"].mean()) if results.get("best_auc") is not None else None,
        "n_samples": int(len(results["y"])) if results.get("y") is not None else 0,
        "n_folds": int(results.get("n_folds") or 0),
        "underpowered": bool(results.get("underpowered")),
        "min_class_count": int(results.get("min_class_count") or 0),
        "top_drivers": top_drivers,
        "driver_stability": results.get("driver_stability") or [],
        "confusion": confusion,
        "focus_sample": focus_sample,
    }
    return {"report_path": report_path, "summary": summary}
