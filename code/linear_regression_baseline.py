"""
linear_regression_baseline.py  –  Linear Regression Baseline Model
====================================================================
Trains a LinearRegression model on the raw diamonds.csv dataset,
evaluates performance on train/val/test, and produces all plots
for comparison against the RFR.

Usage:
    python linear_regression_baseline.py                  # looks for diamonds.csv
    python linear_regression_baseline.py diamonds.csv     # custom input path

Output:
    ./linear_regression_results_<timestamp>/
        ├── 01_val_predicted_vs_actual.png
        ├── 02_val_residuals.png
        ├── 03_val_and_test_predicted_vs_actual.png
        ├── 04_feature_coefficients.png
        ├── 05_residuals_vs_predicted.png
        ├── metrics_summary.csv
        └── run_config.txt

Requirements:
    pip install scikit-learn pandas numpy matplotlib tqdm
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tqdm import tqdm


# ── CONFIG ───────────────────────────────────────────────────────────────────
TARGET       = 'price'
RANDOM_STATE = 42
VAL_SIZE     = 0.15
TEST_SIZE    = 0.15

# ── CLI ──────────────────────────────────────────────────────────────────────
args    = sys.argv[1:]
IN_PATH = Path(args[0]) if len(args) > 0 else Path("diamonds.csv")

if not IN_PATH.exists():
    sys.exit(f"ERROR: input file not found – {IN_PATH}")

# ── OUTPUT DIR ───────────────────────────────────────────────────────────────
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR   = Path(f"linear_regression_results_{timestamp}")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"\n{'='*60}")
print(f"OUTPUT DIR : {OUT_DIR}/")
print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error on raw price."""
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)))


def compute_metrics(y_true: np.ndarray,
                    y_pred: np.ndarray,
                    label: str) -> dict:
    """R², RMSE, MAE, wMAPE — all in raw price space."""
    return {
        "split" : label,
        "R2"    : r2_score(y_true, y_pred),
        "RMSE"  : np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE"   : mean_absolute_error(y_true, y_pred),
        "wMAPE" : wmape(y_true, y_pred),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────────────────────────────────────────
print("[1/5] Loading and preprocessing diamonds.csv ...")

df = pd.read_csv(IN_PATH, index_col=0)

# Drop any rows with missing values just in case
df = df.dropna()

# One-hot encode the three categorical columns
# drop_first=False keeps all levels for full interpretability
df_encoded = pd.get_dummies(df, columns=['cut', 'color', 'clarity'],
                             drop_first=False)

# Separate features and target
# All columns except price are features
feature_cols = [c for c in df_encoded.columns if c != TARGET]
X_raw = df_encoded[feature_cols].values.astype(float)
y     = df_encoded[TARGET].values.astype(float)

print(f"    Rows           : {len(df):,}")
print(f"    Features after one-hot encoding : {len(feature_cols)}")
print(f"    Feature columns: {feature_cols}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[2/5] Splitting into train / val / test (70/15/15) ...")

X_temp, X_test_raw, y_temp, y_test = train_test_split(
    X_raw, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
val_fraction = VAL_SIZE / (1.0 - TEST_SIZE)
X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_fraction, random_state=RANDOM_STATE
)

print(f"    Train : {len(X_train_raw):,} rows  ({len(X_train_raw)/len(df)*100:.1f}%)")
print(f"    Val   : {len(X_val_raw):,}  rows  ({len(X_val_raw)/len(df)*100:.1f}%)")
print(f"    Test  : {len(X_test_raw):,}  rows  ({len(X_test_raw)/len(df)*100:.1f}%)")


# ─────────────────────────────────────────────────────────────────────────────
# 3. SCALE
# ─────────────────────────────────────────────────────────────────────────────
# Fit scaler on TRAINING DATA ONLY — never fit on val or test
# This prevents data leakage
print(f"\n[3/5] Scaling features (fit on train only) ...")

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_val   = scaler.transform(X_val_raw)
X_test  = scaler.transform(X_test_raw)

print(f"    StandardScaler fit on {len(X_train):,} training rows.")
print(f"    Applied to val and test without refitting.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[4/5] Training LinearRegression model ...")

with tqdm(total=3, desc="    Fitting & predicting", unit="step",
          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} steps") as pbar:

    model = LinearRegression()
    model.fit(X_train, y_train)
    pbar.update(1)

    y_pred_train = model.predict(X_train)
    y_pred_val   = model.predict(X_val)
    pbar.update(1)

    y_pred_test  = model.predict(X_test)
    pbar.update(1)

metrics_train = compute_metrics(y_train, y_pred_train, "train")
metrics_val   = compute_metrics(y_val,   y_pred_val,   "val")
metrics_test  = compute_metrics(y_test,  y_pred_test,  "test")

metrics_df = pd.DataFrame([metrics_train, metrics_val, metrics_test])
metrics_df.to_csv(OUT_DIR / "metrics_summary.csv", index=False)

print("\n    ── Metrics Summary ──────────────────────────────────")
print(metrics_df.to_string(index=False, float_format="%.4f"))
print()


# ─────────────────────────────────────────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print("[5/5] Generating plots ...")

plot_tasks = [
    "01 – Val predicted vs actual",
    "02 – Val residuals histogram",
    "03 – Val + Test predicted vs actual (side-by-side)",
    "04 – Feature coefficients",
    "05 – Residuals vs predicted",
]

with tqdm(total=len(plot_tasks), desc="    Plotting", unit="plot",
          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} plots") as pbar:

    mv = metrics_val
    mt = metrics_test

    # ── PLOT 01: Val Predicted vs Actual ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_val, y_pred_val,
               alpha=0.15, s=6, color='steelblue', rasterized=True)
    lim_min = min(y_val.min(), y_pred_val.min()) * 0.97
    lim_max = max(y_val.max(), y_pred_val.max()) * 1.03
    ax.plot([lim_min, lim_max], [lim_min, lim_max],
            'r--', linewidth=1.2, label='Ideal (y=x)')
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel('Actual price ($)', fontsize=12)
    ax.set_ylabel('Predicted price ($)', fontsize=12)
    ax.set_title(
        f"Linear Regression | Val: R²={mv['R2']:.3f}  RMSE={mv['RMSE']:.0f}  wMAPE={mv['wMAPE']:.3f}",
        fontsize=12, fontweight='bold'
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '01_val_predicted_vs_actual.png', dpi=150)
    plt.close()
    pbar.update(1)

    # ── PLOT 02: Val Residuals Histogram ─────────────────────────────────────
    residuals_val = y_pred_val - y_val
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(residuals_val, bins=80, color='steelblue',
            edgecolor='white', linewidth=0.3)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.2, label='Zero error')
    ax.set_xlabel('Residual ($) — pred minus actual', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Linear Regression | Val residuals (pred − actual)',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '02_val_residuals.png', dpi=150)
    plt.close()
    pbar.update(1)

    # ── PLOT 03: Val + Test Side-by-Side ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, y_true, y_pred, m, label in [
        (axes[0], y_val,  y_pred_val,  mv, "Val"),
        (axes[1], y_test, y_pred_test, mt, "Test"),
    ]:
        ax.scatter(y_true, y_pred,
                   alpha=0.12, s=5, color='steelblue', rasterized=True)
        lim_min = min(y_true.min(), y_pred.min()) * 0.97
        lim_max = max(y_true.max(), y_pred.max()) * 1.03
        ax.plot([lim_min, lim_max], [lim_min, lim_max],
                'r--', linewidth=1.2, label='Ideal (y=x)')
        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_xlabel('Actual price ($)', fontsize=11)
        ax.set_ylabel('Predicted price ($)', fontsize=11)
        ax.set_title(
            f"Linear Regression | {label}: R²={m['R2']:.3f}  "
            f"RMSE={m['RMSE']:.0f}  wMAPE={m['wMAPE']:.3f}",
            fontsize=11, fontweight='bold'
        )
        ax.legend(fontsize=9)
        ax.text(0.03, 0.95, label, transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top', color='dimgray')
    plt.tight_layout()
    plt.savefig(OUT_DIR / '03_val_and_test_predicted_vs_actual.png', dpi=150)
    plt.close()
    pbar.update(1)

    # ── PLOT 04: Feature Coefficients ────────────────────────────────────────
    # Coefficients are the linear model's equivalent of feature importance.
    # Positive = pushes price up, negative = pushes price down.
    # Because features are standardized, magnitudes are directly comparable.
    coefs      = model.coef_
    coef_df    = pd.DataFrame({'feature': feature_cols, 'coefficient': coefs})
    coef_df    = coef_df.reindex(
        coef_df['coefficient'].abs().sort_values().index
    )

    colors = ['#e05c2a' if c < 0 else 'steelblue'
              for c in coef_df['coefficient']]

    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_cols) * 0.35)))
    ax.barh(coef_df['feature'], coef_df['coefficient'], color=colors)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Coefficient (standardized — comparable across features)',
                  fontsize=11)
    ax.set_title(
        'Linear Regression | Feature Coefficients\n'
        '(blue = positive effect on price, orange = negative)',
        fontsize=12, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / '04_feature_coefficients.png', dpi=150)
    plt.close()
    pbar.update(1)

    # ── PLOT 05: Residuals vs Predicted ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred_val, residuals_val,
               alpha=0.15, s=6, color='steelblue', rasterized=True)
    ax.axhline(0, color='red', linestyle='--', linewidth=1.2, label='Zero error')
    ax.set_xlabel('Predicted price ($)', fontsize=11)
    ax.set_ylabel('Residual ($) — pred minus actual', fontsize=11)
    ax.set_title('Linear Regression | Val residuals vs predicted price',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '05_residuals_vs_predicted.png', dpi=150)
    plt.close()
    pbar.update(1)


# ─────────────────────────────────────────────────────────────────────────────
# 6. SAVE RUN CONFIG
# ─────────────────────────────────────────────────────────────────────────────
config_lines = [
    f"timestamp         : {timestamp}",
    f"input_file        : {IN_PATH.resolve()}",
    f"model             : LinearRegression (sklearn)",
    f"encoding          : one-hot (cut, color, clarity)",
    f"scaling           : StandardScaler (fit on train only)",
    f"target            : {TARGET} (raw price, not log-transformed)",
    f"n_features_raw    : 9 (carat, cut, color, clarity, depth, table, x, y, z)",
    f"n_features_encoded: {len(feature_cols)}",
    f"random_state      : {RANDOM_STATE}",
    f"train_rows        : {len(X_train)}",
    f"val_rows          : {len(X_val)}",
    f"test_rows         : {len(X_test)}",
    "",
    "── Metrics ──────────────────────────────────────────────────",
]
for _, row in metrics_df.iterrows():
    config_lines.append(
        f"  {row['split']:6s}  R²={row['R2']:.4f}  RMSE={row['RMSE']:.2f}"
        f"  MAE={row['MAE']:.2f}  wMAPE={row['wMAPE']:.4f}"
    )

with open(OUT_DIR / "run_config.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(config_lines) + "\n")

print(f"\n{'='*60}")
print(f"ALL DONE  →  {OUT_DIR}/")
print(f"  01_val_predicted_vs_actual.png")
print(f"  02_val_residuals.png")
print(f"  03_val_and_test_predicted_vs_actual.png")
print(f"  04_feature_coefficients.png")
print(f"  05_residuals_vs_predicted.png")
print(f"  metrics_summary.csv")
print(f"  run_config.txt")
print(f"{'='*60}\n")

# ─────────────────────────────────────────────────────────────────────────────
# WHY ONE-HOT ENCODING FOR LINEAR REGRESSION ON RAW DATA
# ─────────────────────────────────────────────────────────────────────────────
#
# The three categorical columns in diamonds.csv — cut, color, and clarity —
# contain string labels like "Ideal", "Premium", "E", "SI2" etc. Ordinal
# encoding converts these to integers (e.g. Fair=0, Good=1, Ideal=4), which
# forces the linear model to treat the categories as if they sit on a
# perfectly evenly-spaced numeric scale. LinearRegression will then fit a
# single slope coefficient across all those integer steps, implying that the
# price difference between Fair and Good is identical to the difference between
# Premium and Ideal — an assumption that is almost certainly wrong. One-hot
# encoding instead creates a separate binary column for each category level,
# giving the model a completely independent coefficient per level with no
# implied ordering or equal spacing. This is the statistically correct
# treatment for a linear model when category labels carry no inherent numeric
# meaning. Note that the Random Forest had no such concern — tree-based models
# find their own splits and are indifferent to whether ordinal integers are
# evenly spaced, which is why ordinal encoding was acceptable there.
#
