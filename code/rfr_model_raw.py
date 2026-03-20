"""
rfr_model_raw.py  –  RFR Baseline on Raw (Unwrangled) diamonds.csv
===================================================================
Trains a single RFR on all 9 features from the raw diamonds.csv dataset.
No data cleaning is performed. Categoricals are ordinal-encoded inline.
log_price is computed inline. Evaluates on validation and test and
produces all Phase 1 visuals for comparison against the wrangled RFR.

Usage:
    python rfr_model_raw.py                       # looks for diamonds.csv
    python rfr_model_raw.py diamonds.csv          # custom input path

Output:
    ./rfr_results_raw_<timestamp>/
        ├── 01_val_predicted_vs_actual.png
        ├── 02_val_residuals.png
        ├── 03_val_and_test_predicted_vs_actual.png
        ├── metrics_summary.txt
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tqdm import tqdm


# ── CONFIG ───────────────────────────────────────────────────────────────────
FEATURES    = ['carat', 'depth', 'table', 'cut', 'color', 'clarity', 'x', 'y', 'z']
TARGET      = 'log_price'
N_ESTIMATORS = 300
RANDOM_STATE = 42

# Train / Val / Test split: 70 / 15 / 15
VAL_SIZE    = 0.15
TEST_SIZE   = 0.15   # as fraction of full dataset

# ── CLI ──────────────────────────────────────────────────────────────────────
args     = sys.argv[1:]
IN_PATH  = Path(args[0]) if len(args) > 0 else Path("diamonds.csv")

if not IN_PATH.exists():
    sys.exit(f"ERROR: input file not found – {IN_PATH}")

# ── OUTPUT DIR ───────────────────────────────────────────────────────────────
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR   = Path(f"../results/rfr_results_raw_{timestamp}")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"\n{'='*60}")
print(f"OUTPUT DIR : {OUT_DIR}/")
print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error (on raw price scale)."""
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)))


def compute_metrics(y_true_log: np.ndarray,
                    y_pred_log: np.ndarray,
                    label: str) -> dict:
    """
    Compute all metrics. Model predicts log_price; we back-transform to
    raw price for wMAPE so it is on the interpretable dollar scale.
    RMSE, MAE, R² are kept in log-price space (consistent with training).
    """
    y_true_price = np.exp(y_true_log)
    y_pred_price = np.exp(y_pred_log)

    metrics = {
        "split"  : label,
        "R2"     : r2_score(y_true_price, y_pred_price),
        "RMSE"   : np.sqrt(mean_squared_error(y_true_price, y_pred_price)),
        "MAE"    : mean_absolute_error(y_true_price, y_pred_price),
        "wMAPE"  : wmape(y_true_price, y_pred_price),
    }
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("[1/5] Loading data and splitting into train / val / test ...")
df = pd.read_csv(IN_PATH, index_col=0)

# ── Ordinal encode categoricals inline (no CSV editing) ──────────────────────
# Same ordinal mappings used by the wrangler for consistency
cut_map     = {'Fair': 0, 'Good': 1, 'Very Good': 2, 'Premium': 3, 'Ideal': 4}
color_map   = {'J': 0, 'I': 1, 'H': 2, 'G': 3, 'F': 4, 'E': 5, 'D': 6}
clarity_map = {'I1': 0, 'SI2': 1, 'SI1': 2, 'VS2': 3,
               'VS1': 4, 'VVS2': 5, 'VVS1': 6, 'IF': 7}
df['cut']     = df['cut'].map(cut_map)
df['color']   = df['color'].map(color_map)
df['clarity'] = df['clarity'].map(clarity_map)

# ── Compute log_price inline ──────────────────────────────────────────────────
# No cleaning performed — raw data used as-is including duplicates,
# zero-dimension rows, and outliers
df['log_price'] = np.log(df['price'])

X = df[FEATURES].values
y = df[TARGET].values

# First cut off test set
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)
# Then split remaining into train / val
val_fraction = VAL_SIZE / (1.0 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=val_fraction,
    random_state=RANDOM_STATE
)

print(f"    Train : {len(X_train):,} rows  ({len(X_train)/len(df)*100:.1f}%)")
print(f"    Val   : {len(X_val):,}  rows  ({len(X_val)/len(df)*100:.1f}%)")
print(f"    Test  : {len(X_test):,}  rows  ({len(X_test)/len(df)*100:.1f}%)")


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRAIN
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[2/5] Training RFR  (n_estimators={N_ESTIMATORS}) ...")

# tqdm wraps the warm_start loop so we see tree-by-tree progress
model = RandomForestRegressor(
    n_estimators=1,
    warm_start=True,
    n_jobs=-1,
    random_state=RANDOM_STATE
)

with tqdm(total=N_ESTIMATORS, desc="    Growing trees", unit="tree",
          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} trees [{elapsed}<{remaining}]") as pbar:
    for i in range(1, N_ESTIMATORS + 1):
        model.set_params(n_estimators=i)
        model.fit(X_train, y_train)
        pbar.update(1)

print("    Training complete.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. PREDICT & METRICS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/5] Generating predictions and computing metrics ...")

with tqdm(total=3, desc="    Predicting", unit="split",
          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} splits") as pbar:
    y_pred_train = model.predict(X_train);  pbar.update(1)
    y_pred_val   = model.predict(X_val);    pbar.update(1)
    y_pred_test  = model.predict(X_test);   pbar.update(1)

metrics_train = compute_metrics(y_train, y_pred_train, "train")
metrics_val   = compute_metrics(y_val,   y_pred_val,   "val")
metrics_test  = compute_metrics(y_test,  y_pred_test,  "test")

metrics_df = pd.DataFrame([metrics_train, metrics_val, metrics_test])
metrics_df.to_csv(OUT_DIR / "metrics_summary.txt", index=False)

print("\n    ── Metrics Summary ──────────────────────────────────")
print(metrics_df.to_string(index=False, float_format="%.4f"))
print()


# ─────────────────────────────────────────────────────────────────────────────
# 4. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print("[4/5] Generating plots ...")

# Back-transform to raw price for all scatter / residual plots
y_train_price     = np.exp(y_train)
y_val_price       = np.exp(y_val)
y_test_price      = np.exp(y_test)
y_pred_val_price  = np.exp(y_pred_val)
y_pred_test_price = np.exp(y_pred_test)

plot_tasks = [
    "01 – Val predicted vs actual",
    "02 – Val residuals histogram",
    "03 – Val + Test predicted vs actual (side-by-side)",
    "04 – Feature importance",
    "05 – Residuals vs predicted",
]

with tqdm(total=len(plot_tasks), desc="    Plotting", unit="plot",
          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} plots") as pbar:

    # ── PLOT 01: Val Predicted vs Actual ─────────────────────────────────────
    mv = metrics_val
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_val_price, y_pred_val_price,
               alpha=0.15, s=6, color='steelblue', rasterized=True)
    lim_min = min(y_val_price.min(), y_pred_val_price.min()) * 0.97
    lim_max = max(y_val_price.max(), y_pred_val_price.max()) * 1.03
    ax.plot([lim_min, lim_max], [lim_min, lim_max],
            'r--', linewidth=1.2, label='Ideal (y=x)')
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel('Actual price ($)', fontsize=12)
    ax.set_ylabel('Predicted price ($)', fontsize=12)
    ax.set_title(
        f"rfr | Val: R²={mv['R2']:.3f}  RMSE={mv['RMSE']:.3f}  wMAPE={mv['wMAPE']:.3f}",
        fontsize=12, fontweight='bold'
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '01_val_predicted_vs_actual.png', dpi=150)
    plt.close()
    pbar.update(1)

    # ── PLOT 02: Val Residuals Histogram ──────────────────────────────────────
    residuals_val = y_pred_val_price - y_val_price
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(residuals_val, bins=80, color='steelblue', edgecolor='white', linewidth=0.3)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.2, label='Zero error')
    ax.set_xlabel('Residual ($) — pred minus actual', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('rfr | Val residuals (pred − actual)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '02_val_residuals.png', dpi=150)
    plt.close()
    pbar.update(1)

    # ── PLOT 03: Val + Test Side-by-Side ─────────────────────────────────────
    mt = metrics_test
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, y_true_p, y_pred_p, m, label in [
        (axes[0], y_val_price,  y_pred_val_price,  mv, "Val"),
        (axes[1], y_test_price, y_pred_test_price, mt, "Test"),
    ]:
        ax.scatter(y_true_p, y_pred_p,
                   alpha=0.12, s=5, color='steelblue', rasterized=True)
        lim_min = min(y_true_p.min(), y_pred_p.min()) * 0.97
        lim_max = max(y_true_p.max(), y_pred_p.max()) * 1.03
        ax.plot([lim_min, lim_max], [lim_min, lim_max],
                'r--', linewidth=1.2, label='Ideal (y=x)')
        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_xlabel('Actual price ($)', fontsize=11)
        ax.set_ylabel('Predicted price ($)', fontsize=11)
        ax.set_title(
            f"rfr | {label}: R²={m['R2']:.3f}  RMSE={m['RMSE']:.3f}  wMAPE={m['wMAPE']:.3f}",
            fontsize=11, fontweight='bold'
        )
        ax.legend(fontsize=9)
        ax.text(0.03, 0.95, label, transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top',
                color='dimgray')
    plt.tight_layout()
    plt.savefig(OUT_DIR / '03_val_and_test_predicted_vs_actual.png', dpi=150)
    plt.close()
    pbar.update(1)
        
    # ── PLOT 04: Feature Importance ──────────────────────────────────────────
    importances = model.feature_importances_
    indices = np.argsort(importances)  # ascending so most important is at top
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([FEATURES[i] for i in indices], importances[indices], color='steelblue')
    ax.set_xlabel('Importance (mean decrease in impurity)', fontsize=11)
    ax.set_title('RFR Raw | Feature Importance (all 9 features)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT_DIR / '04_feature_importance.png', dpi=150)
    plt.close()
    pbar.update(1)   

    # ── PLOT 05: Residuals vs Predicted ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred_val_price, residuals_val,
               alpha=0.15, s=6, color='steelblue', rasterized=True)
    ax.axhline(0, color='red', linestyle='--', linewidth=1.2, label='Zero error')
    ax.set_xlabel('Predicted price ($)', fontsize=11)
    ax.set_ylabel('Residual ($) — pred minus actual', fontsize=11)
    ax.set_title('RFR | Val residuals vs predicted price', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '05_residuals_vs_predicted.png', dpi=150)
    plt.close()
    pbar.update(1)






# ─────────────────────────────────────────────────────────────────────────────
# 5. SAVE RUN CONFIG
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/5] Saving run config ...")

config_lines = [
    f"timestamp       : {timestamp}",
    f"input_file      : {IN_PATH.resolve()}",
    f"dataset         : RAW diamonds.csv — no cleaning performed",
    f"encoding        : ordinal inline (cut, color, clarity)",
    f"features        : {FEATURES}",
    f"target          : log_price (computed inline via np.log(price))",
    f"n_estimators    : {N_ESTIMATORS}",
    f"random_state    : {RANDOM_STATE}",
    f"train_rows      : {len(X_train)}",
    f"val_rows        : {len(X_val)}",
    f"test_rows       : {len(X_test)}",
    "",
    "── Metrics ──────────────────────────────────────────────────",
]
for _, row in metrics_df.iterrows():
    config_lines.append(
        f"  {row['split']:6s}  R²={row['R2']:.4f}  RMSE={row['RMSE']:.4f}"
        f"  MAE={row['MAE']:.4f}  wMAPE={row['wMAPE']:.4f}"
    )

with open(OUT_DIR / "run_config.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(config_lines) + "\n")

print(f"\n{'='*60}")
print(f"ALL DONE  →  {OUT_DIR}/")
print(f"  01_val_predicted_vs_actual.png")
print(f"  02_val_residuals.png")
print(f"  03_val_and_test_predicted_vs_actual.png")
print(f"  metrics_summary.txt")
print(f"  run_config.txt")
print(f"{'='*60}\n")

