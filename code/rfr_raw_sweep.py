"""
rfr_phase2_raw.py  –  Phase 2 Combinatorial Sweep on Raw diamonds.csv
======================================================================
Trains an RFR on every possible feature subset (511 total for 9 features)
across a range of n_estimators using the raw diamonds.csv dataset.
No data cleaning. Categoricals ordinal-encoded inline. log_price inline.

Usage:
    python rfr_phase2_raw.py                      # looks for diamonds.csv
    python rfr_phase2_raw.py diamonds.csv         # custom input path

Output:
    ./rfr_phase2_results_raw_<timestamp>/
        ├── 01_bestbyk_wMAPE.png
        ├── 02_bestbyk_RMSE.png
        ├── 03_bestbyk_MAE.png
        ├── 04_bestbyk_R2.png
        ├── 05_combosweep_wMAPE.png
        ├── 06_combosweep_MAE.png
        ├── 07_combosweep_RMSE.png
        ├── 08_combosweep_R2.png
        ├── 09_heatmap_wMAPE.png
        ├── 10_heatmap_MAE.png
        ├── 11_heatmap_RMSE.png
        ├── 12_heatmap_R2.png
        ├── 13_best_model_feature_importance.png
        ├── 14_best_model_val_and_test_scatter.png
        ├── 15_best_model_val_residuals.png
        ├── 16_top15_combos_wMAPE_bar.png
        ├── all_results.csv
        ├── top5_per_subset_size.csv
        └── run_config.txt

Requirements:
    pip install scikit-learn pandas numpy matplotlib tqdm
"""

import sys
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from pathlib import Path
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tqdm import tqdm


# ── CONFIG ───────────────────────────────────────────────────────────────────
FEATURES     = ['carat', 'depth', 'table', 'cut', 'color', 'clarity', 'x', 'y', 'z']
TARGET       = 'log_price'
RANDOM_STATE = 42

# n_estimators values to sweep — warm_start means trees are added
# incrementally so we never retrain from scratch
N_EST_VALUES = [1, 51, 101, 151, 201, 251, 301, 351]

# Train / Val / Test  →  70 / 15 / 15
VAL_SIZE  = 0.15
TEST_SIZE = 0.15

# ── CLI ──────────────────────────────────────────────────────────────────────
args    = sys.argv[1:]
IN_PATH = Path(args[0]) if len(args) > 0 else Path("diamonds/diamonds.csv")

if not IN_PATH.exists():
    sys.exit(f"ERROR: input file not found – {IN_PATH}")

# ── OUTPUT DIR ───────────────────────────────────────────────────────────────
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR   = Path(f"../results/rfr_phase2_results_raw_{timestamp}")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"\n{'='*60}")
print(f"OUTPUT DIR : {OUT_DIR}/")
print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """wMAPE computed on raw price (back-transformed from log)."""
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)))


def compute_metrics(y_true_log: np.ndarray,
                    y_pred_log: np.ndarray) -> dict:
    """
    R², RMSE, MAE, and wMAPE all computed in raw dollar space (back-transformed).
    """
    y_true_price = np.exp(y_true_log)
    y_pred_price = np.exp(y_pred_log)
    
    return {
        "R2"   : r2_score(y_true_price, y_pred_price),
        "RMSE" : np.sqrt(mean_squared_error(y_true_price, y_pred_price)),
        "MAE"  : mean_absolute_error(y_true_price, y_pred_price),
        "wMAPE": wmape(y_true_price, y_pred_price),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("[1/4] Loading data and splitting into train / val / test ...")
df = pd.read_csv(IN_PATH, index_col=0)

# ── Ordinal encode categoricals inline (no CSV editing) ──────────────────────
cut_map     = {'Fair': 0, 'Good': 1, 'Very Good': 2, 'Premium': 3, 'Ideal': 4}
color_map   = {'J': 0, 'I': 1, 'H': 2, 'G': 3, 'F': 4, 'E': 5, 'D': 6}
clarity_map = {'I1': 0, 'SI2': 1, 'SI1': 2, 'VS2': 3,
               'VS1': 4, 'VVS2': 5, 'VVS1': 6, 'IF': 7}
df['cut']     = df['cut'].map(cut_map)
df['color']   = df['color'].map(color_map)
df['clarity'] = df['clarity'].map(clarity_map)

# ── Compute log_price inline ──────────────────────────────────────────────────
# No cleaning performed — raw data used as-is
df['log_price'] = np.log(df['price'])

X_all = df[FEATURES].values
y_all = df[TARGET].values

X_temp, X_test, y_temp, y_test = train_test_split(
    X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
val_fraction = VAL_SIZE / (1.0 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_fraction, random_state=RANDOM_STATE
)

print(f"    Train : {len(X_train):,} rows")
print(f"    Val   : {len(X_val):,}  rows")
print(f"    Test  : {len(X_test):,}  rows")


# ─────────────────────────────────────────────────────────────────────────────
# 2. COMBINATORIAL SWEEP
# ─────────────────────────────────────────────────────────────────────────────
# Build all subsets: k=1 through k=6
all_subsets = []
for k in range(1, len(FEATURES) + 1):
    for combo in itertools.combinations(range(len(FEATURES)), k):
        all_subsets.append(combo)

total_subsets   = len(all_subsets)          # 63
total_n_est     = len(N_EST_VALUES)
max_n_est       = max(N_EST_VALUES)

print(f"\n[2/4] Running combinatorial sweep ...")
print(f"    Feature subsets : {total_subsets}")
print(f"    n_est values    : {N_EST_VALUES}")
print(f"    Total models    : {total_subsets * total_n_est}\n")

results = []

# Outer progress bar — one tick per subset
with tqdm(total=total_subsets, desc="    Subsets", unit="subset",
          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} subsets [{elapsed}<{remaining}]") as pbar_outer:

    for col_indices in all_subsets:
        feat_names  = [FEATURES[i] for i in col_indices]
        subset_size = len(feat_names)

        Xtr = X_train[:, col_indices]
        Xvl = X_val[:,   col_indices]

        # Use warm_start so trees accumulate rather than retraining from scratch
        model = RandomForestRegressor(
            n_estimators=1,
            warm_start=True,
            n_jobs=-1,
            random_state=RANDOM_STATE
        )

        prev_n = 0

        # Inner progress bar — one tick per n_est checkpoint
        with tqdm(total=total_n_est, desc=f"      {'+'.join(feat_names):<40}",
                  unit="ckpt", leave=False,
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} checkpoints") as pbar_inner:

            for n_est in N_EST_VALUES:
                # Grow trees from prev_n up to n_est
                model.set_params(n_estimators=n_est)
                model.fit(Xtr, y_train)

                y_pred_val = model.predict(Xvl)
                m = compute_metrics(y_val, y_pred_val)

                results.append({
                    "features"   : "+".join(feat_names),
                    "subset_size": subset_size,
                    "n_estimators": n_est,
                    "R2"         : m["R2"],
                    "RMSE"       : m["RMSE"],
                    "MAE"        : m["MAE"],
                    "wMAPE"      : m["wMAPE"],
                })

                prev_n = n_est
                pbar_inner.update(1)

        pbar_outer.update(1)

results_df = pd.DataFrame(results)
results_df.to_csv(OUT_DIR / "all_results.csv", index=False)
print(f"\n    Sweep complete — {len(results_df):,} results saved to all_results.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 3. IDENTIFY BEST MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/4] Analysing results ...")

# Best overall by wMAPE
best_row      = results_df.loc[results_df["wMAPE"].idxmin()]
best_features = best_row["features"].split("+")
best_n_est    = int(best_row["n_estimators"])
best_size     = int(best_row["subset_size"])

print(f"\n    ── Best overall (by wMAPE) ──────────────────────────")
print(f"    Features     : {best_row['features']}")
print(f"    subset_size  : {best_size}")
print(f"    n_estimators : {best_n_est}")
print(f"    R²           : {best_row['R2']:.4f}")
print(f"    RMSE         : {best_row['RMSE']:.4f}")
print(f"    MAE          : {best_row['MAE']:.4f}")
print(f"    wMAPE        : {best_row['wMAPE']:.4f}")

# For each metric, identify best-by-k table
# (best metric value for each subset_size, across all combos and n_est)
METRICS = {
    "wMAPE": {"label": "wMAPE (val)", "better": "min"},
    "RMSE" : {"label": "RMSE (val)",  "better": "min"},
    "MAE"  : {"label": "MAE (val)",   "better": "min"},
    "R2"   : {"label": "R² (val)",    "better": "max"},
}

k_values = sorted(results_df["subset_size"].unique())

# best-by-k: for each k find the single best (combo, n_est) pair
bestbyk = {}
for metric, info in METRICS.items():
    rows = []
    for k in k_values:
        sub = results_df[results_df["subset_size"] == k]
        if info["better"] == "min":
            idx = sub[metric].idxmin()
        else:
            idx = sub[metric].idxmax()
        best = sub.loc[idx]
        rows.append({
            "k"          : k,
            "best_val"   : best[metric],
            "features"   : best["features"],
            "n_estimators": int(best["n_estimators"]),
        })
    bestbyk[metric] = pd.DataFrame(rows)

# combo sweep: for each (k, n_est) find best combo
combosweep = {}
n_est_vals_sorted = sorted(results_df["n_estimators"].unique())
for metric, info in METRICS.items():
    rows = []
    for k in k_values:
        sub_k = results_df[results_df["subset_size"] == k]
        if info["better"] == "min":
            idx = sub_k[metric].idxmin()
        else:
            idx = sub_k[metric].idxmax()
        best = sub_k.loc[idx]
        rows.append({
            "subset_size" : k,
            "best_val"    : best[metric],
            "features"    : best["features"],
            "n_estimators": int(best["n_estimators"]),
        })
    combosweep[metric] = pd.DataFrame(rows)

# heatmap data: for each (k, n_est) find best metric across all combos
heatmap_data = {}
for metric, info in METRICS.items():
    matrix = np.zeros((len(k_values), len(n_est_vals_sorted)))
    for i, k in enumerate(k_values):
        for j, n_est in enumerate(n_est_vals_sorted):
            sub = results_df[
                (results_df["subset_size"]  == k) &
                (results_df["n_estimators"] == n_est)
            ]
            if info["better"] == "min":
                matrix[i, j] = sub[metric].min()
            else:
                matrix[i, j] = sub[metric].max()
    heatmap_data[metric] = matrix


# ─────────────────────────────────────────────────────────────────────────────
# 4. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/4] Generating plots ...")

plot_count = 17
with tqdm(total=plot_count, desc="    Plotting", unit="plot",
          bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} plots") as pbar:

    # ── PLOTS 01–04: Best-by-k line charts ───────────────────────────────────
    bestbyk_order = ["wMAPE", "RMSE", "MAE", "R2"]
    for plot_num, metric in enumerate(bestbyk_order, start=1):
        info = METRICS[metric]
        bdf  = bestbyk[metric]

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(bdf["k"], bdf["best_val"],
                marker='o', linewidth=2, markersize=7, color='steelblue')

        # Annotate best point
        if info["better"] == "min":
            best_idx = bdf["best_val"].idxmin()
        else:
            best_idx = bdf["best_val"].idxmax()
        bk   = bdf.loc[best_idx, "k"]
        bval = bdf.loc[best_idx, "best_val"]
        bn   = bdf.loc[best_idx, "n_estimators"]
        ax.annotate(f"best: k={bk}, trees={bn}",
                    xy=(bk, bval),
                    xytext=(bk + 0.3, bval),
                    fontsize=10)

        ax.set_xlabel("k raw input features (subset size)", fontsize=12)
        ax.set_ylabel(info["label"], fontsize=12)
        ax.set_title(f"RFR sweep best-by-k (best n_estimators per k) | {info['label']}",
                     fontsize=12, fontweight='bold')
        ax.set_xticks(k_values)
        plt.tight_layout()
        fname = f"{plot_num:02d}_bestbyk_{metric}.png"
        plt.savefig(OUT_DIR / fname, dpi=150)
        plt.close()
        pbar.update(1)

    # ── PLOTS 05–08: Combinatorial sweep line charts ──────────────────────────
    combosweep_order = ["wMAPE", "MAE", "RMSE", "R2"]
    for plot_num, metric in enumerate(combosweep_order, start=5):
        info = METRICS[metric]
        cdf  = combosweep[metric]

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(cdf["subset_size"], cdf["best_val"],
                marker='o', linewidth=2, markersize=7, color='steelblue')

        # Annotate best point
        if info["better"] == "min":
            best_idx = cdf["best_val"].idxmin()
        else:
            best_idx = cdf["best_val"].idxmax()
        bk   = cdf.loc[best_idx, "subset_size"]
        bval = cdf.loc[best_idx, "best_val"]
        bn   = cdf.loc[best_idx, "n_estimators"]
        ax.annotate(f"best: size={bk}, trees={bn}",
                    xy=(bk, bval),
                    xytext=(bk + 0.2, bval),
                    fontsize=10)

        ax.set_xlabel("subset_size", fontsize=12)
        ax.set_ylabel(info["label"], fontsize=12)
        ax.set_title(f"RFR combinatorial sweep: best configuration per subset_size | {info['label']}",
                     fontsize=12, fontweight='bold')
        ax.set_xticks(k_values)
        plt.tight_layout()
        fname = f"{plot_num:02d}_combosweep_{metric}.png"
        plt.savefig(OUT_DIR / fname, dpi=150)
        plt.close()
        pbar.update(1)

    # ── PLOTS 09–12: Heatmaps (annotated) ───────────────────────────────────
    heatmap_order = ["wMAPE", "MAE", "RMSE", "R2"]
    heatmap_cmaps = {
        "wMAPE": "viridis_r",   # lower = better → dark = good
        "MAE"  : "viridis_r",
        "RMSE" : "viridis_r",
        "R2"   : "viridis",     # higher = better → bright = good
    }
    for plot_num, metric in enumerate(heatmap_order, start=9):
        info   = METRICS[metric]
        matrix = heatmap_data[metric]
        cmap   = heatmap_cmaps[metric]
        nrows, ncols = matrix.shape   # (n_k_values, n_n_est_values)

        fig, ax = plt.subplots(figsize=(13, 6))
        im = ax.imshow(matrix, aspect='auto', cmap=cmap, origin='lower')
        plt.colorbar(im, ax=ax, label=info["label"])

        # Annotate every cell with its numeric value
        vmin, vmax = matrix.min(), matrix.max()
        for i in range(nrows):
            for j in range(ncols):
                val = matrix[i, j]
                # Choose white or black text based on relative brightness
                norm_val = (val - vmin) / (vmax - vmin + 1e-12)
                if cmap.endswith('_r'):
                    text_color = 'white' if norm_val > 0.5 else 'black'
                else:
                    text_color = 'black' if norm_val > 0.5 else 'white'
                ax.text(j, i, f"{val:.3f}", ha='center', va='center',
                        fontsize=8, color=text_color, fontweight='bold')

        ax.set_xticks(range(ncols))
        ax.set_xticklabels(n_est_vals_sorted, fontsize=9)
        ax.set_yticks(range(nrows))
        ax.set_yticklabels(k_values, fontsize=9)
        ax.set_xlabel("n_estimators", fontsize=12)
        ax.set_ylabel("subset_size (# raw features)", fontsize=12)
        ax.set_title(
            f"RFR sweep (combinatorial): BEST Validation {metric} over subsets",
            fontsize=12, fontweight='bold'
        )
        plt.tight_layout()
        fname = f"{plot_num:02d}_heatmap_{metric}.png"
        plt.savefig(OUT_DIR / fname, dpi=150)
        plt.close()
        pbar.update(1)

    # ── PLOT 13: Feature importance of best overall model ────────────────────
    print(f"\n    Re-training best model: {best_row['features']}  "
          f"n_estimators={best_n_est} ...")

    best_col_indices = tuple(FEATURES.index(f) for f in best_features)
    Xtr_best = X_train[:, best_col_indices]
    Xvl_best = X_val[:,   best_col_indices]

    best_model = RandomForestRegressor(
        n_estimators=best_n_est,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
    best_model.fit(Xtr_best, y_train)

    importances = best_model.feature_importances_
    indices     = np.argsort(importances)        # ascending → top bar = most important

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([best_features[i] for i in indices],
            importances[indices],
            color='steelblue')
    ax.set_xlabel('Aggregated importance (mean decrease in impurity)', fontsize=11)
    ax.set_title(
        f"RFR sweep best overall | Feature importance | subset_size={best_size}",
        fontsize=12, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / '13_best_model_feature_importance.png', dpi=150)
    plt.close()
    pbar.update(1)

    # ── PLOT 14: Best model — Val + Test predicted vs actual ─────────────────
    Xtr_best     = X_train[:, best_col_indices]
    Xte_best     = X_test[:, best_col_indices]

    y_pred_trn_b = best_model.predict(Xtr_best)
    y_pred_val_b = best_model.predict(Xvl_best)
    y_pred_tst_b = best_model.predict(Xte_best)

    mtr = compute_metrics(y_train, y_pred_trn_b)
    mv = compute_metrics(y_val,  y_pred_val_b)
    mt = compute_metrics(y_test, y_pred_tst_b)

    y_val_p      = np.exp(y_val);       y_pred_val_p  = np.exp(y_pred_val_b)
    y_test_p     = np.exp(y_test);      y_pred_tst_p  = np.exp(y_pred_tst_b)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, y_true_p, y_pred_p, m, label in [
        (axes[0], y_val_p,  y_pred_val_p,  mv, "Val"),
        (axes[1], y_test_p, y_pred_tst_p,  mt, "Test"),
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
            f"Best model | {label}: R²={m['R2']:.3f}  RMSE={m['RMSE']:.3f}  wMAPE={m['wMAPE']:.3f}",
            fontsize=11, fontweight='bold'
        )
        ax.legend(fontsize=9)
        ax.text(0.03, 0.95, label, transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top', color='dimgray')
    fig.suptitle(
        f"Best model: [{best_row['features']}]  n_estimators={best_n_est}",
        fontsize=11, y=1.01
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / '14_best_model_val_and_test_scatter.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    pbar.update(1)

    # ── PLOT 15: Best model — Val residuals histogram ────────────────────────
    residuals_val_b = y_pred_val_p - y_val_p
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(residuals_val_b, bins=80, color='steelblue',
            edgecolor='white', linewidth=0.3)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.2, label='Zero error')
    ax.set_xlabel('Residual ($) — pred minus actual', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(
        f"Best model | Val residuals (pred - actual)\n"
        f"[{best_row['features']}]  n_estimators={best_n_est}",
        fontsize=12, fontweight='bold'
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '15_best_model_val_residuals.png', dpi=150)
    plt.close()
    pbar.update(1)

    # ── PLOT 16: Top-15 combos horizontal bar chart (by best wMAPE) ──────────
    # For each combo find its best wMAPE across all n_estimators
    best_per_combo = (
        results_df.groupby("features")["wMAPE"]
        .min()
        .sort_values()
        .head(15)
        .reset_index()
    )
    best_per_combo.columns = ["features", "best_wMAPE"]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['steelblue'] * len(best_per_combo)
    colors[0] = '#e05c2a'   # highlight the single best combo in orange
    ax.barh(best_per_combo["features"], best_per_combo["best_wMAPE"],
            color=colors[::-1])
    ax.invert_yaxis()   # best at top
    ax.set_xlabel("Best wMAPE (val) across all n_estimators", fontsize=11)
    ax.set_title("Top 15 feature combinations by best wMAPE",
                 fontsize=13, fontweight='bold')
    # Annotate each bar with its value
    for i, (_, row) in enumerate(best_per_combo.iterrows()):
        ax.text(row["best_wMAPE"] + 0.0005, i,
                f"{row['best_wMAPE']:.4f}", va='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '16_top15_combos_wMAPE_bar.png', dpi=150)
    plt.close()
    pbar.update(1)


# ─────────────────────────────────────────────────────────────────────────────
# 5. SAVE RUN CONFIG
# ─────────────────────────────────────────────────────────────────────────────
config_lines = [
    f"timestamp         : {timestamp}",
    f"input_file        : {IN_PATH.resolve()}",
    f"dataset           : RAW diamonds.csv — no cleaning performed",
    f"encoding          : ordinal inline (cut, color, clarity)",
    f"features          : {FEATURES}",
    f"target            : log_price (computed inline via np.log(price))",
    f"n_est_values      : {N_EST_VALUES}",
    f"random_state      : {RANDOM_STATE}",
    f"train_rows        : {len(X_train)}",
    f"val_rows          : {len(X_val)}",
    f"test_rows         : {len(X_test)}",
    f"total_subsets     : {total_subsets}",
    f"total_models      : {len(results_df)}",
    "",
    "── Best overall (wMAPE) ──────────────────────────────────────",
    f"  features     : {best_row['features']}",
    f"  subset_size  : {best_size}",
    f"  n_estimators : {best_n_est}",
    "── Train Metrics ─────────────────────────────────────────────",
    f"  R2           : {mtr['R2']:.4f}",
    f"  RMSE         : {mtr['RMSE']:.4f}",
    f"  MAE          : {mtr['MAE']:.4f}",
    f"  wMAPE        : {mtr['wMAPE']:.4f}",
    "── Val Metrics ───────────────────────────────────────────────",
    f"  R2           : {mv['R2']:.4f}",
    f"  RMSE         : {mv['RMSE']:.4f}",
    f"  MAE          : {mv['MAE']:.4f}",
    f"  wMAPE        : {mv['wMAPE']:.4f}",
    "── Test Metrics ──────────────────────────────────────────────",
    f"  R2           : {mt['R2']:.4f}",
    f"  RMSE         : {mt['RMSE']:.4f}",
    f"  MAE          : {mt['MAE']:.4f}",
    f"  wMAPE        : {mt['wMAPE']:.4f}",
    "",
    "── Best-by-k summary ─────────────────────────────────────────",
]
for metric in ["wMAPE", "RMSE", "MAE", "R2"]:
    bdf = bestbyk[metric]
    info = METRICS[metric]
    best_idx = bdf["best_val"].idxmin() if info["better"] == "min" else bdf["best_val"].idxmax()
    row = bdf.loc[best_idx]
    config_lines.append(
        f"  {metric:<6} best: k={int(row['k'])}  "
        f"trees={int(row['n_estimators'])}  "
        f"val={row['best_val']:.4f}  "
        f"features={row['features']}"
    )

with open(OUT_DIR / "run_config.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(config_lines) + "\n")

# ── TOP-5 PER SUBSET SIZE CSV ─────────────────────────────────────────────────
# For each combo take its single best wMAPE across all n_estimators, then
# rank within each subset_size and keep the top 5
best_per_combo_full = (
    results_df.sort_values("wMAPE")
    .groupby("features", as_index=False)
    .first()                          # best n_est row per combo
)
top5 = (
    best_per_combo_full
    .sort_values(["subset_size", "wMAPE"])
    .groupby("subset_size")
    .head(5)
    .reset_index(drop=True)
)
top5["rank_within_k"] = top5.groupby("subset_size").cumcount() + 1
top5 = top5[["subset_size", "rank_within_k", "features",
             "n_estimators", "wMAPE", "RMSE", "MAE", "R2"]]
top5.to_csv(OUT_DIR / "top5_per_subset_size.csv", index=False)

print(f"\n{'='*60}")
print(f"ALL DONE  →  {OUT_DIR}/")
print(f"  01–04  best-by-k line charts (wMAPE, RMSE, MAE, R²)")
print(f"  05–08  combinatorial sweep line charts")
print(f"  09–12  annotated heatmaps (wMAPE, MAE, RMSE, R²)")
print(f"  13     best model feature importance")
print(f"  14     best model val + test scatter")
print(f"  15     best model val residuals")
print(f"  16     top-15 combos wMAPE bar chart")
print(f"  all_results.csv          ({len(results_df)} rows)")
print(f"  top5_per_subset_size.csv ({len(top5)} rows)")
print(f"  run_config.txt")
print(f"{'='*60}\n")
