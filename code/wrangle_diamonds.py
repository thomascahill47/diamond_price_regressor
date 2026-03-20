"""
wrangle_diamonds.py  –  Data Wrangler: diamonds.csv  →  diamonds_new.csv
=========================================================================
Prepares the diamonds dataset for a Random Forest Regressor based on
full EDA findings.

Usage:
    python wrangle_diamonds.py                          # default paths
    python wrangle_diamonds.py diamonds.csv             # custom input
    python wrangle_diamonds.py diamonds.csv out.csv     # custom in + out

What this script does (in order):
    1.  Load raw CSV (drops unnamed index column)
    2.  Drop duplicate rows                     (~146 rows)
    3.  Drop impossible zero-dimension rows     (x=0, y=0, or z=0)
    4.  Drop extreme physical outliers          (y>20mm or z>10mm)
    5.  Drop x, y, z columns                   (r=0.95–0.98 with carat;
                                                collinear – keep carat only)
    6.  Ordinal-encode cut, color, clarity      (preserves quality ordering)
    7.  Add log_price column                    (log-transformed target;
                                                right-skewed raw price)
    8.  Save diamonds_new.csv

Output columns:
    carat        – weight in carats (primary size/price driver, r=0.92)
    depth        – total depth % (roughly normal; kept as-is)
    table        – table width % (roughly normal; kept as-is)
    cut          – ordinal: Fair=0, Good=1, Very Good=2, Premium=3, Ideal=4
    color        – ordinal: J=0 (worst) → D=6 (best)
    clarity      – ordinal: I1=0 (worst) → IF=7 (best)
    price        – raw price in USD (kept for reference / inverse-transform)
    log_price    – log(price); recommended training target for RFR
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

# ── CLI ──────────────────────────────────────────────────────────────────────
args     = sys.argv[1:]
IN_PATH  = Path(args[0]) if len(args) > 0 else Path("diamonds.csv")
OUT_PATH = Path(args[1]) if len(args) > 1 else Path("diamonds_new.csv")

if not IN_PATH.exists():
    sys.exit(f"ERROR: input file not found – {IN_PATH}")

# ── 1. LOAD ──────────────────────────────────────────────────────────────────
df = pd.read_csv(IN_PATH, index_col=0)
print(f"{'='*60}")
print(f"INPUT  : {IN_PATH}  ({len(df):,} rows × {df.shape[1]} cols)")
print(f"{'='*60}")

# ── 2. DROP DUPLICATES ───────────────────────────────────────────────────────
n_before = len(df)
df = df.drop_duplicates()
n_dupes = n_before - len(df)
print(f"[1] Dropped duplicates         : {n_dupes:>5,}  rows  → {len(df):,} remain")

# ── 3. DROP ZERO-DIMENSION ROWS ──────────────────────────────────────────────
#   x=0 / y=0 / z=0 are physically impossible and would corrupt the model
n_before = len(df)
df = df[(df['x'] > 0) & (df['y'] > 0) & (df['z'] > 0)]
n_zero = n_before - len(df)
print(f"[2] Dropped zero-dimension rows: {n_zero:>5,}  rows  → {len(df):,} remain")

# ── 4. DROP EXTREME PHYSICAL OUTLIERS ────────────────────────────────────────
#   y>20mm and z>10mm are clear data-entry errors (e.g. 58.9 instead of 5.89)
n_before = len(df)
df = df[(df['y'] <= 20) & (df['z'] <= 10)]
n_outliers = n_before - len(df)
print(f"[3] Dropped extreme outliers   : {n_outliers:>5,}  rows  → {len(df):,} remain")

# ── 5. DROP COLLINEAR DIMENSION COLUMNS ──────────────────────────────────────
#   x, y, z each correlate 0.95–0.98 with carat; keeping them inflates
#   apparent size importance and adds no new information
df = df.drop(columns=['x', 'y', 'z'])
print(f"[4] Dropped columns x, y, z    : keeping carat as the single size feature")

# ── 6. ORDINAL-ENCODE CATEGORICAL FEATURES ───────────────────────────────────
#   Ordinal encoding preserves the meaningful quality ordering.
#   Random Forest handles ordinal integers natively with no further scaling.

cut_order     = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']   # 0→4
color_order   = ['J', 'I', 'H', 'G', 'F', 'E', 'D']               # 0→6  (J=worst, D=best)
clarity_order = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']  # 0→7

cut_map     = {v: i for i, v in enumerate(cut_order)}
color_map   = {v: i for i, v in enumerate(color_order)}
clarity_map = {v: i for i, v in enumerate(clarity_order)}

df['cut']     = df['cut'].map(cut_map)
df['color']   = df['color'].map(color_map)
df['clarity'] = df['clarity'].map(clarity_map)

# Verify no unmapped values slipped through
assert df[['cut', 'color', 'clarity']].isna().sum().sum() == 0, \
    "Unexpected NaN after ordinal encoding – check for unknown category values"

print(f"[5] Ordinal-encoded cut        : Fair=0 … Ideal=4")
print(f"    Ordinal-encoded color      : J=0 (worst) … D=6 (best)")
print(f"    Ordinal-encoded clarity    : I1=0 (worst) … IF=7 (best)")

# ── 7. ADD LOG_PRICE TARGET ──────────────────────────────────────────────────
#   Raw price is right-skewed with two natural clusters (budget / premium).
#   log(price) is closer to normal, reduces outlier influence, and typically
#   gives better wMAPE for tree-based regressors on this dataset.
#   Both columns are kept: use log_price as the model target, price for
#   human-readable output or inverse-transform after prediction.
df['log_price'] = np.log(df['price'])
print(f"[6] Added log_price column     : log(price); recommended training target")

# ── 8. REORDER COLUMNS ──────────────────────────────────────────────────────
df = df[['carat', 'depth', 'table', 'cut', 'color', 'clarity', 'price', 'log_price']]

# ── 9. SAVE ──────────────────────────────────────────────────────────────────
df.to_csv(OUT_PATH, index=False)

print()
print(f"{'='*60}")
print(f"OUTPUT : {OUT_PATH}  ({len(df):,} rows × {df.shape[1]} cols)")
print(f"{'='*60}")
print()
print("Final column dtypes:")
for col in df.columns:
    print(f"  {col:<12}: {df[col].dtype}   "
          f"min={df[col].min():.4g}   max={df[col].max():.4g}")

print()
print("Recommended usage:")
print("  features = ['carat', 'depth', 'table', 'cut', 'color', 'clarity']")
print("  target   = 'log_price'")
print("  (after prediction: price_pred = np.exp(model.predict(X)))")
print()
print("Done.")
