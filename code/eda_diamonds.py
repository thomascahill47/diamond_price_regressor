"""
eda_diamonds.py  –  Exploratory Data Analysis for the Diamonds dataset
=======================================================================
Usage:
    python eda_diamonds.py diamonds.csv

Output:
    ./eda_results_<csv_stem>/
        ├── 01_price_distribution.png
        ├── 02_correlation_with_price.png
        ├── 03_correlation_heatmap.png
        ├── 04_carat_vs_price.png
        ├── 05_price_by_cut_color_clarity.png
        ├── 06_mean_price_by_category.png
        ├── 07_numeric_distributions.png
        ├── 08_missing_values.png
        ├── 09_data_quality.png
        ├── 10_pairplot_vs_price.png
        └── group_price_summaries.csv

Requirements:
    pip install pandas numpy matplotlib seaborn scikit-learn
"""

import sys
import os
import warnings
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='EDA on the Diamonds dataset.')
parser.add_argument('csv', help='Path to diamonds CSV file')
args = parser.parse_args()

CSV_PATH = Path(args.csv).resolve()
if not CSV_PATH.exists():
    sys.exit(f"ERROR: file not found – {CSV_PATH}")

# Output folder next to wherever you run the script
OUT_DIR = Path.cwd() / f"../results/eda_results_{CSV_PATH.stem}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH, index_col=0)

# ─────────────────────────────────────────────────────────────────────────────
# 1. HEADER
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print(f"FILE : {CSV_PATH}")
print(f"ROWS : {len(df):,}")
print(f"COLS : {df.shape[1]}")
print("=" * 80)

# ─────────────────────────────────────────────────────────────────────────────
# 2. COLUMNS & DTYPES
# ─────────────────────────────────────────────────────────────────────────────
print("\nCOLUMNS & DTYPES")
print("-" * 50)
for c in df.columns:
    print(f"  - {c}: {df[c].dtype}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. NUMERIC COLUMNS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
numeric_cols     = df.select_dtypes(include=[np.number]).columns.tolist()
non_numeric_cols = [c for c in df.columns if c not in numeric_cols]

desc = df[numeric_cols].describe(percentiles=[0.25, 0.50, 0.75]).T
desc.insert(1, 'missing', df[numeric_cols].isna().sum())
desc['range'] = desc['max'] - desc['min']

print("\n" + "=" * 80)
print("NUMERIC COLUMNS SUMMARY")
print("=" * 80)
print(desc.to_string())

print("\nAdditional notes:")
for c in numeric_cols:
    s = df[c]
    print(f"  - {c}: dtype={s.dtype}, missing={s.isna().sum()}, "
          f"min={s.min():.4g}, max={s.max():.4g}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. NON-NUMERIC (CATEGORICAL) COLUMNS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("NON-NUMERIC (CATEGORICAL/TEXT) COLUMNS SUMMARY")
print("=" * 80)
for c in non_numeric_cols:
    s        = df[c]
    missing  = s.isna().sum()
    nunique  = s.nunique(dropna=True)
    vc       = s.value_counts(dropna=True)
    print(f"\n{'-'*50}")
    print(f"Column: {c}")
    print(f"  dtype            : {s.dtype}")
    print(f"  rows             : {len(s):,}")
    print(f"  missing          : {missing}")
    print(f"  unique (non-null): {nunique}")
    print(f"  Top {min(len(vc), 10)} most common values:")
    for val, cnt in vc.head(10).items():
        print(f"    - '{val}': {cnt:,}")
    print(f"  Unique values (all {nunique}):")
    for v in sorted(s.dropna().unique(), key=lambda x: str(x)):
        print(f"    - '{v}'")

# ─────────────────────────────────────────────────────────────────────────────
# 5. MISSING VALUES (ALL COLUMNS)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("MISSING VALUES (ALL COLUMNS)")
print("=" * 80)
missing_any = df.isna().sum()
missing_any = missing_any[missing_any > 0]
if len(missing_any) == 0:
    print("  ✓ NO MISSING VALUES in any column.")
else:
    for col, cnt in missing_any.items():
        print(f"  {col}: {cnt:,}  ({cnt / len(df) * 100:.2f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 6. DATA QUALITY CHECKS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("DATA QUALITY CHECKS")
print("=" * 80)

dupes      = df.duplicated().sum()
zero_x     = (df['x'] == 0).sum()
zero_y     = (df['y'] == 0).sum()
zero_z     = (df['z'] == 0).sum()
zero_price = (df['price'] <= 0).sum()
zero_carat = (df['carat'] <= 0).sum()
depth_out  = df[(df['depth'] < 43) | (df['depth'] > 79)].shape[0]
y_outlier  = df[df['y'] > 20].shape[0]
z_outlier  = df[df['z'] > 10].shape[0]

print(f"\n  Duplicate rows                  : {dupes:,}")
print(f"  Rows with x == 0               : {zero_x}   (impossible dimension)")
print(f"  Rows with y == 0               : {zero_y}   (impossible dimension)")
print(f"  Rows with z == 0               : {zero_z}   (impossible dimension)")
print(f"  Rows with price <= 0           : {zero_price}")
print(f"  Rows with carat <= 0           : {zero_carat}")
print(f"  Rows with depth outside [43,79]: {depth_out}")
print(f"  Rows with y > 20mm (outlier)   : {y_outlier}")
print(f"  Rows with z > 10mm (outlier)   : {z_outlier}")

total_bad = dupes + zero_x + zero_y + zero_z + zero_price + zero_carat + y_outlier + z_outlier
print(f"\n  Total potentially problematic rows : ~{total_bad}")
print(f"  As % of dataset                    : {total_bad / len(df) * 100:.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 7. NUMERIC CORRELATIONS WITH PRICE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("NUMERIC CORRELATIONS WITH PRICE (Pearson r)")
print("=" * 80)
corr_num = df[numeric_cols].corr()['price'].drop('price').sort_values(ascending=False)
for feat, r in corr_num.items():
    print(f"  {feat:20s}: r = {r:+.4f}")
print(f"\n  Top numeric feature: {corr_num.idxmax()} (r={corr_num.max():.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# 8. ENCODE CATEGORICALS + FULL CORRELATION RANKING
# ─────────────────────────────────────────────────────────────────────────────
df_enc = df.copy()

cut_order     = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
color_order   = ['J', 'I', 'H', 'G', 'F', 'E', 'D']       # J=worst → D=best
clarity_order = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']

df_enc['cut_enc']     = df_enc['cut'].map({v: i for i, v in enumerate(cut_order)})
df_enc['color_enc']   = df_enc['color'].map({v: i for i, v in enumerate(color_order)})
df_enc['clarity_enc'] = df_enc['clarity'].map({v: i for i, v in enumerate(clarity_order)})

all_feats = numeric_cols + ['cut_enc', 'color_enc', 'clarity_enc']
corr_all  = df_enc[all_feats].corr()['price'].drop('price').sort_values(ascending=False)

print("\n" + "=" * 80)
print("ALL FEATURES CORRELATION WITH PRICE (categoricals ordinal-encoded)")
print("=" * 80)
for feat, r in corr_all.items():
    print(f"  {feat:25s}: r = {r:+.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. GROUP PRICE SUMMARIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("GROUP PRICE SUMMARIES")
print("=" * 80)
grp_rows = []
for cat in non_numeric_cols:
    grp = (df.groupby(cat)['price']
             .agg(['mean', 'median', 'std', 'min', 'max', 'count'])
             .sort_values('mean', ascending=False))
    print(f"\n  By {cat}:")
    print(grp.to_string())
    g = grp.reset_index()
    g.insert(0, 'feature', cat)
    grp_rows.append(g)

summary_csv = OUT_DIR / 'group_price_summaries.csv'
pd.concat(grp_rows).to_csv(summary_csv, index=False)
print(f"\n  Saved → {summary_csv}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("GENERATING PLOTS …")
print("=" * 80)

sns.set_theme(style='whitegrid', palette='muted')
cut_order2     = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
color_order2   = ['J', 'I', 'H', 'G', 'F', 'E', 'D']
clarity_order2 = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']

# --- 01: Price distribution ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df['price'], bins=80, color='steelblue', edgecolor='white')
axes[0].set_title('Price Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Price ($)')
axes[0].set_ylabel('Count')
axes[1].hist(np.log1p(df['price']), bins=80, color='coral', edgecolor='white')
axes[1].set_title('Price Distribution (log scale)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('log(1 + Price)')
axes[1].set_ylabel('Count')
plt.tight_layout()
plt.savefig(OUT_DIR / '01_price_distribution.png', dpi=150)
plt.close()
print("  ✓  01_price_distribution.png")

# --- 02: Correlation bar chart ---
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in corr_all.values]
bars = ax.barh(corr_all.index, corr_all.values, color=colors, edgecolor='white')
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Pearson r with Price', fontsize=12)
ax.set_title('Feature Correlation with Price\n(categoricals ordinal-encoded)',
             fontsize=14, fontweight='bold')
for bar, val in zip(bars, corr_all.values):
    ax.text(val + (0.01 if val >= 0 else -0.01),
            bar.get_y() + bar.get_height() / 2,
            f'{val:+.3f}', va='center',
            ha='left' if val >= 0 else 'right', fontsize=10)
plt.tight_layout()
plt.savefig(OUT_DIR / '02_correlation_with_price.png', dpi=150)
plt.close()
print("  ✓  02_correlation_with_price.png")

# --- 03: Full correlation heatmap ---
fig, ax = plt.subplots(figsize=(10, 8))
corr_matrix = df_enc[all_feats].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, square=True, ax=ax, linewidths=0.5, annot_kws={'size': 9})
ax.set_title('Full Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / '03_correlation_heatmap.png', dpi=150)
plt.close()
print("  ✓  03_correlation_heatmap.png")

# --- 04: Carat vs Price scatter ---
fig, ax = plt.subplots(figsize=(10, 6))
sample = df.sample(min(5000, len(df)), random_state=42)
sc = ax.scatter(sample['carat'], sample['price'], alpha=0.3, s=10,
                c=sample['depth'], cmap='viridis')
plt.colorbar(sc, ax=ax, label='depth')
ax.set_xlabel('Carat')
ax.set_ylabel('Price ($)')
ax.set_title('Carat vs Price (sample n=5,000, color=depth)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / '04_carat_vs_price.png', dpi=150)
plt.close()
print("  ✓  04_carat_vs_price.png")

# --- 05: Price by Cut / Color / Clarity (boxplots) ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
sns.boxplot(data=df, x='cut',     y='price', order=cut_order2,     ax=axes[0], palette='Blues',   fliersize=1)
sns.boxplot(data=df, x='color',   y='price', order=color_order2,   ax=axes[1], palette='Oranges', fliersize=1)
sns.boxplot(data=df, x='clarity', y='price', order=clarity_order2, ax=axes[2], palette='Greens',  fliersize=1)
axes[0].set_title('Price by Cut',              fontsize=13, fontweight='bold')
axes[1].set_title('Price by Color (D=best)',   fontsize=13, fontweight='bold')
axes[2].set_title('Price by Clarity (IF=best)', fontsize=13, fontweight='bold')
for ax in axes:
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(OUT_DIR / '05_price_by_cut_color_clarity.png', dpi=150)
plt.close()
print("  ✓  05_price_by_cut_color_clarity.png")

# --- 06: Mean price by categorical (bar charts) ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col, order in zip(axes,
                           ['cut', 'color', 'clarity'],
                           [cut_order2, color_order2, clarity_order2]):
    means  = df.groupby(col)['price'].mean().reindex(order)
    counts = df.groupby(col)['price'].count().reindex(order)
    bars   = ax.bar(order, means.values, color='steelblue', edgecolor='white')
    ax.set_title(f'Mean Price by {col.title()}', fontsize=12, fontweight='bold')
    ax.set_xlabel(col.title())
    ax.set_ylabel('Mean Price ($)')
    for bar, cnt in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f'n={cnt:,}', ha='center', va='bottom', fontsize=7, rotation=45)
plt.tight_layout()
plt.savefig(OUT_DIR / '06_mean_price_by_category.png', dpi=150)
plt.close()
print("  ✓  06_mean_price_by_category.png")

# --- 07: Numeric distributions ---
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    axes[i].hist(df[col].dropna(), bins=60, color='mediumpurple', edgecolor='white')
    axes[i].set_title(col, fontsize=11, fontweight='bold')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Count')
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle('Numeric Feature Distributions', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / '07_numeric_distributions.png', dpi=150)
plt.close()
print("  ✓  07_numeric_distributions.png")

# --- 08: Missing values bar ---
fig, ax = plt.subplots(figsize=(10, 4))
miss    = df.isna().sum().sort_values(ascending=False)
colors2 = ['#e74c3c' if v > 0 else '#2ecc71' for v in miss.values]
ax.bar(miss.index, miss.values, color=colors2, edgecolor='white')
ax.set_title('Missing Values per Column', fontsize=13, fontweight='bold')
ax.set_ylabel('Missing Count')
ax.set_xlabel('Column')
for i, (col, val) in enumerate(miss.items()):
    ax.text(i, val + 5, str(val), ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / '08_missing_values.png', dpi=150)
plt.close()
print("  ✓  08_missing_values.png")

# --- 09: Data quality flags ---
quality_issues = {
    'x == 0':          zero_x,
    'y == 0':          zero_y,
    'z == 0':          zero_z,
    'y > 20 (outlier)': y_outlier,
    'z > 10 (outlier)': z_outlier,
    'price <= 0':      zero_price,
    'carat <= 0':      zero_carat,
    'duplicate rows':  dupes,
}
fig, ax = plt.subplots(figsize=(10, 5))
colors3 = ['#e74c3c' if v > 0 else '#2ecc71' for v in quality_issues.values()]
bars2   = ax.bar(quality_issues.keys(), quality_issues.values(),
                 color=colors3, edgecolor='white')
ax.set_title('Data Quality Issues', fontsize=13, fontweight='bold')
ax.set_ylabel('Row Count')
ax.tick_params(axis='x', rotation=30)
for bar, val in zip(bars2, quality_issues.values()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            str(val), ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / '09_data_quality.png', dpi=150)
plt.close()
print("  ✓  09_data_quality.png")

# --- 10: Feature vs Price pairplot (sample) ---
cols_for_pair = ['carat', 'depth', 'table', 'price', 'cut_enc', 'color_enc', 'clarity_enc']
sample2 = df_enc[cols_for_pair].sample(min(2000, len(df)), random_state=42)
fig = sns.pairplot(sample2, y_vars=['price'],
                   x_vars=['carat', 'depth', 'table', 'cut_enc', 'color_enc', 'clarity_enc'],
                   plot_kws={'alpha': 0.2, 's': 8}).fig
fig.suptitle('Feature vs Price Pairplot (n=2,000)', fontsize=13, fontweight='bold', y=1.01)
plt.savefig(OUT_DIR / '10_pairplot_vs_price.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓  10_pairplot_vs_price.png")

print("\n" + "=" * 80)

# --- 11: Feature collinearity matrix (features vs features, no price) ---
feature_cols = ['carat', 'x', 'y', 'z', 'depth', 'table', 'cut_enc', 'color_enc', 'clarity_enc']
feat_corr = df_enc[feature_cols].corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(feat_corr, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, square=True, ax=ax, linewidths=0.5, annot_kws={'size': 9})
ax.set_title('Feature Collinearity Matrix (no price)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / '11_feature_collinearity.png', dpi=150)
plt.close()
print("  ✓  11_feature_collinearity.png")

# --- 12: Color vs Clarity crosstab heatmap ---
crosstab = pd.crosstab(df['clarity'], df['color'])
crosstab = crosstab.reindex(index=clarity_order2, columns=color_order2)
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(crosstab, annot=True, fmt='d', cmap='YlOrRd',
            ax=ax, linewidths=0.5, annot_kws={'size': 9})
ax.set_title('Color vs Clarity Count Heatmap\n(are they independently distributed?)',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Color (D=best → J=worst)')
ax.set_ylabel('Clarity (IF=best → I1=worst)')
plt.tight_layout()
plt.savefig(OUT_DIR / '12_color_vs_clarity_crosstab.png', dpi=150)
plt.close()
print("  ✓  12_color_vs_clarity_crosstab.png")

# --- 13: Carat binning — quality grades vs price within size buckets ---
bins   = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.5]
labels = ['0–0.5', '0.5–1.0', '1.0–1.5', '1.5–2.0', '2.0–3.0', '3.0+']
df['carat_bin'] = pd.cut(df['carat'], bins=bins, labels=labels)

fig, axes = plt.subplots(3, 1, figsize=(16, 18))
for ax, cat, order in zip(axes,
                           ['cut', 'color', 'clarity'],
                           [cut_order2, color_order2, clarity_order2]):
    pivot = (df.groupby(['carat_bin', cat])['price']
               .mean()
               .unstack(cat)
               .reindex(columns=order))
    pivot.plot(kind='bar', ax=ax, colormap='tab10', edgecolor='white', width=0.8)
    ax.set_title(f'Mean Price by Carat Bucket and {cat.title()}',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Carat Bucket')
    ax.set_ylabel('Mean Price ($)')
    ax.legend(title=cat.title(), bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(OUT_DIR / '13_carat_bin_quality_vs_price.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓  13_carat_bin_quality_vs_price.png")

# cleanup temp column
df.drop(columns=['carat_bin'], inplace=True)



print(f"ALL DONE  →  {OUT_DIR}/")
print("=" * 80)
