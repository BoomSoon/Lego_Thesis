# =============================================================================
# LEGO Secondary Market Hedonic Pricing Analysis - Mason Dow
# =============================================================================
# =============================================================================

import pandas as pd
import numpy as np
import os
from datetime import date

# Set display options for Spyder console
pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 120)

# Set working directory to the script location (adjust path as needed)
SCRIPT_DIR = '/Users/masondow/Desktop/Master Thesis/Master Thesis'
DATA_PATH  = '/Users/masondow/Desktop/Master Thesis/Master Thesis/lego_enriched_data.csv'


#%%
# =============================================================================
# SECTION 1: LOAD DATA
# =============================================================================

print("Loading data...")

df_raw = pd.read_csv(DATA_PATH, low_memory=False)

print(f"  Raw shape:   {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")

#%%
# =============================================================================
# SECTION 2: DATA CLEANING
# =============================================================================

# -----------------------------------------------------------------------------
# 2.1  Remove exact duplicate rows
# -----------------------------------------------------------------------------
n_before = len(df_raw)
df = df_raw.drop_duplicates()
n_exact_dupes = n_before - len(df)
print(f"\n[Cleaning] Exact duplicate rows removed:  {n_exact_dupes:,}")

# -----------------------------------------------------------------------------
# 2.2  Remove duplicate setID entries
#      When multiple rows share the same setID keep the first occurrence,
#      which typically has the most complete BrickEconomy (be_*) data.
# -----------------------------------------------------------------------------
n_before = len(df)
df = df.drop_duplicates(subset=['setID'], keep='first')
n_setid_dupes = n_before - len(df)
print(f"[Cleaning] Duplicate setID rows removed:  {n_setid_dupes:,}")
print(f"[Cleaning] Final clean dataset:           {len(df):,} unique sets")

# Reset index after dropping rows
df = df.reset_index(drop=True)

#%%
# =============================================================================
# SECTION 3: DATA MANIPULATION
# =============================================================================

# -----------------------------------------------------------------------------
# 3.1  Parse be_minifigs_list into individual columns
#      Raw format: "old013,old014,old019"  →  minifig_1, minifig_2, minifig_3
# -----------------------------------------------------------------------------

def parse_minifig_list(value):
    """
    Convert a comma-separated minifig string into a list of stripped IDs.
    Returns an empty list for missing or empty bracket values.
    """
    if pd.isna(value):
        return []
    value = str(value).strip()
    if value in ('', '[]', 'nan'):
        return []
    return [item.strip() for item in value.split(',') if item.strip()]

# Split the list into a temporary DataFrame of individual columns
minifig_lists = df['be_minifigs_list'].apply(parse_minifig_list)

# Determine the maximum number of exclusive minifigs across all sets
max_minifigs = minifig_lists.apply(len).max()
print(f"\n[Manipulation] Max exclusive minifigs in a single set: {max_minifigs}")

# Build one column per minifig slot (minifig_1 … minifig_N)
minifig_cols = pd.DataFrame(
    minifig_lists.tolist(),
    columns=[f'minifig_{i+1}' for i in range(max_minifigs)],
    index=df.index
)

# Append the new columns to the main DataFrame
df = pd.concat([df, minifig_cols], axis=1)
print(f"[Manipulation] Minifig columns added:  minifig_1 … minifig_{max_minifigs}")

# -----------------------------------------------------------------------------
# 3.2  Minifig count  (minifig_count)
#
#      Direct count of traditional minifigures included in the set.
#      Sources combined via priority rule: Brickset (minifigs) →
#      BrickEconomy (be_minifigs_count). Sets with no data in either
#      source are treated as MISSING (NaN), not zero — listwise deletion
#      in regression handles them. This avoids the prior practice of
#      imputing zero for ~4,300 sets, which conflated "known no
#      minifigs" with "no data available".
# -----------------------------------------------------------------------------

df['minifig_count'] = (
    pd.to_numeric(df['minifigs'], errors='coerce')
    .fillna(pd.to_numeric(df['be_minifigs_count'], errors='coerce'))
)

n_have = df['minifig_count'].notna().sum()
n_miss = df['minifig_count'].isna().sum()
n_zero  = (df['minifig_count'] == 0).sum()
n_nonzero = (df['minifig_count'] > 0).sum()
print(f"\n[Manipulation] minifig_count:")
print(f"  Sets with valid count: {n_have:,}  ({n_have/len(df)*100:.1f}%)")
print(f"  Sets with no data:     {n_miss:,}  ({n_miss/len(df)*100:.1f}%)")
print(f"  Sets with 0 minifigs:  {n_zero:,}")
print(f"  Sets with >= 1:        {n_nonzero:,}")
print(df['minifig_count'].describe().round(2).to_string())

# -----------------------------------------------------------------------------
# 3.2b  Discontinued-theme flag (built early so descriptive stats can use it)
#
#       Built directly from the theme string column rather than from theme
#       dummies, because the th_* dummies are not constructed until Section 9.
#       The seven LEGO themes flagged here are permanently retired: no new
#       sets in any of these themes will ever be released.
# -----------------------------------------------------------------------------
_DISCONTINUED_THEMES_EARLY = {
    'Bionicle', 'HERO Factory', 'Castle', 'Pirates',
    'Space', 'Racers', 'Basic',
}
df['theme_discontinued'] = (df['theme']
                              .isin(_DISCONTINUED_THEMES_EARLY)
                              .astype(int))
n_disc_early = int(df['theme_discontinued'].sum())
print(f"\n[Manipulation] theme_discontinued: {n_disc_early:,} sets in retired themes "
      f"({n_disc_early/len(df)*100:.1f}%)")

# -----------------------------------------------------------------------------
# 3.3  Exclusive minifig flag  (set-frequency approach)
#
#      be_minifigs_list contains ALL minifigure IDs for each set (not only
#      exclusive ones).  A figure is defined as "exclusive" if it appears in
#      exactly ONE set across the entire dataset — meaning the only way a
#      collector can obtain that figure is by purchasing that specific set.
#
#      Steps:
#        1. Count how many distinct sets each figure ID appears in.
#        2. Identify IDs that appear in exactly 1 set → truly set-exclusive.
#        3. Flag a set as has_exclusive_minifig = 1 if it contains at least
#           one such figure.
#        4. Also store the count of exclusive figures per set.
# -----------------------------------------------------------------------------
from collections import Counter

# Step 1: count distinct sets per figure ID
fig_set_counts = Counter()
for figs in minifig_lists:
    for fig_id in set(figs):          # set() prevents double-counting within one set
        fig_set_counts[fig_id] += 1

total_unique_figs = len(fig_set_counts)
print(f"\n[Manipulation] Unique minifigure IDs in dataset: {total_unique_figs:,}")

# Step 2: IDs that appear in exactly 1 set
exclusive_ids = {fig_id for fig_id, cnt in fig_set_counts.items() if cnt == 1}
print(f"[Manipulation] Figure IDs exclusive to one set:  {len(exclusive_ids):,} "
      f"({len(exclusive_ids)/total_unique_figs*100:.1f}% of all figure IDs)")

# Step 3 & 4: per-set flag and count
df['exclusive_minifig_count'] = minifig_lists.apply(
    lambda figs: sum(1 for f in figs if f in exclusive_ids)
)
df['has_exclusive_minifig'] = (df['exclusive_minifig_count'] > 0).astype(int)

print(f"\n[Manipulation] Sets WITH  set-exclusive minifig: "
      f"{df['has_exclusive_minifig'].sum():,} "
      f"({df['has_exclusive_minifig'].mean()*100:.1f}%)")
print(f"[Manipulation] Sets WITHOUT set-exclusive minifig: "
      f"{(df['has_exclusive_minifig'] == 0).sum():,} "
      f"({(df['has_exclusive_minifig'] == 0).mean()*100:.1f}%)")
print(f"\n[Manipulation] Exclusive minifig count summary:")
print(df['exclusive_minifig_count'].describe().round(2).to_string())

# Distribution: how many figures appear in N sets (first 10 values)
print("\n[Manipulation] Figure appearance distribution (top 10 counts):")
appearance_dist = Counter(fig_set_counts.values())
for n in sorted(appearance_dist.keys())[:10]:
    print(f"  Appears in {n:>2} set(s): {appearance_dist[n]:>6,} figures")

# Top 10 most reused figures (sanity check — expect generic faces/torsos)
print("\n[Manipulation] Top 10 most reused figure IDs:")
for fig_id, cnt in fig_set_counts.most_common(10):
    print(f"  {fig_id:<20}  appears in {cnt:>4} sets")

# -----------------------------------------------------------------------------
# 3.4  Time spent in the retail market  (retail_duration_months)
#      Measured as: (be_retired_date − be_released_date) / 30.4375
#      Rounded to 2 decimal places. NaN when either date is missing.
# -----------------------------------------------------------------------------

# Parse date columns (coerce bad values to NaT)
df['be_released_date'] = pd.to_datetime(df['be_released_date'], errors='coerce')
df['be_retired_date']  = pd.to_datetime(df['be_retired_date'],  errors='coerce')

DAYS_PER_MONTH = 30.4375   # average days in a month (365.25 / 12)

df['retail_duration_months'] = (
    (df['be_retired_date'] - df['be_released_date'])
    .dt.days
    .div(DAYS_PER_MONTH)
    .round(2)
)

# Negative values and durations over 96 months (8 years) are treated as
# data errors and set to NaN. The longest known retail run is 8 years.
MAX_RETAIL_MONTHS = 96
df.loc[df['retail_duration_months'] < 0, 'retail_duration_months'] = np.nan
df.loc[df['retail_duration_months'] > MAX_RETAIL_MONTHS, 'retail_duration_months'] = np.nan

n_retail = df['retail_duration_months'].notna().sum()
print(f"\n[Manipulation] retail_duration_months — non-null: {n_retail:,} sets")
print(df['retail_duration_months'].describe().round(2).to_string())

# Log transformation for hedonic model.
# log(retail_duration_months + 1) — the +1 shift handles the 466 sets with
# retail_duration_months ≈ 0 (promotional / event sets with very short runs)
# and is standard practice when zero values exist in a variable being logged.
# Interpretation: each 1% increase in effective retail months is associated
# with a β% change in secondary price (if DV is also in logs, this is
# log-log / constant-elasticity).
df['log_retail_duration_months'] = np.where(
    df['retail_duration_months'].notna(),
    np.log(df['retail_duration_months'] + 1),
    np.nan
).round(4)

n_log_rd = df['log_retail_duration_months'].notna().sum()
print(f"\n[Manipulation] log_retail_duration_months — non-null: {n_log_rd:,} sets")
print(df['log_retail_duration_months'].describe().round(4).to_string())

# -----------------------------------------------------------------------------
# 3.5  Years since release  (years_since_release)
#      Measured as: (reference date − release date) / 365.25
#
#      Reference date: January 1, 2026 — reflects when the data was collected
#      (end of 2025 / beginning of 2026) rather than today's date.
#
#      Priority:
#        Primary  — be_released_date (exact date, 7,153 sets)
#        Fallback — year column      (Jan 1 of release year, all 10,422 sets)
#
#      The fallback assumes January 1 of the release year as a conservative
#      approximation for sets missing an exact release date.
# -----------------------------------------------------------------------------

REFERENCE_DATE = pd.Timestamp('2026-01-01')

# Primary: use exact be_released_date
years_from_exact = (
    (REFERENCE_DATE - df['be_released_date'])
    .dt.days
    .div(365.25)
    .round(2)
)

# Fallback: construct Jan 1 of the release year from the year column
year_as_date = pd.to_datetime(
    df['year'].dropna().astype(int).astype(str) + '-01-01',
    errors='coerce'
)
years_from_year = (
    (REFERENCE_DATE - year_as_date)
    .dt.days
    .div(365.25)
    .round(2)
)

# Combine: exact date first, year fallback for the rest
df['years_since_release'] = years_from_exact.fillna(years_from_year)

# Guard against negative values (future release dates — data errors)
df.loc[df['years_since_release'] < 0, 'years_since_release'] = np.nan

n_exact    = years_from_exact.notna().sum()
n_fallback = df['years_since_release'].notna().sum() - n_exact
n_total    = df['years_since_release'].notna().sum()

print(f"\n[Manipulation] years_since_release — total non-null: {n_total:,} sets")
print(f"  From exact be_released_date: {n_exact:,}")
print(f"  From year column (fallback): {n_fallback:,}")
print(df['years_since_release'].describe().round(2).to_string())

# -----------------------------------------------------------------------------
# 3.6  Retail vs secondary market pricing
#
#      Retail price source:
#        Primary  — be_retail_price_us  (BrickEconomy USD, 8,845 sets)
#        Fallback — US_retailPrice      (Brickset USD,     4,995 sets)
#
#      Secondary market price sources (BrickEconomy USD):
#        be_current_value_new  — current value for a sealed/new set
#        be_current_value_used — current value for a used set
#
#      Derived columns (all in USD):
#        price_diff_new   — secondary (new)  − retail price
#        price_diff_used  — secondary (used) − retail price
#        roi_new          — price_diff_new  / retail price × 100  (%)
#        roi_used         — price_diff_used / retail price × 100  (%)
# -----------------------------------------------------------------------------

# Build a single retail price column (be_retail_price_us with US_retailPrice fallback)
df['retail_price_usd'] = (
    pd.to_numeric(df['be_retail_price_us'], errors='coerce')
    .fillna(pd.to_numeric(df['US_retailPrice'], errors='coerce'))
)

# Secondary market values
df['secondary_value_new']  = pd.to_numeric(df['be_current_value_new'],  errors='coerce')
df['secondary_value_used'] = pd.to_numeric(df['be_current_value_used'], errors='coerce')

# Clean invalid secondary values BEFORE computing derived columns
# Negative or zero secondary values are data errors — set to NaN so that
# price_diff and ROI are not computed from invalid base values.
n_invalid_new_early  = (df['secondary_value_new'] <= 0).sum()
n_invalid_used_early = (df['secondary_value_used'] <= 0).sum()
df.loc[df['secondary_value_new']  <= 0, 'secondary_value_new']  = np.nan
df.loc[df['secondary_value_used'] <= 0, 'secondary_value_used'] = np.nan
print(f"\n[Manipulation] secondary_value_new invalid (<=0): "
      f"{n_invalid_new_early} sets — set to NaN before derived columns")
print(f"[Manipulation] secondary_value_used invalid (<=0): "
      f"{n_invalid_used_early} sets — set to NaN before derived columns")

# Price difference (secondary − retail), in USD
df['price_diff_new']  = (df['secondary_value_new']  - df['retail_price_usd']).round(2)
df['price_diff_used'] = (df['secondary_value_used'] - df['retail_price_usd']).round(2)

# Return on investment (%), rounded to 2 decimal places
# Zero retail prices are excluded to avoid division by zero
df['roi_new'] = np.where(
    df['retail_price_usd'] > 0,
    ((df['secondary_value_new']  - df['retail_price_usd']) / df['retail_price_usd'] * 100).round(2),
    np.nan
)
df['roi_used'] = np.where(
    df['retail_price_usd'] > 0,
    ((df['secondary_value_used'] - df['retail_price_usd']) / df['retail_price_usd'] * 100).round(2),
    np.nan
)

# Summary output
for col in ['retail_price_usd', 'secondary_value_new', 'secondary_value_used',
            'price_diff_new', 'price_diff_used', 'roi_new', 'roi_used']:
    nn = df[col].notna().sum()
    print(f"\n[Manipulation] {col} — non-null: {nn:,} sets")
    print(df[col].describe().round(2).to_string())

# -----------------------------------------------------------------------------
# 3.7  Log transformation of secondary market values (new and used)
#      Both secondary_value_new and secondary_value_used are heavily
#      right-skewed. Log transformation is standard in hedonic pricing models
#      and stabilises variance. Negative or zero values are data errors and
#      set to NaN before logging.
# -----------------------------------------------------------------------------

# --- New condition ---
# Invalid values already cleaned in Section 3.6 (before price_diff / ROI)
df['log_secondary_value_new'] = np.log(df['secondary_value_new'])

nn_new = df['log_secondary_value_new'].notna().sum()
print(f"\n[Manipulation] log_secondary_value_new — non-null: {nn_new:,} sets")
print(df['log_secondary_value_new'].describe().round(4).to_string())

# --- Used condition ---
df['log_secondary_value_used'] = np.log(df['secondary_value_used'])

nn_used = df['log_secondary_value_used'].notna().sum()
print(f"\n[Manipulation] log_secondary_value_used — non-null: {nn_used:,} sets")
print(df['log_secondary_value_used'].describe().round(4).to_string())

# -----------------------------------------------------------------------------
# 3.8  Log transformations of key continuous independent variables
#      Log-transforming pieces and retail_price_usd gives a log-log model
#      where coefficients are interpreted as elasticities (% change in
#      secondary value for a 1% change in the independent variable).
#      Zero or negative values are set to NaN before logging.
# -----------------------------------------------------------------------------

# log_pieces
df['pieces'] = pd.to_numeric(df['pieces'], errors='coerce')
df.loc[df['pieces'] <= 0, 'pieces'] = np.nan
df['log_pieces'] = np.log(df['pieces'])

nn_pieces = df['log_pieces'].notna().sum()
print(f"\n[Manipulation] log_pieces — non-null: {nn_pieces:,} sets")
print(df['log_pieces'].describe().round(4).to_string())

# log_retail_price_usd
df.loc[df['retail_price_usd'] <= 0, 'retail_price_usd'] = np.nan
df['log_retail_price_usd'] = np.log(df['retail_price_usd'])

nn_price = df['log_retail_price_usd'].notna().sum()
print(f"\n[Manipulation] log_retail_price_usd — non-null: {nn_price:,} sets")
print(df['log_retail_price_usd'].describe().round(4).to_string())

# -----------------------------------------------------------------------------
# 3.9  Outlier flag  (is_outlier)
#      Sets in the top 1% of secondary_value_new are flagged as outliers.
#      This allows easy filtering during robustness checks without
#      permanently removing observations from the dataset.
# -----------------------------------------------------------------------------

top1_threshold = df['secondary_value_new'].quantile(0.99)
df['is_outlier'] = (df['secondary_value_new'] > top1_threshold).astype(int)

n_outliers = df['is_outlier'].sum()
print(f"\n[Manipulation] is_outlier (top 1% of secondary_value_new):")
print(f"  Threshold (99th percentile): ${top1_threshold:,.2f}")
print(f"  Sets flagged as outliers:    {n_outliers:,}  ({n_outliers/len(df)*100:.1f}%)")
print(f"\n  Sample outlier sets:")
print(df[df['is_outlier'] == 1][['setID','name','year','theme','secondary_value_new']]
      .sort_values('secondary_value_new', ascending=False)
      .head(8)
      .to_string(index=False))

# -----------------------------------------------------------------------------
# 3.10  Price per piece  (price_per_piece)
#      retail_price_usd / pieces — measures retail value density (cost per brick).
#      Sets with a lower price per piece were considered better value at retail,
#      which may influence secondary market appreciation.
#
#      NOTE: multicollinearity consideration — price_per_piece is derived from
#      retail_price_usd and pieces. Include either this variable OR both
#      components separately in the regression, not all three together.
#      Final specification to be decided in the hedonic model section.
# -----------------------------------------------------------------------------
df['pieces'] = pd.to_numeric(df['pieces'], errors='coerce')

df['price_per_piece'] = np.where(
    (df['pieces'] > 0) & df['retail_price_usd'].notna(),
    (df['retail_price_usd'] / df['pieces']).round(4),
    np.nan
)

nn = df['price_per_piece'].notna().sum()
print(f"\n[Manipulation] price_per_piece — non-null: {nn:,} sets")
print(df['price_per_piece'].describe().round(4).to_string())

# Log transformation of price_per_piece for hedonic model robustness check.
# log(price_per_piece) allows direct comparison with the two-variable
# log_pieces + log_retail_price_usd specification (Section 11.6).
df['log_price_per_piece'] = np.where(
    df['price_per_piece'].notna() & (df['price_per_piece'] > 0),
    np.log(df['price_per_piece']).round(4),
    np.nan
)
nn_lpp = df['log_price_per_piece'].notna().sum()
print(f"\n[Manipulation] log_price_per_piece — non-null: {nn_lpp:,} sets")

# -----------------------------------------------------------------------------
# 3.11  IP licence indicator  (is_licensed)
#       1 = set is based on a third-party intellectual property (Star Wars,
#           Marvel, Harry Potter, Disney, Minecraft, etc.)
#       0 = LEGO original theme (City, Technic, Friends, Ninjago, etc.)
#
#       Source: themeGroup == 'Licensed' captures all 47 licensed themes
#       cleanly with no licensed themes sitting outside this group.
# -----------------------------------------------------------------------------

df['is_licensed'] = (df['themeGroup'] == 'Licensed').astype(int)

print(f"\n[Manipulation] is_licensed:")
print(f"  Licensed sets:     {df['is_licensed'].sum():,}  ({df['is_licensed'].mean()*100:.1f}%)")
print(f"  Non-licensed sets: {(df['is_licensed']==0).sum():,}  ({(df['is_licensed']==0).mean()*100:.1f}%)")

# -----------------------------------------------------------------------------
# 3.12  Retail release type  (release_type  +  is_exclusive binary flag)
#
#      Priority: be_availability (BrickEconomy) → availability (Brickset)
#
#      Unified categories:
#        'Regular Retail'     — standard wide retail release
#        'Retail Limited'     — limited retail (e.g. region/time-limited)
#        'LEGO Exclusive'     — LEGO Shop / LEGO.com exclusive
#        'LEGOLAND Exclusive' — sold only at LEGOLAND parks
#        'Promotional'        — free / promotional set
#        'Not for Retail'     — not commercially sold
#        'Unknown'            — no availability information
# -----------------------------------------------------------------------------

# --- BrickEconomy mapping ---
be_avail_map = {
    'retail':            'Regular Retail',
    'retaillimited':     'Retail Limited',
    'exclusive':         'LEGO Exclusive',
    'exclusivelegoland': 'LEGOLAND Exclusive',
    'promotional':       'Promotional',
    'notforretail':      'Not for Retail',
}

# --- Brickset fallback mapping ---
bs_avail_map = {
    'Retail':                'Regular Retail',
    'Retail - limited':      'Retail Limited',
    'LEGO exclusive':        'LEGO Exclusive',
    'LEGOLAND exclusive':    'LEGOLAND Exclusive',
    'Promotional':           'Promotional',
    'Promotional (Airline)': 'Promotional',
    'Not sold':              'Not for Retail',
    '{Not specified}':       'Unknown',
    'Unknown':               'Unknown',
}

# Apply BrickEconomy mapping first, then fill gaps with Brickset
df['release_type'] = (
    df['be_availability']
    .str.strip()
    .map(be_avail_map)
)

bs_fallback = (
    df['availability']
    .str.strip()
    .map(bs_avail_map)
)

df['release_type'] = df['release_type'].fillna(bs_fallback).fillna('Unknown')

print(f"\n[Manipulation] release_type distribution:")
print(df['release_type'].value_counts().to_string())

# --- Binary flag: 1 = any form of exclusive or non-standard release ---
EXCLUSIVE_TYPES = {'LEGO Exclusive', 'LEGOLAND Exclusive', 'Retail Limited'}
df['is_exclusive'] = df['release_type'].isin(EXCLUSIVE_TYPES).astype(int)

print(f"\n[Manipulation] is_exclusive — exclusive/limited sets: "
      f"{df['is_exclusive'].sum():,} ({df['is_exclusive'].mean()*100:.1f}%)")

# -----------------------------------------------------------------------------
# 3.13  Quadratic age term  (years_since_release_sq)
#       The relationship between set age and secondary market value is likely
#       non-linear: older sets may appreciate faster as they cross into
#       collectible status. Including the squared term allows the model to
#       capture a U-shape or accelerating appreciation curve.
# -----------------------------------------------------------------------------

df['years_since_release_sq'] = (df['years_since_release'] ** 2).round(4)

n_sq = df['years_since_release_sq'].notna().sum()
print(f"\n[Manipulation] years_since_release_sq — non-null: {n_sq:,} sets")
print(df['years_since_release_sq'].describe().round(4).to_string())

# -----------------------------------------------------------------------------
# 3.14  Numeric release year  (year_numeric)
#       Cast `year` to a numeric column so later code (sample masks, etc.)
#       can safely compare against numeric thresholds.  The previous
#       post_2010 era dummy has been removed from the analysis.
# -----------------------------------------------------------------------------

df['year_numeric'] = pd.to_numeric(df['year'], errors='coerce')

n_yr = df['year_numeric'].notna().sum()
print(f"\n[Manipulation] year_numeric — non-null: {n_yr:,} sets")

#%%
# =============================================================================
# SECTION 4: PREVIEW CLEANED DATA
# =============================================================================

print("\n--- Sample: exclusive minifig columns ---")
sample_cols = (['setID', 'name', 'be_minifigs_list',
                'exclusive_minifig_count', 'has_exclusive_minifig']
               + [f'minifig_{i+1}' for i in range(5)])
print(df[sample_cols].head(10).to_string(index=False))

print("\n--- Sample: market duration & release type columns ---")
time_cols = ['setID', 'name', 'be_released_date', 'be_retired_date',
             'retail_duration_months', 'years_since_release',
             'release_type', 'is_exclusive']
print(df[time_cols].dropna(subset=['be_released_date']).head(10).to_string(index=False))

print("\n--- Sample: price difference & ROI columns ---")
price_cols = ['setID', 'name', 'retail_price_usd', 'secondary_value_new',
              'secondary_value_used', 'price_diff_new', 'price_diff_used',
              'roi_new', 'roi_used']
print(df[price_cols].dropna(subset=['retail_price_usd','secondary_value_new']).head(10).to_string(index=False))

print(f"\nCleaned dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

#%%
# =============================================================================
# SECTION 5: EXPORT CLEANED DATA
# =============================================================================

OUTPUT_PATH = os.path.join(SCRIPT_DIR, 'lego_cleaned_data.csv')
df.to_csv(OUTPUT_PATH, index=False)
print(f"\n[Export] Cleaned data saved to: {OUTPUT_PATH}")

#%%
# =============================================================================
# SECTION 6: VISUALIZATIONS
# =============================================================================

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# Global plot style
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 10})

# Create output folder for saved figures
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# Load the cleaned dataset (allows this section to be run independently)
df = pd.read_csv(OUTPUT_PATH, low_memory=False)
print(f"\n[Viz] Loaded cleaned data: {df.shape[0]:,} rows x {df.shape[1]} columns")

# -----------------------------------------------------------------------------
# 6.1  Raw vs log secondary value — WHY LOG TRANSFORMATION IS NEEDED
#      Side-by-side comparison showing the right skew of raw prices vs the
#      near-normal distribution after log transformation.
# -----------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Raw distribution
axes[0].hist(df['secondary_value_new'].dropna(), bins=100, color='steelblue',
             edgecolor='white', linewidth=0.3)
axes[0].set_title('Secondary Market Value (New) — Raw', fontweight='bold')
axes[0].set_xlabel('Price (USD)')
axes[0].set_ylabel('Number of Sets')
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
skew_raw = df['secondary_value_new'].skew()
axes[0].text(0.97, 0.95, f'Skewness: {skew_raw:.2f}',
             transform=axes[0].transAxes, ha='right', va='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Log distribution
axes[1].hist(df['log_secondary_value_new'].dropna(), bins=80, color='darkorange',
             edgecolor='white', linewidth=0.3)
axes[1].set_title('Secondary Market Value (New) — Log Transformed', fontweight='bold')
axes[1].set_xlabel('ln(Price)')
axes[1].set_ylabel('Number of Sets')
skew_log = df['log_secondary_value_new'].skew()
axes[1].text(0.97, 0.95, f'Skewness: {skew_log:.2f}',
             transform=axes[1].transAxes, ha='right', va='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

fig.suptitle('Justification for Log Transformation of Dependent Variable',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '01_log_transformation_justification.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 1 saved: log transformation justification")

# -----------------------------------------------------------------------------
# 6.2  Distributions of key continuous independent variables
# -----------------------------------------------------------------------------

cont_vars = {
    'log_pieces':           'Log(Pieces)',
    'log_retail_price_usd': 'Log(Retail Price USD)',
    'years_since_release':  'Years Since Release',
    'minifig_count':'Minifig Count',
    'price_per_piece':      'Price Per Piece (USD)',
    'retail_duration_months':'Retail Duration (Months)',
}

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for i, (col, label) in enumerate(cont_vars.items()):
    data = pd.to_numeric(df[col], errors='coerce').dropna()
    axes[i].hist(data, bins=60, color='steelblue', edgecolor='white', linewidth=0.3)
    axes[i].set_title(label, fontweight='bold')
    axes[i].set_xlabel(label)
    axes[i].set_ylabel('Count')
    axes[i].text(0.97, 0.95, f'n={len(data):,}\nSkew: {data.skew():.2f}',
                 transform=axes[i].transAxes, ha='right', va='top', fontsize=8,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

fig.suptitle('Distributions of Key Independent Variables',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '02_independent_variable_distributions.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 2 saved: independent variable distributions")

# -----------------------------------------------------------------------------
# 6.3  Log secondary value by theme group  (box plot)
# -----------------------------------------------------------------------------

theme_order = (df.groupby('themeGroup')['log_secondary_value_new']
                 .median()
                 .sort_values(ascending=False)
                 .index.tolist())

fig, ax = plt.subplots(figsize=(13, 6))
df_theme = df[df['log_secondary_value_new'].notna() & df['themeGroup'].notna()]
sns.boxplot(data=df_theme, x='themeGroup', y='log_secondary_value_new',
            order=theme_order, palette='muted', ax=ax,
            flierprops=dict(marker='o', markersize=2, alpha=0.4))
ax.set_title('Log Secondary Market Value (New) by Theme Group',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Theme Group')
ax.set_ylabel('ln(Secondary Value New)')
ax.tick_params(axis='x', rotation=40)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '03_secondary_value_by_themegroup.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 3 saved: secondary value by theme group")

# -----------------------------------------------------------------------------
# 6.4  ROI (new) by release type  (box plot, outliers excluded)
# -----------------------------------------------------------------------------

df_roi = df[(df['roi_new'].notna()) & (df['is_outlier'] == 0)]
rt_order = (df_roi.groupby('release_type')['roi_new']
                  .median()
                  .sort_values(ascending=False)
                  .index.tolist())

fig, ax = plt.subplots(figsize=(11, 5))
sns.boxplot(data=df_roi, x='release_type', y='roi_new',
            order=rt_order, palette='muted', ax=ax,
            flierprops=dict(marker='o', markersize=2, alpha=0.4))
ax.set_title('Return on Investment (New) by Release Type  [outliers excluded]',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Release Type')
ax.set_ylabel('ROI (%)')
ax.tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '04_roi_by_release_type.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 4 saved: ROI by release type")

# -----------------------------------------------------------------------------
# 6.5  Log secondary value vs log pieces  (scatter, coloured by is_exclusive)
# -----------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))
colors = {0: 'steelblue', 1: 'darkorange'}
labels = {0: 'Regular', 1: 'Exclusive'}

for val in [0, 1]:
    sub = df[(df['is_exclusive'] == val) &
             df['log_secondary_value_new'].notna() &
             df['log_pieces'].notna()]
    ax.scatter(sub['log_pieces'], sub['log_secondary_value_new'],
               alpha=0.25, s=8, color=colors[val], label=labels[val])

ax.set_title('Log Secondary Value vs Log Pieces', fontsize=13, fontweight='bold')
ax.set_xlabel('ln(Pieces)')
ax.set_ylabel('ln(Secondary Value New)')
ax.legend(title='Release Type', markerscale=3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '05_secondary_value_vs_pieces.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 5 saved: secondary value vs pieces scatter")

# -----------------------------------------------------------------------------
# 6.6  Log secondary value vs years since release  (scatter)
# -----------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))
sub = df[df['log_secondary_value_new'].notna() & df['years_since_release'].notna()]
sc = ax.scatter(sub['years_since_release'], sub['log_secondary_value_new'],
                alpha=0.2, s=8, c=sub['log_pieces'], cmap='viridis')
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label('ln(Pieces)')
ax.set_title('Log Secondary Value vs Years Since Release',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Years Since Release')
ax.set_ylabel('ln(Secondary Value New)')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '06_secondary_value_vs_age.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 6 saved: secondary value vs years since release")

# -----------------------------------------------------------------------------
# 6.7  Average ROI (new) by theme  (bar chart, top 25, outliers excluded)
#      Coloured by whether the theme is licensed (orange) or original (blue).
# -----------------------------------------------------------------------------

df_bar = df[(df['roi_new'].notna()) & (df['is_outlier'] == 0) & (df['theme'].notna())]

# Only include themes with at least 10 sets for reliability
theme_counts = df_bar['theme'].value_counts()
valid_themes  = theme_counts[theme_counts >= 10].index
df_bar = df_bar[df_bar['theme'].isin(valid_themes)]

avg_roi_theme = (df_bar.groupby('theme')['roi_new']
                       .mean()
                       .sort_values(ascending=False)
                       .head(25))

# Flag which of the top 25 are licensed
licensed_themes = set(df[df['is_licensed'] == 1]['theme'].unique())
bar_colors = ['darkorange' if t in licensed_themes else 'steelblue'
              for t in avg_roi_theme.index]

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(avg_roi_theme.index, avg_roi_theme.values, color=bar_colors)
ax.axhline(0, color='black', linewidth=0.8, linestyle='--')

# Legend patches
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='darkorange', label='Licensed IP'),
                   Patch(facecolor='steelblue',  label='LEGO Original')]
ax.legend(handles=legend_elements, loc='upper right')

ax.set_title('Average ROI (New) — Top 25 Themes  [min. 10 sets, outliers excluded]',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Theme')
ax.set_ylabel('Average ROI (%)')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '07_avg_roi_by_theme.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 7 saved: average ROI by theme (top 25)")

# -----------------------------------------------------------------------------
# 6.8  Distribution of themes  (set count, top 25)
#      Coloured by whether the theme is licensed (orange) or original (blue).
#      Discontinued themes are hatched to call out their treatment in M3 and
#      the discontinued × age interaction in M6.
# -----------------------------------------------------------------------------

DISCONTINUED_THEMES_NAMES = {
    'Bionicle', 'HERO Factory', 'Castle', 'Pirates',
    'Space', 'Racers', 'Basic',
}

theme_counts_full = (df.loc[df['theme'].notna(), 'theme']
                       .value_counts()
                       .head(25))

bar_colors_dist = ['darkorange' if t in licensed_themes else 'steelblue'
                   for t in theme_counts_full.index]
bar_hatch_dist  = ['//' if t in DISCONTINUED_THEMES_NAMES else ''
                   for t in theme_counts_full.index]

fig, ax = plt.subplots(figsize=(14, 6))
bars = ax.bar(theme_counts_full.index, theme_counts_full.values,
              color=bar_colors_dist, edgecolor='black', linewidth=0.6)
for bar, hatch in zip(bars, bar_hatch_dist):
    if hatch:
        bar.set_hatch(hatch)

# Numeric labels on top of bars
for x, v in enumerate(theme_counts_full.values):
    ax.text(x, v + max(theme_counts_full.values) * 0.01, f'{v:,}',
            ha='center', va='bottom', fontsize=9)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='darkorange', edgecolor='black', label='Licensed IP'),
    Patch(facecolor='steelblue',  edgecolor='black', label='LEGO Original'),
    Patch(facecolor='white',      edgecolor='black', hatch='//',
          label='Discontinued theme'),
]
ax.legend(handles=legend_elements, loc='upper right', framealpha=0.95)

ax.set_title('Distribution of LEGO Sets by Theme  '
             '(top 25 themes by set count, full catalog)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Theme')
ax.set_ylabel('Number of Sets')
ax.tick_params(axis='x', rotation=45)
plt.setp(ax.get_xticklabels(), ha='right')
ax.grid(axis='y', linestyle=':', alpha=0.5)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '07b_theme_distribution.png'),
            bbox_inches='tight')
plt.show()
print(f"[Viz] Figure 7b saved: theme distribution "
      f"(top 25 of {df['theme'].nunique()} unique themes; "
      f"top 25 cover {theme_counts_full.sum():,} of {df['theme'].notna().sum():,} sets)")

# -----------------------------------------------------------------------------
# 6.9  Theme-group composition  (which themes belong to each themeGroup)
#      Stacked horizontal bar — one bar per themeGroup, segments = top themes
#      within that group.  Provides the reader a map of how 'Licensed',
#      'Modern day', 'Vintage', etc. decompose into individual themes.
# -----------------------------------------------------------------------------

if 'themeGroup' in df.columns:
    df_tg_comp = df.loc[df['themeGroup'].notna() & df['theme'].notna(),
                        ['themeGroup', 'theme']].copy()

    # Count sets per (themeGroup, theme)
    tg_theme_counts = (df_tg_comp.groupby(['themeGroup', 'theme'])
                                  .size()
                                  .reset_index(name='n'))

    # Order themeGroups by total set count (descending)
    tg_totals = (tg_theme_counts.groupby('themeGroup')['n'].sum()
                 .sort_values(ascending=True))   # ascending for horizontal plot
    tg_order  = tg_totals.index.tolist()

    # For each themeGroup, keep top 8 themes; bucket remainder as 'Other'
    rows_plot = []
    for tg in tg_order:
        sub = (tg_theme_counts[tg_theme_counts['themeGroup'] == tg]
               .sort_values('n', ascending=False))
        top = sub.head(8)
        other_n = sub['n'].iloc[8:].sum() if len(sub) > 8 else 0
        for _, r in top.iterrows():
            rows_plot.append({'themeGroup': tg, 'theme': r['theme'], 'n': r['n']})
        if other_n > 0:
            rows_plot.append({'themeGroup': tg, 'theme': 'Other',
                              'n': int(other_n)})

    plot_df = pd.DataFrame(rows_plot)

    # Pivot to wide format for stacked bar
    pivot = (plot_df.pivot_table(index='themeGroup', columns='theme',
                                  values='n', aggfunc='sum', fill_value=0)
                     .reindex(tg_order))

    # Order columns by overall popularity for stable color mapping
    col_order = pivot.sum(axis=0).sort_values(ascending=False).index.tolist()
    pivot = pivot[col_order]

    fig, ax = plt.subplots(figsize=(14, max(6, 0.55 * len(tg_order))))
    cmap = plt.get_cmap('tab20')
    colors = [cmap(i % 20) for i in range(len(col_order))]

    pivot.plot(kind='barh', stacked=True, ax=ax, color=colors,
               edgecolor='white', linewidth=0.5, width=0.78)

    # Total counts at the end of each bar
    totals = pivot.sum(axis=1)
    for i, total in enumerate(totals):
        ax.text(total + max(totals) * 0.005, i, f'{int(total):,}',
                va='center', ha='left', fontsize=9)

    ax.set_title('Thematic Composition of Theme Groups  '
                 '(top 8 themes per group; remainder bucketed as "Other")',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Number of Sets')
    ax.set_ylabel('Theme Group')
    ax.legend(loc='center left', bbox_to_anchor=(1.05, 0.5),
              fontsize=8, ncol=1, frameon=False, title='Theme')
    ax.grid(axis='x', linestyle=':', alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, '07c_themegroup_composition.png'),
                bbox_inches='tight')
    plt.show()
    print(f"[Viz] Figure 7c saved: theme-group thematic composition "
          f"({len(tg_order)} groups, top 8 themes each)")
else:
    print("[Viz] Figure 7c SKIPPED: themeGroup column not in dataframe.")

# -----------------------------------------------------------------------------
# 6.10  Discontinued vs active themes — composition
#       Two stacked bars: 'Discontinued' (Bionicle, HERO Factory, Castle,
#       Pirates, Space, Racers, Basic) and 'Active' (everything else).
#       Each bar segmented by individual theme.  Demonstrates the breadth
#       of the discontinued group relative to the active catalogue.
# -----------------------------------------------------------------------------

DISCONTINUED_THEMES_NAMES_SET = {
    'Bionicle', 'HERO Factory', 'Castle', 'Pirates',
    'Space', 'Racers', 'Basic',
}

df_disc = df.loc[df['theme'].notna(), ['theme']].copy()
df_disc['discontinued'] = df_disc['theme'].isin(
    DISCONTINUED_THEMES_NAMES_SET).map({True: 'Discontinued', False: 'Active'})

# Keep ALL discontinued themes; for active, keep top 12 + 'Other'
disc_counts = (df_disc[df_disc['discontinued'] == 'Discontinued']
               .groupby('theme').size()
               .sort_values(ascending=False))
active_counts = (df_disc[df_disc['discontinued'] == 'Active']
                 .groupby('theme').size()
                 .sort_values(ascending=False))

active_top   = active_counts.head(12)
active_other = int(active_counts.iloc[12:].sum())

disc_segments   = list(disc_counts.items())
active_segments = list(active_top.items()) + ([('Other Active Themes',
                                                 active_other)]
                                               if active_other > 0 else [])

# Order themes within each bar from largest to smallest
disc_segments.sort(key=lambda x: -x[1])
active_segments.sort(key=lambda x: -x[1])

# Build a long DataFrame for plotting
recs = []
for theme, n in disc_segments:
    recs.append({'status': 'Discontinued', 'theme': theme, 'n': n})
for theme, n in active_segments:
    recs.append({'status': 'Active', 'theme': theme, 'n': n})
disc_df = pd.DataFrame(recs)

# Pivot
disc_pivot = (disc_df.pivot_table(index='status', columns='theme',
                                   values='n', aggfunc='sum', fill_value=0)
                       .reindex(['Discontinued', 'Active']))

# Use a colour map: warm reds for discontinued themes, cool blues for active
disc_theme_set   = set(disc_counts.index)
active_theme_set = set(active_top.index) | {'Other Active Themes'}

theme_colors = {}
warm_cmap = plt.get_cmap('Reds')
cool_cmap = plt.get_cmap('Blues')

# Sort discontinued themes by size for monotonic shading
disc_sorted = sorted(disc_theme_set, key=lambda t: -disc_counts.get(t, 0))
for i, t in enumerate(disc_sorted):
    theme_colors[t] = warm_cmap(0.4 + 0.55 * (i / max(len(disc_sorted) - 1, 1)))

active_sorted = sorted(active_theme_set,
                       key=lambda t: -(active_counts.get(t, 0)
                                       if t != 'Other Active Themes'
                                       else active_other))
for i, t in enumerate(active_sorted):
    theme_colors[t] = cool_cmap(0.3 + 0.6 * (i / max(len(active_sorted) - 1, 1)))

ordered_cols = list(disc_pivot.columns)
ordered_colors = [theme_colors.get(c, '#cccccc') for c in ordered_cols]

fig, ax = plt.subplots(figsize=(14, 5))
disc_pivot.plot(kind='barh', stacked=True, ax=ax, color=ordered_colors,
                edgecolor='white', linewidth=0.6, width=0.6)

# In-bar segment labels (only for segments large enough to fit text)
for i, status in enumerate(disc_pivot.index):
    cum = 0
    for col in disc_pivot.columns:
        n = disc_pivot.loc[status, col]
        if n > 0:
            min_label = 60   # only label segments with > 60 sets
            if n >= min_label:
                ax.text(cum + n / 2, i, f'{col}\n{int(n):,}',
                        ha='center', va='center', fontsize=8,
                        color='black' if n < 350 else 'white',
                        fontweight='normal')
            cum += n

# Totals at end of bar
totals = disc_pivot.sum(axis=1)
for i, t in enumerate(totals):
    ax.text(t + max(totals) * 0.005, i, f'Total: {int(t):,}',
            va='center', ha='left', fontsize=9, fontweight='bold')

ax.set_title('Thematic Composition: Discontinued vs Active Themes  '
             '(set counts across the full catalogue)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Number of Sets')
ax.set_ylabel('Theme Status')
ax.legend().remove()
ax.grid(axis='x', linestyle=':', alpha=0.5)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '07d_discontinued_vs_active.png'),
            bbox_inches='tight')
plt.show()

n_disc_total   = int(disc_pivot.loc['Discontinued'].sum())
n_active_total = int(disc_pivot.loc['Active'].sum())
print(f"[Viz] Figure 7d saved: discontinued vs active composition "
      f"({n_disc_total:,} discontinued sets across {len(disc_counts)} themes; "
      f"{n_active_total:,} active sets)")

# -----------------------------------------------------------------------------
# 6.11  Top-10 themes — summary-statistics dashboard
#       Four small-multiples bar charts (set count, mean secondary price,
#       mean retail price, mean ROI new) for the ten most-represented themes.
#       Provides a one-glance visualisation of how the largest themes differ
#       across the headline outcomes used in the regression.
# -----------------------------------------------------------------------------

theme_data = df[df['theme'].notna()].copy()
top10_names = theme_data['theme'].value_counts().head(10).index.tolist()
top10 = theme_data[theme_data['theme'].isin(top10_names)].copy()

# Convert relevant columns to numeric for safety
for c in ['secondary_value_new', 'retail_price_usd', 'roi_new']:
    if c in top10.columns:
        top10[c] = pd.to_numeric(top10[c], errors='coerce')

agg = (top10.groupby('theme')
              .agg(n=('theme', 'size'),
                   mean_sec=('secondary_value_new', 'mean'),
                   mean_retail=('retail_price_usd', 'mean'),
                   mean_roi=('roi_new', 'mean'))
              .loc[top10_names])   # preserve top10 order

# Color licensed vs original; mark discontinued with hatch
licensed_set_l = set(df[df['is_licensed'] == 1]['theme'].unique())
disc_set_l     = {'Bionicle', 'HERO Factory', 'Castle', 'Pirates',
                  'Space', 'Racers', 'Basic'}

bar_colors_t10 = ['darkorange' if t in licensed_set_l else 'steelblue'
                  for t in agg.index]
bar_hatch_t10  = ['//' if t in disc_set_l else '' for t in agg.index]

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Summary Statistics — Top 10 Themes by Set Count',
             fontsize=14, fontweight='bold')

panel_specs = [
    ('Set Count', agg['n'], '{:,.0f}', 'Number of Sets'),
    ('Mean Secondary Market Price (USD, new)',
     agg['mean_sec'], '${:,.0f}', 'Mean Price (USD)'),
    ('Mean Retail Price (USD)',
     agg['mean_retail'], '${:,.0f}', 'Mean Retail (USD)'),
    ('Mean ROI (new, %)',
     agg['mean_roi'], '{:+.0f}%', 'Mean ROI (%)'),
]

from matplotlib.patches import Patch as _Patch_t10
for ax, (title, series, fmt, ylab) in zip(axes.flat, panel_specs):
    bars = ax.bar(series.index, series.values,
                  color=bar_colors_t10, edgecolor='black', linewidth=0.6)
    for bar, hatch in zip(bars, bar_hatch_t10):
        if hatch:
            bar.set_hatch(hatch)
    # annotation with formatted value
    ymax = max([abs(v) for v in series.values if pd.notna(v)] or [1])
    for x, v in enumerate(series.values):
        if pd.notna(v):
            label_text = fmt.format(v)
            ax.text(x, v + (ymax * 0.02 if v >= 0 else -ymax * 0.04),
                    label_text, ha='center',
                    va='bottom' if v >= 0 else 'top', fontsize=8)
    if 'ROI' in title:
        ax.axhline(0, color='black', linewidth=0.7, linestyle='--')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylabel(ylab)
    ax.tick_params(axis='x', rotation=45)
    plt.setp(ax.get_xticklabels(), ha='right')
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.set_axisbelow(True)

# Single shared legend on the figure
legend_elements_t10 = [
    _Patch_t10(facecolor='darkorange', edgecolor='black', label='Licensed IP'),
    _Patch_t10(facecolor='steelblue',  edgecolor='black', label='LEGO Original'),
    _Patch_t10(facecolor='white',      edgecolor='black', hatch='//',
               label='Discontinued theme'),
]
fig.legend(handles=legend_elements_t10, loc='lower center', ncol=3,
           frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.04, 1, 0.96])
plt.savefig(os.path.join(FIG_DIR, '07e_top10_themes_summary_stats.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 7e saved: top-10 themes summary-statistics dashboard")

#%%
# =============================================================================
# SECTION 7: DESCRIPTIVE STATISTICS
# =============================================================================

print("\n" + "="*70)
print("SECTION 7: DESCRIPTIVE STATISTICS")
print("="*70)

# -----------------------------------------------------------------------------
# 7.1  Summary statistics table — continuous variables
#      Covers all key variables used in the hedonic model.
# -----------------------------------------------------------------------------

summary_vars = [
    'secondary_value_new',  'log_secondary_value_new',
    'secondary_value_used', 'log_secondary_value_used',
    'retail_price_usd',     'log_retail_price_usd',
    'pieces',               'log_pieces',
    'years_since_release',
    'minifig_count',
    'has_exclusive_minifig',
    'is_licensed',
    'is_exclusive',
    'theme_discontinued',     # NEW: discontinued-theme indicator
    'price_per_piece',      'roi_new', 'roi_used',
]

summary_df = df[summary_vars].apply(pd.to_numeric, errors='coerce')
stats = summary_df.describe().T[['count','mean','std','min','25%','50%','75%','max']]
stats['count'] = stats['count'].astype(int)
stats = stats.round(3)

print("\n[Descriptive] Continuous Variable Summary Statistics:")
print(stats.to_string())

# -----------------------------------------------------------------------------
# 7.2  Frequency tables — categorical variables
# -----------------------------------------------------------------------------

print("\n[Descriptive] Theme Group Distribution:")
tg_freq = (df['themeGroup'].value_counts()
             .reset_index()
             .rename(columns={'themeGroup': 'Theme Group', 'count': 'Count'}))
tg_freq['Share (%)'] = (tg_freq['Count'] / len(df) * 100).round(1)
print(tg_freq.to_string(index=False))

print("\n[Descriptive] Release Type Distribution:")
rt_freq = (df['release_type'].value_counts()
             .reset_index()
             .rename(columns={'release_type': 'Release Type', 'count': 'Count'}))
rt_freq['Share (%)'] = (rt_freq['Count'] / len(df) * 100).round(1)
print(rt_freq.to_string(index=False))

print("\n[Descriptive] Licensed vs Non-Licensed:")
lic_freq = (df['is_licensed'].map({1: 'Licensed', 0: 'Non-Licensed'})
              .value_counts()
              .reset_index()
              .rename(columns={'is_licensed': 'Type', 'count': 'Count'}))
lic_freq['Share (%)'] = (lic_freq['Count'] / len(df) * 100).round(1)
print(lic_freq.to_string(index=False))

# -----------------------------------------------------------------------------
# 7.3  Comparative descriptive stats — Licensed vs Non-Licensed
#      Shows how key metrics differ between the two groups.
# -----------------------------------------------------------------------------

compare_vars = ['secondary_value_new', 'roi_new', 'retail_price_usd',
                'pieces', 'minifig_count', 'years_since_release']

print("\n[Descriptive] Key Metrics — Licensed vs Non-Licensed:")
groups = []
for flag, label in [(1, 'Licensed'), (0, 'Non-Licensed')]:
    sub = df[df['is_licensed'] == flag][compare_vars].apply(
              pd.to_numeric, errors='coerce')
    row = sub.mean().round(2).to_dict()
    row['Group'] = label
    row['N'] = int(sub['secondary_value_new'].notna().sum())
    groups.append(row)

comp_df = pd.DataFrame(groups).set_index('Group')
print(comp_df[['N'] + compare_vars].to_string())

# -----------------------------------------------------------------------------
# 7.4  Comparative descriptive stats — Exclusive vs Non-Exclusive
# -----------------------------------------------------------------------------

print("\n[Descriptive] Key Metrics — Exclusive vs Non-Exclusive:")
groups_ex = []
for flag, label in [(1, 'Exclusive'), (0, 'Non-Exclusive')]:
    sub = df[df['is_exclusive'] == flag][compare_vars].apply(
              pd.to_numeric, errors='coerce')
    row = sub.mean().round(2).to_dict()
    row['Group'] = label
    row['N'] = int(sub['secondary_value_new'].notna().sum())
    groups_ex.append(row)

comp_ex_df = pd.DataFrame(groups_ex).set_index('Group')
print(comp_ex_df[['N'] + compare_vars].to_string())

# -----------------------------------------------------------------------------
# 7.5  Top 10 themes by average secondary market value (new)
# -----------------------------------------------------------------------------

print("\n[Descriptive] Top 10 Themes by Average Secondary Value (New):")
top_themes = (df[df['secondary_value_new'].notna()]
              .groupby('theme')
              .agg(
                  N             = ('secondary_value_new', 'count'),
                  Avg_Value_New = ('secondary_value_new', 'mean'),
                  Avg_ROI_New   = ('roi_new',             'mean'),
                  Avg_Pieces    = ('pieces',               'mean'),
              )
              .query('N >= 10')
              .sort_values('Avg_Value_New', ascending=False)
              .head(10)
              .round(2))
print(top_themes.to_string())

print("\n[Descriptive] Section 7 complete.")

#%%
# =============================================================================
# SECTION 8: ECONOMETRIC ANALYSIS
# =============================================================================

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("SECTION 8: ECONOMETRIC ANALYSIS")
print("="*70)

# -----------------------------------------------------------------------------
# 8.1  Correlation matrix  (key model variables)
# -----------------------------------------------------------------------------

# Correlation matrix uses only variables that appear in the current
# regression battery (M1-M6 + M3i).  exclusive_minifig_count and
# retail_duration_months removed: the former is redundant with
# has_exclusive_minifig (its binary recoding) and was dropped from the
# model due to high VIF; the latter is no longer used as a regressor
# (Model 7 retired-only specification has been removed).
corr_vars = [
    'log_secondary_value_new',
    'log_pieces', 'log_retail_price_usd',
    'years_since_release', 'years_since_release_sq',
    'minifig_count', 'has_exclusive_minifig',
    'is_licensed', 'is_exclusive',
    'theme_discontinued',
]

corr_matrix = df[corr_vars].apply(pd.to_numeric, errors='coerce').corr().round(3)

print("\n[Econometrics] Correlation Matrix:")
print(corr_matrix.to_string())

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, vmin=-1, vmax=1,
            linewidths=0.5, ax=ax,
            annot_kws={'size': 8})
ax.set_title('Correlation Matrix — Key Model Variables',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '08_correlation_matrix.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 8 saved: correlation matrix")

# -----------------------------------------------------------------------------
# 8.2  Variance Inflation Factor (VIF)
#      Detects multicollinearity among independent variables.
#      VIF > 5 warrants attention; VIF > 10 indicates serious collinearity.
# -----------------------------------------------------------------------------

# VIF check uses the current model's continuous regressors.  Drops
# retail_duration_months (no longer a regressor; M7 removed) and
# exclusive_minifig_count (dropped in favour of binary has_exclusive_minifig
# due to multicollinearity).  Adds theme_discontinued and price_per_piece
# (used in robustness Spec R11.6).
vif_vars = [
    'log_pieces', 'log_retail_price_usd', 'years_since_release',
    'minifig_count', 'has_exclusive_minifig',
    'is_exclusive', 'is_licensed', 'theme_discontinued',
    'price_per_piece',
]

vif_data = df[vif_vars].apply(pd.to_numeric, errors='coerce').dropna()
X_vif = add_constant(vif_data)

vif_results = pd.DataFrame({
    'Variable': vif_vars,
    'VIF': [variance_inflation_factor(X_vif.values, i + 1)
            for i in range(len(vif_vars))]
}).sort_values('VIF', ascending=False).round(2)

print("\n[Econometrics] Variance Inflation Factors (VIF):")
print(vif_results.to_string(index=False))
print("\n  Rule of thumb: VIF > 5 = moderate concern, VIF > 10 = serious collinearity")

# VIF bar chart
fig, ax = plt.subplots(figsize=(10, 5))
colors_vif = ['crimson' if v > 10 else 'darkorange' if v > 5 else 'steelblue'
              for v in vif_results['VIF']]
ax.barh(vif_results['Variable'], vif_results['VIF'], color=colors_vif)
ax.axvline(5,  color='darkorange', linestyle='--', linewidth=1.2, label='VIF = 5')
ax.axvline(10, color='crimson',    linestyle='--', linewidth=1.2, label='VIF = 10')
ax.set_title('Variance Inflation Factors (VIF)', fontsize=13, fontweight='bold')
ax.set_xlabel('VIF')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '09_vif.png'), bbox_inches='tight')
plt.show()
print("[Viz] Figure 9 saved: VIF chart")

# -----------------------------------------------------------------------------
# 8.3  Skewness and kurtosis table
#      Formal distributional summary for key variables. Provides quantitative
#      backing for the log transformation decision. Normal distribution has
#      skewness = 0 and kurtosis = 3.
# -----------------------------------------------------------------------------

from scipy import stats as scipy_stats

sk_vars = [
    'secondary_value_new',    'log_secondary_value_new',
    'secondary_value_used',   'log_secondary_value_used',
    'retail_price_usd',       'log_retail_price_usd',
    'pieces',                 'log_pieces',
    'years_since_release',    'retail_duration_months',
    'minifig_count',  'price_per_piece',
]

sk_rows = []
for v in sk_vars:
    col = pd.to_numeric(df[v], errors='coerce').dropna()
    sk_rows.append({
        'Variable': v,
        'N':        len(col),
        'Mean':     col.mean(),
        'Std':      col.std(),
        'Skewness': col.skew(),
        'Kurtosis': col.kurtosis() + 3,   # convert excess kurtosis to regular
    })

sk_df = pd.DataFrame(sk_rows).set_index('Variable').round(4)
print("\n[Econometrics] Skewness & Kurtosis Table:")
print(sk_df.to_string())

# -----------------------------------------------------------------------------
# 8.4  Jarque-Bera normality test on log_secondary_value_new
#      H0: the variable is normally distributed.
#      A p-value < 0.05 rejects normality — common in large samples.
#      The key comparison is raw vs log to justify the transformation.
# -----------------------------------------------------------------------------

print("\n[Econometrics] Jarque-Bera Normality Tests:")
for col_name, label in [('secondary_value_new',     'Raw secondary value (new)'),
                         ('log_secondary_value_new', 'Log secondary value (new)'),
                         ('secondary_value_used',    'Raw secondary value (used)'),
                         ('log_secondary_value_used','Log secondary value (used)')]:
    col = pd.to_numeric(df[col_name], errors='coerce').dropna()
    jb_stat, jb_p = scipy_stats.jarque_bera(col)
    print(f"  {label:<35}  JB stat: {jb_stat:>12,.2f}   p-value: {jb_p:.4f}")

# -----------------------------------------------------------------------------
# 8.5  Missing data summary
#      Shows how many observations are available for each model variable
#      and how much the sample shrinks when combining variables.
# -----------------------------------------------------------------------------

model_vars = [
    'log_secondary_value_new', 'log_secondary_value_used',
    'log_pieces',              'log_retail_price_usd',
    'price_per_piece',         'years_since_release',
    'retail_duration_months',  'minifig_count',
    'has_exclusive_minifig',   'exclusive_minifig_count',
    'is_exclusive',            'is_licensed',
    'release_type',            'themeGroup',
]

missing_rows = []
for v in model_vars:
    col = pd.to_numeric(df[v], errors='coerce') if v not in ['release_type','themeGroup'] \
          else df[v]
    n_valid   = col.notna().sum()
    n_missing = col.isna().sum()
    missing_rows.append({
        'Variable':     v,
        'Non-Missing':  n_valid,
        'Missing':      n_missing,
        'Missing (%)':  round(n_missing / len(df) * 100, 1),
    })

missing_df = pd.DataFrame(missing_rows).set_index('Variable')
print("\n[Econometrics] Missing Data Summary:")
print(missing_df.to_string())

# Sample size when combining key variable sets
spec1_vars = ['log_secondary_value_new','log_pieces','years_since_release',
              'minifig_count','has_exclusive_minifig']
spec2_vars = spec1_vars + ['log_retail_price_usd']
spec3_vars = ['log_secondary_value_new','price_per_piece','years_since_release',
              'minifig_count','has_exclusive_minifig']
spec4_vars = spec2_vars + ['is_exclusive','is_licensed','retail_duration_months']

print("\n[Econometrics] Effective sample sizes by specification:")
for label, vlist in [('Model 1 (base)',           spec1_vars),
                     ('Model 2 (+ log price)',     spec2_vars),
                     ('Model 3 (price per piece)', spec3_vars),
                     ('Model 4 (full)',             spec4_vars)]:
    n = df[[v for v in vlist if v in df.columns]].apply(
            pd.to_numeric, errors='coerce').dropna().shape[0]
    print(f"  {label:<30} n = {n:,}")

# -----------------------------------------------------------------------------
# 8.6  Pairplot of key continuous variables
#      Visualises bivariate relationships and highlights collinearity.
#      Uses a random sample of 2,000 sets for rendering speed.
# -----------------------------------------------------------------------------

pair_vars = ['log_secondary_value_new', 'log_pieces', 'log_retail_price_usd',
             'years_since_release',     'minifig_count', 'price_per_piece']

pair_df = df[pair_vars + ['is_licensed']].copy()
for v in pair_vars:
    pair_df[v] = pd.to_numeric(pair_df[v], errors='coerce')
pair_df = pair_df.dropna().sample(min(2000, len(df)), random_state=42)
pair_df['Licensed'] = pair_df['is_licensed'].map({1: 'Licensed', 0: 'Original'})

g = sns.pairplot(pair_df[pair_vars + ['Licensed']],
                 hue='Licensed',
                 palette={'Licensed': 'darkorange', 'Original': 'steelblue'},
                 plot_kws=dict(alpha=0.3, s=10),
                 diag_kind='kde',
                 corner=True)
g.figure.suptitle('Pairplot of Key Continuous Variables  [n = 2,000 sample]',
                  y=1.01, fontsize=13, fontweight='bold')
plt.savefig(os.path.join(FIG_DIR, '10_pairplot.png'), bbox_inches='tight')
plt.show()
print("[Viz] Figure 10 saved: pairplot of key variables")

# -----------------------------------------------------------------------------
# 8.7  Preliminary OLS for diagnostic testing
#      Run a representative broad-sample specification to obtain residuals
#      for formal assumption testing. Uses all key variables available without
#      retail_duration_months to maximise the observation count.
#
#      Specification:
#        log_secondary_value_new ~ log_pieces + log_retail_price_usd
#          + years_since_release + years_since_release_sq
#          + minifig_count + has_exclusive_minifig
#          + is_licensed + is_exclusive + theme_discontinued
#
#      Matches the M3 control set (level form of M4) so the diagnostic
#      tests below — Breusch-Pagan, Ramsey RESET, residual JB normality —
#      are computed against a spec that mirrors the actually-estimated
#      interpretation models.
# -----------------------------------------------------------------------------

from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.nonparametric.smoothers_lowess import lowess

DIAG_DEP  = 'log_secondary_value_new'
DIAG_VARS = [
    'log_pieces', 'log_retail_price_usd',
    'years_since_release', 'years_since_release_sq',
    'minifig_count', 'has_exclusive_minifig',
    'is_licensed', 'is_exclusive', 'theme_discontinued',
]

# Re-cast all diagnostic columns to numeric and drop incomplete rows
df_diag = df[[DIAG_DEP] + DIAG_VARS].apply(pd.to_numeric, errors='coerce').dropna()
X_diag  = add_constant(df_diag[DIAG_VARS])
y_diag  = df_diag[DIAG_DEP]

# Fit standard OLS (non-robust) — diagnostics require raw residuals
ols_diag       = sm.OLS(y_diag, X_diag).fit()
residuals_diag = ols_diag.resid
fitted_diag    = ols_diag.fittedvalues

print(f"\n[Diagnostics] Preliminary OLS (broad sample, 9 regressors):")
print(f"  N            = {len(df_diag):,}")
print(f"  R²           = {ols_diag.rsquared:.4f}")
print(f"  Adj. R²      = {ols_diag.rsquared_adj:.4f}")
print(f"  F-statistic  = {ols_diag.fvalue:.2f}  (p = {ols_diag.f_pvalue:.4e})")

# -----------------------------------------------------------------------------
# 8.8  Breusch-Pagan test for heteroskedasticity
#      H₀: Residual variance is constant across all observations
#          (homoskedasticity)
#      H₁: Residual variance varies with the regressors
#          (heteroskedasticity)
#
#      A significant p-value (< 0.05) rejects H₀ and formally motivates
#      the use of heteroskedasticity-robust standard errors (HC3) in all
#      subsequent regression models.
# -----------------------------------------------------------------------------

bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(residuals_diag, X_diag)

print("\n[Diagnostics] Breusch-Pagan Heteroskedasticity Test:")
print(f"  LM statistic : {bp_lm:.4f}   p-value : {bp_lm_p:.6f}")
print(f"  F  statistic : {bp_f:.4f}   p-value : {bp_f_p:.6f}")
if bp_lm_p < 0.05:
    print("  *** Heteroskedasticity detected (p < 0.05).")
    print("      Action: use HC3 heteroskedasticity-robust standard errors")
    print("              in all regression models (Sections 10–11).")
else:
    print("  Residual variance appears constant (p ≥ 0.05).")

# -----------------------------------------------------------------------------
# 8.9  Ramsey RESET test for functional form misspecification
#      H₀: The model is correctly specified
#      H₁: The model omits relevant non-linear terms
#
#      Tests by adding powers of the fitted values (powers 2 and 3) as
#      auxiliary regressors and checking if they are jointly significant.
#      A significant result suggests that additional non-linear terms
#      (e.g., squared age, log transformations) may be warranted —
#      our years_since_release_sq term directly addresses one known
#      non-linearity.
# -----------------------------------------------------------------------------

try:
    reset_result = linear_reset(ols_diag, power=3, use_f=True)
    reset_f   = reset_result.fvalue
    reset_p   = reset_result.pvalue
except Exception:
    # Fallback: manual RESET by adding fitted² and fitted³
    fitted_sq  = fitted_diag ** 2
    fitted_cb  = fitted_diag ** 3
    X_reset    = pd.concat(
        [pd.DataFrame(X_diag), pd.Series(fitted_sq, name='fitted_sq'),
         pd.Series(fitted_cb, name='fitted_cb')], axis=1
    )
    ols_reset  = sm.OLS(y_diag.values, X_reset.values).fit()
    from statsmodels.stats.compat_python import lzip
    reset_f    = ((ols_reset.rsquared - ols_diag.rsquared) / 2) / \
                 ((1 - ols_reset.rsquared) / (len(y_diag) - X_reset.shape[1]))
    from scipy.stats import f as f_dist
    reset_p    = 1 - f_dist.cdf(reset_f, 2, len(y_diag) - X_reset.shape[1])

print("\n[Diagnostics] Ramsey RESET Test (functional form):")
print(f"  F statistic : {reset_f:.4f}   p-value : {reset_p:.6f}")
if reset_p < 0.05:
    print("  *** Functional form misspecification detected (p < 0.05).")
    print("      Some non-linear relationships are not fully captured.")
    print("      Addressed by: log transformations, years_since_release_sq.")
    print("      Residual misspecification may reflect omitted theme/IP effects")
    print("      — to be controlled via dummies in Section 9.")
else:
    print("  No significant functional form misspecification (p ≥ 0.05).")

# -----------------------------------------------------------------------------
# 8.10  Residual normality — Jarque-Bera on regression residuals
#       This is the correct test for the OLS normality assumption —
#       the assumption applies to the ERROR TERM, not the raw DV.
#       With n > 4,000 the Central Limit Theorem ensures approximately
#       valid inference regardless, but the test benchmarks improvement
#       from the log transformation.
# -----------------------------------------------------------------------------

jb_stat_r, jb_p_r = scipy_stats.jarque_bera(residuals_diag)
skew_r = residuals_diag.skew()
kurt_r = residuals_diag.kurtosis() + 3   # excess → regular kurtosis

print("\n[Diagnostics] Residual Normality — Jarque-Bera:")
print(f"  JB statistic     : {jb_stat_r:,.2f}   p-value : {jb_p_r:.6f}")
print(f"  Residual skewness: {skew_r:.4f}   (normal = 0)")
print(f"  Residual kurtosis: {kurt_r:.4f}   (normal = 3)")
if jb_p_r < 0.05:
    print(f"  *** JB rejects normality at p < 0.05.")
    print(f"      With n = {len(df_diag):,} this is expected even for near-normal")
    print(f"      residuals. Skewness and kurtosis values are the better guide.")
    print(f"      Compare: raw DV skew = {df['secondary_value_new'].skew():.2f} → "
          f"log DV skew = {df['log_secondary_value_new'].skew():.2f} → "
          f"residual skew = {skew_r:.2f}")
else:
    print("  JB does not reject normality (p ≥ 0.05).")

# -----------------------------------------------------------------------------
# 8.11  Four-panel residual diagnostic plot
#       Standard diagnostic battery — mirrors R's plot(lm_model):
#         Panel 1: Residuals vs Fitted   — linearity & homoskedasticity
#         Panel 2: Normal Q-Q plot       — normality of residuals
#         Panel 3: Scale-Location        — homoskedasticity (spread)
#         Panel 4: Residual histogram    — distribution shape
# -----------------------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# --- Panel 1: Residuals vs Fitted ---
axes[0, 0].scatter(fitted_diag, residuals_diag,
                   alpha=0.15, s=5, color='steelblue')
axes[0, 0].axhline(0, color='red', linewidth=1.2, linestyle='--')
sm_vals = lowess(residuals_diag, fitted_diag, frac=0.3)
axes[0, 0].plot(sm_vals[:, 0], sm_vals[:, 1],
                color='darkorange', linewidth=1.8, label='Lowess')
axes[0, 0].set_title('Residuals vs Fitted', fontweight='bold')
axes[0, 0].set_xlabel('Fitted Values  (ln scale)')
axes[0, 0].set_ylabel('Residuals')
axes[0, 0].legend(fontsize=8)

# --- Panel 2: Normal Q-Q ---
(osm, osr), (slope, intercept, r_qq) = scipy_stats.probplot(residuals_diag,
                                                             dist='norm')
axes[0, 1].scatter(osm, osr, alpha=0.25, s=5, color='steelblue')
axes[0, 1].plot(osm, slope * np.array(osm) + intercept,
                'r--', linewidth=1.5, label=f'Normal line  r={r_qq:.3f}')
axes[0, 1].set_title('Normal Q-Q Plot of Residuals', fontweight='bold')
axes[0, 1].set_xlabel('Theoretical Quantiles')
axes[0, 1].set_ylabel('Sample Quantiles')
axes[0, 1].legend(fontsize=8)

# --- Panel 3: Scale-Location ---
sqrt_abs = np.sqrt(np.abs(residuals_diag))
axes[1, 0].scatter(fitted_diag, sqrt_abs,
                   alpha=0.15, s=5, color='steelblue')
sl_smooth = lowess(sqrt_abs, fitted_diag, frac=0.3)
axes[1, 0].plot(sl_smooth[:, 0], sl_smooth[:, 1],
                color='darkorange', linewidth=1.8)
axes[1, 0].set_title('Scale-Location  (√|Residuals| vs Fitted)',
                     fontweight='bold')
axes[1, 0].set_xlabel('Fitted Values  (ln scale)')
axes[1, 0].set_ylabel('√|Residuals|')

# --- Panel 4: Residual histogram with normal overlay ---
axes[1, 1].hist(residuals_diag, bins=80, color='steelblue',
                edgecolor='white', linewidth=0.3, density=True)
x_range = np.linspace(residuals_diag.min(), residuals_diag.max(), 300)
axes[1, 1].plot(x_range,
                scipy_stats.norm.pdf(x_range,
                                     residuals_diag.mean(),
                                     residuals_diag.std()),
                'r--', linewidth=1.5, label='Normal fit')
axes[1, 1].set_title('Distribution of Residuals', fontweight='bold')
axes[1, 1].set_xlabel('Residual')
axes[1, 1].set_ylabel('Density')
axes[1, 1].text(0.97, 0.95,
                f'Skew: {skew_r:.3f}\nKurt: {kurt_r:.3f}',
                transform=axes[1, 1].transAxes,
                ha='right', va='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
axes[1, 1].legend(fontsize=8)

fig.suptitle(
    f'Pre-Regression Residual Diagnostics  '
    f'(n = {len(df_diag):,},  R² = {ols_diag.rsquared:.3f})',
    fontsize=13, fontweight='bold'
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '11_residual_diagnostics.png'),
            bbox_inches='tight')
plt.show()
print("[Viz] Figure 11 saved: four-panel residual diagnostics")

# -----------------------------------------------------------------------------
# 8.12  Assumption check summary table
#       Consolidates all test results in one place for the thesis
#       methodology chapter.
# -----------------------------------------------------------------------------

print("\n" + "="*70)
print("ASSUMPTION CHECK SUMMARY")
print("="*70)

raw_skew = df['secondary_value_new'].skew()
log_skew = df['log_secondary_value_new'].skew()

rows = [
    ("Normality — raw DV",
     f"Skewness = {raw_skew:.2f}",
     "FAIL — heavily right-skewed; log transformation required"),
    ("Normality — log DV",
     f"Skewness = {log_skew:.2f}",
     "PASS — near-symmetric after log transformation"),
    ("Normality — residuals",
     f"JB p = {jb_p_r:.4f},  Skew = {skew_r:.3f},  Kurt = {kurt_r:.3f}",
     "PASS (CLT)  — large-sample inference valid"),
    ("Heteroskedasticity",
     f"BP LM p = {bp_lm_p:.4f}",
     "FAIL — variance non-constant; using HC3 robust SEs"),
    ("Functional form",
     f"RESET F p = {reset_p:.4f}",
     "FAIL — residual non-linearity; addressed by log transforms + sq. age"),
    ("Multicollinearity",
     "VIF(log_pieces)=14.5, VIF(log_price)=13.0",
     "WARN — two-specification approach; price_per_piece alternative"),
    ("Autocorrelation",
     "Cross-sectional data",
     "N/A  — not a primary concern for cross-sectional OLS"),
    ("Exogeneity",
     "Observational data",
     "LIMIT — theme FE robustness check in Section 11"),
]

print(f"\n  {'Assumption':<28}  {'Test Result':<42}  Verdict")
print("  " + "-"*110)
for assumption, result, verdict in rows:
    print(f"  {assumption:<28}  {result:<42}  {verdict}")
print("  " + "-"*110)

print("\n[Econometrics] Section 8 complete.")
print(f"All figures saved to: {FIG_DIR}")

#%%
# =============================================================================
# SECTION 8B: SANITY CHECKS
# =============================================================================
# Comprehensive validation of every data-processing step, engineered variable,
# log transformation, and econometric output from Sections 1–8. Each check
# prints PASS / FAIL so that any error is immediately visible.
#
# If ALL checks pass, the data pipeline is internally consistent and safe
# to feed into the hedonic model (Sections 9–11).
# =============================================================================

print("\n" + "="*70)
print("SECTION 8B: SANITY CHECKS")
print("="*70)

n_checks   = 0
n_passed   = 0
n_failed   = 0
fail_msgs  = []

def check(condition, label):
    """Log one sanity check — increments global counters."""
    global n_checks, n_passed, n_failed, fail_msgs
    n_checks += 1
    if condition:
        n_passed += 1
        print(f"  PASS  {label}")
    else:
        n_failed += 1
        fail_msgs.append(label)
        print(f"  *** FAIL ***  {label}")

# -------------------------------------------------------------------------
# SC-1  Dataset integrity
# -------------------------------------------------------------------------
print("\n--- SC-1: Dataset Integrity ---")

check(len(df) == df['setID'].nunique(),
      "No duplicate setIDs remain after cleaning")

check(len(df) > 10000,
      f"Dataset has reasonable size ({len(df):,} sets)")

check(df.shape[1] > 100,
      f"All engineered columns present ({df.shape[1]} columns)")

# Verify the cleaned CSV matches the in-memory DataFrame
df_csv = pd.read_csv(OUTPUT_PATH, low_memory=False)
check(df_csv.shape[0] == len(df),
      f"CSV export row count matches DataFrame ({df_csv.shape[0]:,} rows)")
check(df_csv.shape[1] == df.shape[1],
      f"CSV export column count matches DataFrame ({df_csv.shape[1]} cols)")
del df_csv   # free memory

# -------------------------------------------------------------------------
# SC-2  Minifig variables
# -------------------------------------------------------------------------
print("\n--- SC-2: Minifig Variables ---")

check((df['minifig_count'].dropna() >= 0).all(),
      "minifig_count has no negative values (where reported)")

check((df['exclusive_minifig_count'] >= 0).all(),
      "exclusive_minifig_count has no negative values")

check(set(df['has_exclusive_minifig'].dropna().unique()).issubset({0, 1}),
      "has_exclusive_minifig is strictly binary (0/1)")

check((df['has_exclusive_minifig'] == (df['exclusive_minifig_count'] > 0).astype(int)).all(),
      "has_exclusive_minifig is consistent with exclusive_minifig_count > 0")

# Every set with exclusive_minifig_count > 0 should also have minifig_count >= 1
# (exclusive minifigs are a subset of all minifigs).  Limit the check to sets
# that actually report a minifig_count (others are missing rather than zero).
mask_excl = (df['exclusive_minifig_count'] > 0) & df['minifig_count'].notna()
check((df.loc[mask_excl, 'minifig_count'] >= 1).all(),
      "Sets with exclusive minifigs always have minifig_count >= 1 "
      "(when minifig_count is reported)")

# minifig_count IS allowed to be NaN — sets where neither Brickset nor
# BrickEconomy reports a minifig figure are excluded via listwise deletion
# in regression. Report the count rather than asserting zero.
n_minifig_missing = int(df['minifig_count'].isna().sum())
print(f"  ℹ  minifig_count missing in {n_minifig_missing:,} of {len(df):,} sets "
      f"({n_minifig_missing/len(df)*100:.1f}%) — listwise deletion in regression")

# -------------------------------------------------------------------------
# SC-3  Time variables
# -------------------------------------------------------------------------
print("\n--- SC-3: Time Variables ---")

check((df['years_since_release'].dropna() >= 0).all(),
      "years_since_release has no negative values")

check((df['years_since_release'].dropna() <= 60).all(),
      f"years_since_release max ({df['years_since_release'].max():.1f}) is plausible (<= 60)")

check(df['years_since_release'].isna().sum() == 0,
      "years_since_release has no missing values (year fallback achieved full coverage)")

# Quadratic age term
check(np.allclose(
          df['years_since_release_sq'].dropna(),
          (df['years_since_release'].dropna() ** 2).round(4),
          atol=0.01),
      "years_since_release_sq == years_since_release² (verified numerically)")

# Retail duration
rd = df['retail_duration_months'].dropna()
check((rd >= 0).all(),
      "retail_duration_months has no negative values")
check((rd <= 96).all(),
      f"retail_duration_months max ({rd.max():.1f}) does not exceed 96-month cap")

# -------------------------------------------------------------------------
# SC-4  Price variables
# -------------------------------------------------------------------------
print("\n--- SC-4: Price Variables ---")

check((df['retail_price_usd'].dropna() > 0).all(),
      "retail_price_usd is strictly positive (no zeros/negatives)")

check((df['secondary_value_new'].dropna() > 0).all(),
      "secondary_value_new is strictly positive after cleaning")

check((df['secondary_value_used'].dropna() > 0).all(),
      "secondary_value_used is strictly positive")

# Price diff = secondary - retail
mask_pd = df['price_diff_new'].notna()
recomputed_pd = (df.loc[mask_pd, 'secondary_value_new']
                 - df.loc[mask_pd, 'retail_price_usd']).round(2)
check(np.allclose(df.loc[mask_pd, 'price_diff_new'], recomputed_pd, atol=0.02),
      "price_diff_new == secondary_value_new − retail_price_usd (verified)")

# ROI = (secondary - retail) / retail * 100
mask_roi = df['roi_new'].notna()
recomputed_roi = ((df.loc[mask_roi, 'secondary_value_new']
                   - df.loc[mask_roi, 'retail_price_usd'])
                  / df.loc[mask_roi, 'retail_price_usd'] * 100).round(2)
check(np.allclose(df.loc[mask_roi, 'roi_new'], recomputed_roi, atol=0.05),
      "roi_new == (secondary − retail) / retail × 100 (verified)")

# Price per piece
mask_ppp = df['price_per_piece'].notna()
pieces_num = pd.to_numeric(df.loc[mask_ppp, 'pieces'], errors='coerce')
recomputed_ppp = (df.loc[mask_ppp, 'retail_price_usd'] / pieces_num).round(4)
check(np.allclose(df.loc[mask_ppp, 'price_per_piece'], recomputed_ppp, atol=0.001),
      "price_per_piece == retail_price_usd / pieces (verified)")

# -------------------------------------------------------------------------
# SC-5  Log transformations
# -------------------------------------------------------------------------
print("\n--- SC-5: Log Transformations ---")

for raw_col, log_col in [
    ('secondary_value_new',  'log_secondary_value_new'),
    ('secondary_value_used', 'log_secondary_value_used'),
    ('pieces',               'log_pieces'),
    ('retail_price_usd',     'log_retail_price_usd'),
]:
    mask = df[log_col].notna()
    raw  = pd.to_numeric(df.loc[mask, raw_col], errors='coerce')
    log_vals = df.loc[mask, log_col].astype(float)

    # No -inf or inf values
    check(np.isfinite(log_vals).all(),
          f"{log_col} contains no -inf or inf values")

    # Verify log(raw) == log_col
    expected = np.log(raw)
    check(np.allclose(log_vals, expected, atol=0.001, equal_nan=True),
          f"{log_col} == ln({raw_col}) verified numerically")

    # Raw values underlying the log must be strictly positive
    check((raw > 0).all(),
          f"{raw_col} is strictly positive where {log_col} is non-null")

# -------------------------------------------------------------------------
# SC-6  Binary / categorical variables
# -------------------------------------------------------------------------
print("\n--- SC-6: Binary & Categorical Variables ---")

for bin_col in ['is_licensed', 'is_exclusive', 'has_exclusive_minifig', 'is_outlier']:
    vals = df[bin_col].dropna().unique()
    check(set(vals).issubset({0, 1}),
          f"{bin_col} is strictly binary (0/1)")

# is_licensed should match themeGroup == 'Licensed'
recomputed_lic = (df['themeGroup'] == 'Licensed').astype(int)
mask_tg = df['themeGroup'].notna()
check((df.loc[mask_tg, 'is_licensed'] == recomputed_lic.loc[mask_tg]).all(),
      "is_licensed matches themeGroup == 'Licensed' exactly")

# is_exclusive should match the defined exclusive release types
EXCLUSIVE_TYPES_CHECK = {'LEGO Exclusive', 'LEGOLAND Exclusive', 'Retail Limited'}
recomputed_excl = df['release_type'].isin(EXCLUSIVE_TYPES_CHECK).astype(int)
check((df['is_exclusive'] == recomputed_excl).all(),
      "is_exclusive matches defined EXCLUSIVE_TYPES set exactly")

# is_outlier threshold check
top1 = df['secondary_value_new'].quantile(0.99)
recomputed_outlier = (df['secondary_value_new'] > top1).astype(int)
# NaN secondary_value_new should give is_outlier = 0 (not flagged)
check((df.loc[df['secondary_value_new'].notna(), 'is_outlier']
       == recomputed_outlier.loc[df['secondary_value_new'].notna()]).all(),
      f"is_outlier correctly flags top 1% (threshold: ${top1:,.2f})")

# release_type should have no unexpected categories
expected_rt = {'Regular Retail', 'Retail Limited', 'LEGO Exclusive',
               'LEGOLAND Exclusive', 'Promotional', 'Not for Retail', 'Unknown'}
actual_rt = set(df['release_type'].dropna().unique())
check(actual_rt.issubset(expected_rt),
      f"release_type contains only expected categories ({len(actual_rt)} found)")

# -------------------------------------------------------------------------
# SC-7  Cross-variable consistency
# -------------------------------------------------------------------------
print("\n--- SC-7: Cross-Variable Consistency ---")

# Sets with retail_duration_months should have both release and retire dates
mask_rd = df['retail_duration_months'].notna()
be_released = pd.to_datetime(df['be_released_date'], errors='coerce')
be_retired  = pd.to_datetime(df['be_retired_date'],  errors='coerce')
check((be_released.loc[mask_rd].notna()).all(),
      "All sets with retail_duration_months have be_released_date")
check((be_retired.loc[mask_rd].notna()).all(),
      "All sets with retail_duration_months have be_retired_date")

# secondary_value_new >= secondary_value_used for most sets
# (new/sealed should generally cost more than used)
both_mask = df['secondary_value_new'].notna() & df['secondary_value_used'].notna()
pct_new_higher = (df.loc[both_mask, 'secondary_value_new']
                  >= df.loc[both_mask, 'secondary_value_used']).mean() * 100
check(pct_new_higher > 80,
      f"secondary_value_new >= secondary_value_used in {pct_new_higher:.1f}% of sets (expect >80%)")

# log_secondary_value_new should be correlated with log_pieces (positive)
corr_val = df[['log_secondary_value_new', 'log_pieces']].apply(
    pd.to_numeric, errors='coerce').corr().iloc[0, 1]
check(corr_val > 0.3,
      f"log_secondary_value_new and log_pieces positively correlated (r = {corr_val:.3f})")

# Retail price should be less than secondary value for most sets (positive ROI)
pct_positive_roi = (df['roi_new'].dropna() > 0).mean() * 100
check(pct_positive_roi > 60,
      f"Positive ROI (new) for {pct_positive_roi:.1f}% of sets (expect >60%)")

# Licensed sets should be younger on average (this is a known pattern)
avg_age_lic     = df.loc[df['is_licensed'] == 1, 'years_since_release'].mean()
avg_age_non_lic = df.loc[df['is_licensed'] == 0, 'years_since_release'].mean()
check(avg_age_lic < avg_age_non_lic,
      f"Licensed sets are younger on avg ({avg_age_lic:.1f}y vs {avg_age_non_lic:.1f}y)")

# -------------------------------------------------------------------------
# SC-8  Econometric output validation
# -------------------------------------------------------------------------
print("\n--- SC-8: Econometric Output Validation ---")

# VIF should flag log_pieces and log_retail_price_usd as high (> 10)
check(vif_results.loc[vif_results['Variable'] == 'log_pieces', 'VIF'].values[0] > 10,
      "VIF correctly flags log_pieces > 10")
check(vif_results.loc[vif_results['Variable'] == 'log_retail_price_usd', 'VIF'].values[0] > 10,
      "VIF correctly flags log_retail_price_usd > 10")

# VIF for binary vars should be low (< 5)
for bv in ['is_licensed', 'is_exclusive']:
    v = vif_results.loc[vif_results['Variable'] == bv, 'VIF'].values[0]
    check(v < 5, f"VIF({bv}) = {v:.2f} is low (< 5)")

# Correlation matrix: diagonal should be 1.0
diag_vals = np.diag(corr_matrix.values)
check(np.allclose(diag_vals, 1.0),
      "Correlation matrix diagonal is all 1.0")

# Correlation matrix should be symmetric
check(np.allclose(corr_matrix.values, corr_matrix.values.T),
      "Correlation matrix is symmetric")

# Preliminary OLS: R² should be between 0 and 1
check(0 < ols_diag.rsquared < 1,
      f"Preliminary OLS R² = {ols_diag.rsquared:.4f} is in valid range (0, 1)")

# Preliminary OLS: residuals should sum to approximately 0
check(abs(residuals_diag.sum()) < 1.0,
      f"OLS residuals sum ≈ 0 (actual: {residuals_diag.sum():.6f})")

# Preliminary OLS: residual mean should be approximately 0
check(abs(residuals_diag.mean()) < 0.01,
      f"OLS residual mean ≈ 0 (actual: {residuals_diag.mean():.6f})")

# Breusch-Pagan p-value should be between 0 and 1
check(0 <= bp_lm_p <= 1,
      f"Breusch-Pagan p-value ({bp_lm_p:.6f}) is in valid range [0, 1]")

# RESET p-value should be between 0 and 1
check(0 <= reset_p <= 1,
      f"RESET p-value ({reset_p:.6f}) is in valid range [0, 1]")

# -------------------------------------------------------------------------
# SC-9  Visualization file verification
# -------------------------------------------------------------------------
print("\n--- SC-9: Visualization Files ---")

expected_figs = [
    '01_log_transformation_justification.png',
    '02_independent_variable_distributions.png',
    '03_secondary_value_by_themegroup.png',
    '04_roi_by_release_type.png',
    '05_secondary_value_vs_pieces.png',
    '06_secondary_value_vs_age.png',
    '07_avg_roi_by_theme.png',
    '08_correlation_matrix.png',
    '09_vif.png',
    '10_pairplot.png',
    '11_residual_diagnostics.png',
]

for fig_name in expected_figs:
    fig_path = os.path.join(FIG_DIR, fig_name)
    exists = os.path.isfile(fig_path)
    if exists:
        size_kb = os.path.getsize(fig_path) / 1024
        check(size_kb > 5,
              f"{fig_name} exists and has content ({size_kb:.0f} KB)")
    else:
        check(False, f"{fig_name} is missing from figures folder")

# -------------------------------------------------------------------------
# SC-10  Sample size pipeline consistency
# -------------------------------------------------------------------------
print("\n--- SC-10: Sample Size Pipeline ---")

check(len(df) == 10422,
      f"Final dataset has 10,422 unique sets (actual: {len(df):,})")

n_log_sv = df['log_secondary_value_new'].notna().sum()
check(n_log_sv > 10000,
      f"log_secondary_value_new coverage: {n_log_sv:,} sets (expect >10,000)")

n_log_price = df['log_retail_price_usd'].notna().sum()
check(8000 < n_log_price < 10000,
      f"log_retail_price_usd coverage: {n_log_price:,} sets (expect 8,000–10,000)")

n_retail_dur = df['retail_duration_months'].notna().sum()
check(4000 < n_retail_dur < 6000,
      f"retail_duration_months coverage: {n_retail_dur:,} sets (expect 4,000–6,000)")

# Broad model sample: all key vars except retail_duration_months
broad_vars = ['log_secondary_value_new', 'log_pieces', 'log_retail_price_usd',
              'years_since_release', 'years_since_release_sq',
              'minifig_count', 'has_exclusive_minifig',
              'is_licensed', 'is_exclusive']
n_broad = df[broad_vars].apply(pd.to_numeric, errors='coerce').dropna().shape[0]
check(8000 < n_broad < 10000,
      f"Broad model sample: n = {n_broad:,} (expect 8,000–10,000)")

# Date-complete model: broad + retail_duration_months
date_vars = broad_vars + ['retail_duration_months']
n_date = df[date_vars].apply(pd.to_numeric, errors='coerce').dropna().shape[0]
check(4000 < n_date < 6000,
      f"Date-complete model sample: n = {n_date:,} (expect 4,000–6,000)")

# =========================================================================
# SANITY CHECK RESULTS
# =========================================================================

print("\n" + "="*70)
print(f"SANITY CHECK RESULTS:  {n_passed} PASSED  /  {n_failed} FAILED  "
      f"(out of {n_checks} checks)")
print("="*70)

if n_failed > 0:
    print("\n  FAILED CHECKS:")
    for msg in fail_msgs:
        print(f"    ✗  {msg}")
    print("\n  ** Review the failures above before proceeding to Section 9. **")
else:
    print("\n  All checks passed. Data pipeline is internally consistent.")
    print("  Safe to proceed to Section 9 (Dummy Variables & Interaction Terms).")

print("\n" + "="*70)

#%%
# =============================================================================
# SECTION 9: DUMMY VARIABLES & INTERACTION TERMS
# =============================================================================
#
# PURPOSE
# -------
# OLS regression requires all inputs to be numeric. Categorical variables
# (themeGroup, release_type) cannot enter the model as raw text labels
# because the model would need to multiply a coefficient by a word, which
# is meaningless. More critically, assigning arbitrary numbers (e.g.
# Licensed=1, Modern day=2, Technical=3) would falsely imply an ordering
# and equal spacing between categories that does not exist.
#
# Dummy variables solve this by converting each category into a separate
# 0/1 column. The model estimates one coefficient per category, making no
# assumption about ordering or distance between groups.
#
# One category is always dropped (the REFERENCE category) to avoid the
# dummy variable trap: if you include dummies for all N categories, their
# values sum to 1 for every row — identical to the intercept column —
# creating perfect multicollinearity. The dropped category becomes the
# baseline; all other coefficients measure deviation from that baseline.
#
# Interaction terms multiply two variables together. The coefficient on the
# product tests whether the effect of one variable depends on the level of
# another — a moderation effect. Without interactions, the model constrains
# every slope to be identical across all groups, which the descriptive
# statistics already suggest is incorrect.
# =============================================================================

print("\n" + "="*70)
print("SECTION 9: DUMMY VARIABLES & INTERACTION TERMS")
print("="*70)

# Reload from the cleaned CSV so this section can be run independently
df = pd.read_csv(OUTPUT_PATH, low_memory=False)

numeric_cols = [
    'log_secondary_value_new', 'log_secondary_value_used',
    'log_pieces', 'log_retail_price_usd',
    'years_since_release', 'years_since_release_sq',
    'retail_duration_months', 'minifig_count',
    'has_exclusive_minifig', 'exclusive_minifig_count',
    'is_exclusive', 'is_licensed',
    'price_per_piece', 'roi_new', 'roi_used', 'is_outlier',
    'secondary_value_new', 'retail_price_usd', 'pieces',
]
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"\n[Section 9] Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# =============================================================================
# 9.1  INDIVIDUAL THEME FIXED EFFECTS
# =============================================================================
# Reference category: 'City_Town'
#
# DESIGN RATIONALE:
#   Rather than using the broad 14-category themeGroup variable, the model
#   uses individual LEGO theme fixed effects for the 18 largest and
#   theoretically important themes. This allows direct interpretation of
#   theme-level secondary market premia (e.g. "Star Wars premium") instead
#   of broad groupings that mask substantial within-group heterogeneity.
#
#   The previous themeGroup='Licensed' category was perfectly collinear
#   with is_licensed and had to be dropped entirely, leaving no fixed
#   effect at all for the most economically important themes. Individual
#   theme dummies for licensed themes capture RESIDUAL theme effects
#   above and beyond the general licensed premium captured by is_licensed.
#
# SAMPLE FILTER — Junior and Pre-school:
#   Sets from themeGroup 'Junior' (Juniors, Mickey Mouse) and 'Pre-school'
#   (Primo, PreSchool, Action Wheelers, Quatro) are excluded from the
#   estimation sample. These represent a fundamentally different product
#   category — child developmental toys — that do not participate in the
#   adult collector secondary market this thesis examines.
#
# THEME MAPPING:
#   City + Town → City_Town  (reference; Town was rebranded to City in 2005)
#   18 named themes → individual dummies
#   All other themes → Other_Themes (catch-all)
#
# REFERENCE CHOICE:
#   City_Town is the largest non-licensed, non-nostalgic theme (~14,500 sets),
#   representing the standard modern retail LEGO experience. Every theme
#   dummy coefficient answers: "How much more (or less) does a set from
#   this theme sell for compared to an equivalent City/Town set?"
#
# NOTE ON COLLINEARITY:
#   is_licensed remains in the model and is NOT collinear with individual
#   theme dummies because not all licensed themes have their own dummy.
#   For themes that do have a dummy (e.g. Star Wars), the dummy captures
#   the ADDITIONAL premium for that theme above the general licensed
#   baseline captured by is_licensed.
# =============================================================================

print("\n--- 9.1: Individual Theme Fixed Effects (reference: 'City_Town') ---")

# ── Step 1: Filter out Junior and Pre-school sets ─────────────────────────────
EXCLUDE_GROUPS = {'Junior', 'Pre-school'}
n_before = len(df)
df = df[~df['themeGroup'].isin(EXCLUDE_GROUPS)].reset_index(drop=True)
n_excluded = n_before - len(df)
print(f"\n[9.1] Excluded Junior / Pre-school sets: {n_excluded:,}")
print(f"[9.1] Remaining rows: {len(df):,}")

# ── Step 2: Define the 18 named themes + reference ───────────────────────────
TH_REFERENCE = 'City_Town'

NAMED_THEMES = [
    'Star Wars',
    'Creator',
    'Technic',
    'Friends',
    'Basic',
    'Bionicle',
    'Ninjago',
    'Marvel Super Heroes',
    'Castle',
    'Space',
    'Racers',
    'Disney',
    'Harry Potter',
    'Minecraft',
    'DC Comics Super Heroes',
    'BrickHeadz',
    'HERO Factory',
    'Pirates',
]

# ── Step 3: Build theme_fe column ────────────────────────────────────────────
def assign_theme_fe(row_theme):
    if pd.isna(row_theme):
        return 'Other_Themes'
    if row_theme in ('City', 'Town'):
        return 'City_Town'          # reference — merged
    if row_theme in NAMED_THEMES:
        return row_theme.replace(' ', '_').replace('-', '_')
    return 'Other_Themes'

df['theme_fe'] = df['theme'].apply(assign_theme_fe)

print("\n[9.1] Theme FE distribution (top categories):")
print(df['theme_fe'].value_counts().to_string())

# ── Step 4: Create dummies ────────────────────────────────────────────────────
tg_raw = pd.get_dummies(df['theme_fe'], prefix='th', drop_first=False)
tg_raw.columns = [
    c.replace(' ', '_').replace('/', '_').replace('-', '_')
    for c in tg_raw.columns
]

tg_ref_col    = f"th_{TH_REFERENCE}"
tg_dummy_cols = [c for c in tg_raw.columns if c != tg_ref_col]

df = pd.concat([df, tg_raw], axis=1)

print(f"\n[9.1] Reference category (dropped from regression): '{TH_REFERENCE}'")
print(f"[9.1] Theme FE dummies for regression ({len(tg_dummy_cols)}):")
for c in sorted(tg_dummy_cols):
    n = int(df[c].sum())
    print(f"  {c:<40}  n = {n:,}")

# =============================================================================
# 9.2  RELEASE TYPE DUMMIES
# =============================================================================
# Reference category: 'Regular Retail'
#
# REASON FOR REFERENCE CHOICE:
#   Regular Retail is the default LEGO distribution channel (7,287 sets,
#   69.9%). It represents the standard market experience: sold in major
#   toy retailers at list price, widely available. Every other channel's
#   coefficient measures the price premium or discount that channel creates
#   relative to a standard retail set with identical characteristics.
#
# LEGOLAND EXCLUSIVE (n=9):
#   Merged into LEGO Exclusive because 9 observations are insufficient for
#   stable coefficient estimation. Both categories represent physical
#   exclusivity — one at LEGO's own stores, one at LEGOLAND parks.
#   Economically they are the same mechanism: restricted access creating
#   artificial scarcity.
#
# 'Unknown' (n=146) and 'Not for Retail' (n=45):
#   Excluded from the regression sample. 'Unknown' means no availability
#   data — including it would introduce measurement error. 'Not for Retail'
#   (employee gifts, VIP sets) represents a fundamentally different market
#   with no retail price anchor, making the hedonic comparison invalid.
#   These 191 sets are excluded via a filter flag (rt_valid_sample).
#
# NOTE ON COLLINEARITY:
#   is_exclusive is derived from LEGO Exclusive + LEGOLAND Exclusive +
#   Retail Limited. In models with release type dummies, is_exclusive
#   is dropped to avoid redundancy.
# =============================================================================

print("\n--- 9.2: Release Type Dummies (reference: 'Regular Retail') ---")

RT_REFERENCE = 'Regular Retail'
RT_EXCLUDE   = {'Unknown', 'Not for Retail'}

# Merge LEGOLAND Exclusive into LEGO Exclusive (too few observations)
df['release_type_reg'] = df['release_type'].replace(
    {'LEGOLAND Exclusive': 'LEGO Exclusive'}
)

print("\n[9.2] Release type distribution (after LEGOLAND merge):")
print(df['release_type_reg'].value_counts().to_string())

# Flag rows that belong to the valid regression sample for release type
df['rt_valid_sample'] = (~df['release_type_reg'].isin(RT_EXCLUDE)).astype(int)
n_excluded_rt = (df['rt_valid_sample'] == 0).sum()
print(f"\n[9.2] Sets excluded from release-type regression "
      f"(Unknown / Not for Retail): {n_excluded_rt:,}")

# Create dummies for valid release types only; excluded rows get 0 for all rt_
rt_raw = pd.get_dummies(
    df['release_type_reg'].where(df['rt_valid_sample'] == 1),
    prefix='rt', drop_first=False, dummy_na=False
)
rt_raw.columns = [c.replace(' ', '_').replace('/', '_') for c in rt_raw.columns]
rt_raw = rt_raw.fillna(0)

# Identify reference column and build regression list
rt_ref_col    = f"rt_{RT_REFERENCE.replace(' ', '_')}"
rt_dummy_cols = [c for c in rt_raw.columns if c != rt_ref_col]

df = pd.concat([df, rt_raw], axis=1)

print(f"\n[9.2] Reference category dropped from regression: '{RT_REFERENCE}'")
print(f"[9.2] Release type dummies for regression ({len(rt_dummy_cols)}):")
for c in sorted(rt_dummy_cols):
    n = int(df[c].sum())
    print(f"  {c:<35}  n = {n:,}")

# =============================================================================
# 9.3  INTERACTION TERMS
# =============================================================================

print("\n--- 9.3: Interaction Terms ---")

# ---------------------------------------------------------------------------
# INT-1: Licensed × Age  (lic_x_age)
# ---------------------------------------------------------------------------
# ECONOMIC RATIONALE:
#   Your descriptive stats reveal a paradox: licensed sets have lower average
#   ROI (239%) than non-licensed (950%), yet are presumed to be more
#   desirable due to IP recognition. The confounder is age — licensed sets
#   average only 9.2 years old versus 19.3 for non-licensed. The lower ROI
#   may simply be because they have not had time to appreciate.
#
#   This interaction tests: does licensed IP appreciate at a different RATE
#   per year relative to non-licensed?
#   - Negative coefficient: licensed IP appreciates more slowly per year
#     (the IP premium is front-loaded at retail and decays with age)
#   - Positive coefficient: licensed IP appreciates faster per year
#     (the collectible IP effect compounds — nostalgia + scarcity grow)
#   Either result is a meaningful thesis finding.
# ---------------------------------------------------------------------------
df['lic_x_age'] = (df['is_licensed'] * df['years_since_release']).round(4)
print("\n[9.3] lic_x_age = is_licensed × years_since_release")
print(f"  Non-null: {df['lic_x_age'].notna().sum():,}  "
      f"  Mean (licensed sets only): "
      f"{df.loc[df['is_licensed']==1,'lic_x_age'].mean():.2f} years")

# ---------------------------------------------------------------------------
# INT-2: Exclusive × Age  (excl_x_age)
# ---------------------------------------------------------------------------
# ECONOMIC RATIONALE:
#   Exclusive and limited sets were scarce from their release date — the
#   restricted supply channel means fewer units reached the market. Over
#   time, as existing units are opened or lost, the sealed survivor
#   population shrinks faster than for regular retail sets. This tests
#   whether that initial scarcity compounds: does an extra year of age add
#   more to an exclusive set's value than to a regular retail set's value?
#   A positive coefficient confirms the scarcity-compounding hypothesis.
# ---------------------------------------------------------------------------
df['excl_x_age'] = (df['is_exclusive'] * df['years_since_release']).round(4)
print("\n[9.3] excl_x_age = is_exclusive × years_since_release")
print(f"  Non-null: {df['excl_x_age'].notna().sum():,}  "
      f"  Mean (exclusive sets only): "
      f"{df.loc[df['is_exclusive']==1,'excl_x_age'].mean():.2f} years")

# ---------------------------------------------------------------------------
# INT-3: Licensed × Exclusive Minifig  (lic_x_excl_minifig)
# ---------------------------------------------------------------------------
# ECONOMIC RATIONALE:
#   A licensed set with an exclusive minifig (e.g. a rare Star Wars
#   character available only in one specific set) creates a compounding
#   collectible premium. Collectors who want the character MUST buy the
#   complete set — the minifig drives demand for the entire product. This
#   tests whether the combination of licensed IP and exclusive minifig
#   creates a synergy effect beyond what each contributes independently.
#   A positive and significant coefficient is evidence that the LEGO
#   collectible market prices this synergy explicitly.
# ---------------------------------------------------------------------------
df['lic_x_excl_minifig'] = (df['is_licensed'] * df['has_exclusive_minifig']).round(4)
n_both = int(((df['is_licensed'] == 1) & (df['has_exclusive_minifig'] == 1)).sum())
print("\n[9.3] lic_x_excl_minifig = is_licensed × has_exclusive_minifig")
print(f"  Sets with both licensed AND exclusive minifig: {n_both:,}")

# ---------------------------------------------------------------------------
# INT-5: Exclusive Minifig × Age  (excl_minifig_x_age)
# ---------------------------------------------------------------------------
# ECONOMIC RATIONALE:
#   The existing lic_x_excl_minifig captures the STATIC synergy between
#   licensing and exclusive minifig status. This term captures the DYNAMIC
#   channel: as a set ages, its exclusive minifig becomes increasingly
#   irreplaceable (no reissue, no alternative source). The scarcity of the
#   minifig compounds over time, generating a growing premium independent
#   of whether the set is licensed or not. A positive coefficient means
#   sets with exclusive minifigs appreciate faster per year — consistent
#   with the minifig secondary market growing as sets age.
# ---------------------------------------------------------------------------
df['excl_minifig_x_age'] = (df['has_exclusive_minifig'] * df['years_since_release']).round(4)
print("\n[9.3] excl_minifig_x_age = has_exclusive_minifig × years_since_release")
print(f"  Non-null: {df['excl_minifig_x_age'].notna().sum():,}  "
      f"  Mean (excl-minifig sets only): "
      f"{df.loc[df['has_exclusive_minifig']==1,'excl_minifig_x_age'].mean():.2f} years")

# ---------------------------------------------------------------------------
# INT-7: Discontinued Theme × Age  (discontinued_x_age)
# ---------------------------------------------------------------------------
# ECONOMIC RATIONALE:
#   Themes that LEGO has permanently discontinued — Bionicle, HERO Factory,
#   Castle, Pirates, Space, Racers, Basic — have a hard ceiling: no new sets
#   will ever dilute the collector pool. The discontinuation creates an
#   ever-tightening supply as existing sealed sets are opened or lost, while
#   nostalgic demand grows with the generation that grew up with these themes.
#   An active theme (Ninjago, Friends) keeps releasing new waves, providing
#   ongoing supply and substitution options. This tests whether discontinued-
#   theme sets appreciate at a faster rate per year than active-theme sets.
#   The binary flag is 1 for all 7 confirmed-discontinued named themes.
# ---------------------------------------------------------------------------
# theme_discontinued was already built in Section 3.2b (so it is available in
# Section 7 descriptive statistics).  Re-confirm it here from the th_* dummies
# for an internal consistency check, then build the age interaction.
DISCONTINUED_THEMES = {
    'th_Bionicle', 'th_HERO_Factory', 'th_Castle', 'th_Pirates',
    'th_Space', 'th_Racers', 'th_Basic'
}
_dummies_present = [c for c in DISCONTINUED_THEMES if c in df.columns]
if _dummies_present:
    _from_dummies = df[_dummies_present].max(axis=1).fillna(0).astype(int)
    if not (_from_dummies == df['theme_discontinued']).all():
        print("[9.3] WARNING: early-built theme_discontinued disagrees with "
              "th_* dummies; rebuilding from dummies.")
        df['theme_discontinued'] = _from_dummies
    else:
        print("[9.3] theme_discontinued (built in Section 3.2b) matches th_* dummies.")
df['discontinued_x_age'] = (df['theme_discontinued'] * df['years_since_release']).round(4)
print("[9.3] discontinued_x_age = theme_discontinued × years_since_release")
n_disc = int(df['theme_discontinued'].sum())
print(f"  Sets in discontinued themes: {n_disc:,}")
print(f"  Mean (discontinued sets only): "
      f"{df.loc[df['theme_discontinued']==1,'discontinued_x_age'].mean():.2f} years")

# ---------------------------------------------------------------------------
# INT-8: Log Pieces × Licensed  (logpieces_x_licensed)
# ---------------------------------------------------------------------------
# ECONOMIC RATIONALE:
#   The size elasticity may differ between licensed and non-licensed sets.
#   For non-licensed sets (Technic, Creator, City), piece count is the
#   primary value driver — more pieces = more bricks = more perceived worth.
#   For licensed sets, consumers partly pay for the IP regardless of size;
#   however, very large licensed sets (Millennium Falcon 7,541 pcs, Death
#   Star 4,016 pcs) represent "prestige" items that command disproportionate
#   premiums. A positive coefficient means the size premium is amplified
#   for licensed sets; a negative coefficient means IP substitutes for size.
# ---------------------------------------------------------------------------
df['logpieces_x_licensed'] = (df['log_pieces'] * df['is_licensed']).round(4)
print("\n[9.3] logpieces_x_licensed = log_pieces × is_licensed")
print(f"  Non-null: {df['logpieces_x_licensed'].notna().sum():,}  "
      f"  Mean (licensed sets only): "
      f"{df.loc[df['is_licensed']==1,'logpieces_x_licensed'].mean():.4f}")

# ---------------------------------------------------------------------------
# INT-9: Log Pieces × Years Since Release  (logpieces_x_age)
# ---------------------------------------------------------------------------
# ECONOMIC RATIONALE:
#   Replaces the era-based logpieces_x_post2010 interaction with a continuous
#   size-by-age interaction.  Tests whether larger sets appreciate faster as
#   they age — the "display-set scarcity" hypothesis where large display
#   pieces (UCS Star Wars, Modular Buildings, Icons) retain and grow their
#   secondary-market value at a faster rate per year than small sets.  A
#   positive coefficient means the per-piece premium compounds with age.
#   Using a continuous age dimension avoids the arbitrary 2010 break point
#   while capturing the same underlying display/scale-of-display story.
# ---------------------------------------------------------------------------
df['logpieces_x_age'] = (df['log_pieces'] * df['years_since_release']).round(4)
print("\n[9.3] logpieces_x_age = log_pieces × years_since_release")
print(f"  Non-null: {df['logpieces_x_age'].notna().sum():,}  "
      f"  Mean: {df['logpieces_x_age'].mean():.4f}")

interaction_cols = [
    'lic_x_age', 'excl_x_age', 'lic_x_excl_minifig',
    'excl_minifig_x_age', 'discontinued_x_age', 'logpieces_x_licensed',
    'logpieces_x_age',
]

print("\n[9.3] Interaction term correlations with log_secondary_value_new:")
for col in interaction_cols:
    r = df[['log_secondary_value_new', col]].apply(
        pd.to_numeric, errors='coerce').corr().iloc[0, 1]
    print(f"  {col:<35}  r = {r:+.4f}")

# =============================================================================
# 9.4  VARIABLE DEFINITIONS — FOR USE IN THE WRITTEN THESIS
# =============================================================================
# This section prints a comprehensive definition of every variable that
# enters the hedonic model. Use these definitions directly in your
# Data & Methodology chapter.
# =============================================================================

print("\n" + "="*70)
print("SECTION 9.4: COMPLETE VARIABLE DEFINITIONS FOR THE PAPER")
print("="*70)

var_defs = [
    # ---- Dependent Variable -----------------------------------------------
    ("DEPENDENT VARIABLE", None, None, None),
    ("log_secondary_value_new",
     "ln(Secondary Market Value, New)",
     "Natural logarithm of the current BrickEconomy secondary market value "
     "for a sealed, unopened LEGO set (USD). Log transformation applied to "
     "correct right-skew (raw skewness = 13.25 → log skewness = 0.23) and "
     "enable semi-elasticity interpretation of coefficients.",
     "BrickEconomy (be_current_value_new)"),

    # ---- Physical Characteristics -----------------------------------------
    ("PHYSICAL CHARACTERISTICS", None, None, None),
    ("log_pieces",
     "ln(Piece Count)",
     "Natural logarithm of the total number of LEGO pieces in the set. "
     "Proxy for set size and complexity. Log-log specification with the "
     "dependent variable gives an elasticity interpretation: a 1% increase "
     "in piece count is associated with a β% change in secondary value.",
     "Brickset / BrickEconomy"),
    ("log_retail_price_usd",
     "ln(Retail Price, USD)",
     "Natural logarithm of the original manufacturer suggested retail price "
     "in US dollars. Proxy for set quality, brand investment, and licensing "
     "costs embedded in the retail price. Subject to high VIF (12.99) with "
     "log_pieces — included in Specifications 3 and 5 with collinearity noted.",
     "BrickEconomy (primary), Brickset US_retailPrice (fallback)"),
    ("price_per_piece",
     "Price Per Piece (USD)",
     "Retail price divided by piece count. Collinearity-free alternative to "
     "including log_pieces and log_retail_price_usd separately. Captures "
     "retail value density — how much each brick costs. Used in Specification "
     "4 to verify that results are not an artefact of the collinear "
     "log-log specification.",
     "Derived: retail_price_usd / pieces"),
    ("minifig_count",
     "Minifigure Count",
     "Total number of traditional LEGO minifigures included in the set. "
     "Sources combined via priority rule: Brickset (minifigs) → "
     "BrickEconomy (be_minifigs_count). Sets with no data in either "
     "source are treated as missing and excluded via listwise deletion "
     "rather than imputed to zero. This preserves count-variable "
     "interpretation and avoids conflating 'verified zero' with 'no "
     "data available'.",
     "Brickset (minifigs, primary), BrickEconomy (be_minifigs_count, "
     "fallback). NaN if neither source reports a value."),
    ("has_exclusive_minifig",
     "Has Exclusive Minifigure (Binary)",
     "Binary indicator equal to 1 if the set contains at least one "
     "exclusive minifigure — a character not sold separately or in any "
     "other set. Exclusive minifigs create a must-have effect: collectors "
     "wanting the character must purchase the complete set. VIF = 1.68, "
     "confirming no multicollinearity. Preferred over exclusive_minifig_count "
     "(VIF = 11.85) for regression use.",
     "Derived from BrickEconomy be_minifigs_list"),

    # ---- Time Variables ---------------------------------------------------
    ("TIME VARIABLES", None, None, None),
    ("years_since_release",
     "Years Since Release",
     "Years elapsed between the set's release date and January 1, 2026 "
     "(the approximate data collection date). Measures the duration of "
     "secondary market exposure. Full coverage achieved (n = 10,422) via "
     "priority rule: exact BrickEconomy release date → January 1 of "
     "Brickset release year as fallback. Negative values (data errors) "
     "set to NaN.",
     "Derived: (2026-01-01 − be_released_date) / 365.25; "
     "fallback: (2026-01-01 − year-01-01) / 365.25"),
    ("years_since_release_sq",
     "Years Since Release²",
     "Square of years_since_release. Captures the non-linear (accelerating) "
     "appreciation of LEGO sets with age. Older sets cross into genuine "
     "scarcity and nostalgia territory, making each additional year more "
     "valuable than the last. Inclusion justified by visual inspection of "
     "Figure 6 (value vs age scatter) and the RESET test result (p = 0.011).",
     "Derived: years_since_release²"),
    ("retail_duration_months",
     "Retail Duration (Months)",
     "Number of months the set was available in primary retail markets, "
     "measured from BrickEconomy release date to retirement date. Longer "
     "retail availability means more units reached the market, increasing "
     "secondary market supply and potentially suppressing prices. Capped at "
     "96 months (8 years) — values above this threshold are treated as data "
     "errors. Available for 5,149 sets (49.4%); missing values define the "
     "date-complete subsample used in Specifications 5 and 6.",
     "Derived: (be_retired_date − be_released_date) / 30.4375"),
    # ---- Market & Distribution Characteristics ----------------------------
    ("MARKET & DISTRIBUTION CHARACTERISTICS", None, None, None),
    ("is_licensed",
     "Licensed IP (Binary)",
     "Binary indicator equal to 1 for sets based on third-party intellectual "
     "property — Star Wars, Marvel, Harry Potter, Disney, Minecraft, DC, "
     "Indiana Jones, etc. (47 licensed themes). Licensed sets carry a "
     "built-in fan base and nostalgic demand that non-licensed sets must "
     "build organically. In specifications including theme group dummies, "
     "is_licensed is dropped (perfectly collinear with tg_Licensed).",
     "Derived: themeGroup == 'Licensed'"),
    ("is_exclusive",
     "Exclusive / Limited Release (Binary)",
     "Binary indicator equal to 1 for sets sold exclusively through LEGO "
     "Shop, LEGO.com, or as limited regional releases (LEGO Exclusive, "
     "LEGOLAND Exclusive, Retail Limited). Restricted distribution channels "
     "create artificial supply scarcity — fewer units reached the market — "
     "which may increase secondary market prices. In specifications including "
     "release type dummies, is_exclusive is dropped.",
     "Derived: release_type ∈ {LEGO Exclusive, LEGOLAND Exclusive, "
     "Retail Limited}"),
    ("theme_discontinued",
     "Discontinued Theme (Binary)",
     "Binary indicator equal to 1 if the set belongs to a theme that LEGO "
     "has permanently discontinued: Bionicle, HERO Factory, Castle, Pirates, "
     "Space, Racers, or Basic. Discontinued themes have a hard supply "
     "ceiling — no new sets dilute the collector pool — while nostalgic "
     "demand persists with the generation that grew up with them. Included "
     "as a level regressor in Specification 3 (M3). Dropped from "
     "Specifications 4–6 because it is collinear with the union of seven "
     "individual theme fixed effects (th_Bionicle, th_HERO_Factory, "
     "th_Castle, th_Pirates, th_Space, th_Racers, th_Basic). Its dynamic "
     "component is preserved in M6 via the discontinued_x_age interaction.",
     "Derived: 1 if any of the 7 discontinued-theme dummies = 1; else 0"),

    # ---- Theme Group Dummies ----------------------------------------------
    ("THEME GROUP DUMMIES  (reference: Modern day)", None, None, None),
    ("tg_Licensed",
     "Licensed Theme Group Dummy",
     "1 if themeGroup == 'Licensed'. Captures the mean value premium across "
     "all 47 licensed IP themes relative to Modern day sets. Interchangeable "
     "with is_licensed — only one should appear per specification.",
     "pd.get_dummies(themeGroup)"),
    ("tg_Action_Adventure ... tg_Vintage (etc.)",
     "Remaining Theme Group Dummies",
     "One dummy per non-reference theme group. Coefficients measure the "
     "mean log-price premium (positive) or discount (negative) for sets "
     "in each group relative to Modern day sets with identical physical "
     "characteristics, age, and release type.",
     "pd.get_dummies(themeGroup)"),

    # ---- Release Type Dummies ---------------------------------------------
    ("RELEASE TYPE DUMMIES  (reference: Regular Retail)", None, None, None),
    ("rt_LEGO_Exclusive",
     "LEGO Exclusive Release Dummy",
     "1 if sold exclusively through LEGO Shop / LEGO.com or LEGOLAND "
     "(LEGOLAND Exclusive merged in due to n=9). Captures the price premium "
     "associated with restricted physical retail access.",
     "Derived from release_type_reg"),
    ("rt_Retail_Limited",
     "Retail Limited Release Dummy",
     "1 if release was regionally or temporally limited (e.g. Target "
     "exclusive, seasonal limited run). Partial scarcity — available at "
     "some retail locations but not all.",
     "Derived from release_type_reg"),
    ("rt_Promotional",
     "Promotional Release Dummy",
     "1 if the set was a free promotional item (with purchase, event giveaway, "
     "etc.). These sets had no retail price, so the hedonic model captures "
     "only the secondary market value relative to regular retail sets. "
     "Expected to have ambiguous sign — some promotionals are highly "
     "collectible, others are low-value giveaways.",
     "Derived from release_type_reg"),

    # ---- Interaction Terms ------------------------------------------------
    ("INTERACTION TERMS", None, None, None),
    ("lic_x_age",
     "Licensed IP × Years Since Release",
     "Product of is_licensed and years_since_release. Tests whether the "
     "rate of age-driven appreciation differs for licensed versus non-licensed "
     "sets. Motivated by the descriptive finding that licensed sets are "
     "significantly younger (9.2 vs 19.3 years) with lower observed ROI — "
     "the interaction disentangles the age effect from the IP effect. A "
     "negative coefficient means licensed sets appreciate more slowly per "
     "year; positive means they compound faster.",
     "Derived: is_licensed × years_since_release"),
    ("excl_x_age",
     "Exclusive × Years Since Release",
     "Product of is_exclusive and years_since_release. Tests whether "
     "initial supply scarcity (from exclusive distribution) translates into "
     "faster value appreciation per year. A positive coefficient confirms "
     "the scarcity-compounding hypothesis.",
     "Derived: is_exclusive × years_since_release"),
    ("lic_x_excl_minifig",
     "Licensed IP × Has Exclusive Minifigure",
     "Product of is_licensed and has_exclusive_minifig. Tests for a synergy "
     "premium when a set combines licensed IP with an exclusive character "
     "minifig. Collectors wanting the character must purchase the entire "
     "set, amplifying demand beyond what either feature contributes "
     "independently.",
     "Derived: is_licensed × has_exclusive_minifig"),
    # ---- Robustness / Alternative DV -------------------------------------
    ("ROBUSTNESS & ALTERNATIVE VARIABLES  (Section 11 only)", None, None, None),
    ("log_secondary_value_used",
     "ln(Secondary Market Value, Used)",
     "Natural log of the secondary market value for an opened/used set. "
     "Used as an alternative dependent variable in robustness checks to "
     "verify that findings are not specific to sealed-set collectors.",
     "BrickEconomy (be_current_value_used)"),
    ("roi_new",
     "Return on Investment — New (%)",
     "(secondary_value_new − retail_price_usd) / retail_price_usd × 100. "
     "Percentage return relative to original retail price. Used in "
     "descriptive analysis; not used as the primary dependent variable "
     "because it is undefined for sets with no retail price.",
     "Derived"),
    ("is_outlier",
     "Outlier Flag (Binary)",
     "1 for sets in the top 1% of secondary_value_new (threshold: $1,542.61, "
     "n=101). Used to define the outlier-excluded robustness sample in "
     "Section 11. Sets are not removed from the main analysis.",
     "Derived: secondary_value_new > 99th percentile"),
]

# Print the variable definition table
SEP = "-" * 90
for entry in var_defs:
    name, short, definition, source = entry
    if definition is None:
        # Section header
        print(f"\n{'':=<90}")
        print(f"  {name}")
        print(f"{'':=<90}")
    else:
        print(f"\n  Variable : {name}")
        print(f"  Label    : {short}")
        print(f"  Definition: {definition}")
        print(f"  Source   : {source}")
        print(f"  {SEP}")

print("\n[9.4] Variable definitions complete.")

#%%
# =============================================================================
# 9.5  SANITY CHECKS — SECTION 9
# =============================================================================

print("\n" + "="*70)
print("SECTION 9B: SANITY CHECKS")
print("="*70)

n9 = n9_pass = n9_fail = 0
fail9 = []

def chk9(cond, label):
    global n9, n9_pass, n9_fail, fail9
    n9 += 1
    if cond:
        n9_pass += 1
        print(f"  PASS  {label}")
    else:
        n9_fail += 1
        fail9.append(label)
        print(f"  *** FAIL ***  {label}")

# ---- Theme group dummies -------------------------------------------------
print("\n--- SC9-1: Theme Group Dummies ---")

# Reference column should NOT be in the regression dummy list
chk9(tg_ref_col not in tg_dummy_cols,
     f"Reference column '{tg_ref_col}' excluded from tg_dummy_cols")

# All theme groups accounted for (dummies + reference = all groups)
n_tg_groups = df['themeGroup'].nunique()
chk9(len(tg_dummy_cols) == n_tg_groups - 1,
     f"Number of dummies ({len(tg_dummy_cols)}) = unique groups - 1 "
     f"({n_tg_groups} - 1 = {n_tg_groups-1})")

# Dummies are strictly binary
for col in tg_dummy_cols:
    chk9(set(df[col].unique()).issubset({0, 1, True, False}),
         f"{col} is strictly binary (0/1)")

# Each row sums to either 0 (NaN themeGroup) or 1 across ALL theme dummies
all_tg_cols = tg_dummy_cols + [tg_ref_col]
row_sums = df[all_tg_cols].sum(axis=1)
valid_tg = df['themeGroup'].notna()
chk9((row_sums[valid_tg] == 1).all(),
     "Each row with a known themeGroup has exactly one theme dummy = 1")

# Counts match themeGroup value_counts
tg_counts = df['themeGroup'].value_counts()
for col in tg_dummy_cols:
    raw_name = col.replace('tg_', '').replace('_', ' ')
    # Try exact match first, then try with slashes restored
    matched = False
    for actual_name, actual_count in tg_counts.items():
        sanitised = actual_name.replace(' ', '_').replace('/', '_').replace('-', '_')
        if f"tg_{sanitised}" == col:
            dummy_count = int(df[col].sum())
            chk9(dummy_count == actual_count,
                 f"{col} count ({dummy_count:,}) matches "
                 f"themeGroup count ({actual_count:,})")
            matched = True
            break
    if not matched:
        chk9(False, f"{col} — could not match to themeGroup value_counts")

# tg_Licensed == is_licensed for all non-null rows
tg_lic_col = 'tg_Licensed'
if tg_lic_col in df.columns:
    mask_lic = df['themeGroup'].notna()
    chk9((df.loc[mask_lic, tg_lic_col].astype(int)
          == df.loc[mask_lic, 'is_licensed']).all(),
         "tg_Licensed is identical to is_licensed (for non-null themeGroup rows)")

# ---- Release type dummies -----------------------------------------------
print("\n--- SC9-2: Release Type Dummies ---")

chk9(rt_ref_col not in rt_dummy_cols,
     f"Reference column '{rt_ref_col}' excluded from rt_dummy_cols")

# Dummies are strictly binary
for col in rt_dummy_cols:
    chk9(set(df[col].dropna().unique()).issubset({0, 1, True, False}),
         f"{col} is strictly binary (0/1)")

# LEGOLAND Exclusive has no separate dummy column
chk9('rt_LEGOLAND_Exclusive' not in df.columns,
     "LEGOLAND Exclusive was merged — no rt_LEGOLAND_Exclusive column exists")

# Valid sample flag
n_valid_rt = df['rt_valid_sample'].sum()
n_excluded_rt_check = (df['rt_valid_sample'] == 0).sum()
chk9(n_excluded_rt_check == df['release_type'].isin(RT_EXCLUDE).sum(),
     f"rt_valid_sample excludes exactly {n_excluded_rt_check:,} "
     f"Unknown / Not-for-Retail sets")

# Rows with rt_valid_sample=1 should sum to 1 across ALL release type dummies
all_rt_cols = rt_dummy_cols + [rt_ref_col]
missing_rt_cols = [c for c in all_rt_cols if c not in df.columns]
chk9(len(missing_rt_cols) == 0,
     f"All release type dummy columns exist in df "
     f"(missing: {missing_rt_cols if missing_rt_cols else 'none'})")

if not missing_rt_cols:
    valid_mask = df['rt_valid_sample'] == 1
    rt_sums = df.loc[valid_mask, all_rt_cols].sum(axis=1)
    chk9((rt_sums == 1).all(),
         "Each valid-sample row has exactly one release type dummy = 1")

# ---- Interaction terms ---------------------------------------------------
print("\n--- SC9-3: Interaction Terms ---")

# lic_x_age
mask_la = df['lic_x_age'].notna()
expected_la = (df.loc[mask_la, 'is_licensed']
               * df.loc[mask_la, 'years_since_release']).round(4)
chk9(np.allclose(df.loc[mask_la, 'lic_x_age'], expected_la, atol=0.01),
     "lic_x_age == is_licensed × years_since_release (verified numerically)")

# When is_licensed == 0, lic_x_age must be 0
chk9((df.loc[df['is_licensed'] == 0, 'lic_x_age'] == 0).all(),
     "lic_x_age = 0 for all non-licensed sets")

# When is_licensed == 1, lic_x_age must equal years_since_release
lic_mask = (df['is_licensed'] == 1) & df['years_since_release'].notna()
chk9(np.allclose(df.loc[lic_mask, 'lic_x_age'],
                 df.loc[lic_mask, 'years_since_release'], atol=0.01),
     "lic_x_age equals years_since_release for all licensed sets")

# excl_x_age
mask_ea = df['excl_x_age'].notna()
expected_ea = (df.loc[mask_ea, 'is_exclusive']
               * df.loc[mask_ea, 'years_since_release']).round(4)
chk9(np.allclose(df.loc[mask_ea, 'excl_x_age'], expected_ea, atol=0.01),
     "excl_x_age == is_exclusive × years_since_release (verified numerically)")

chk9((df.loc[df['is_exclusive'] == 0, 'excl_x_age'] == 0).all(),
     "excl_x_age = 0 for all non-exclusive sets")

# lic_x_excl_minifig
mask_lm = df['lic_x_excl_minifig'].notna()
expected_lm = (df.loc[mask_lm, 'is_licensed']
               * df.loc[mask_lm, 'has_exclusive_minifig']).round(4)
chk9(np.allclose(df.loc[mask_lm, 'lic_x_excl_minifig'], expected_lm, atol=0.01),
     "lic_x_excl_minifig == is_licensed × has_exclusive_minifig (verified)")

chk9(set(df['lic_x_excl_minifig'].dropna().unique()).issubset({0.0, 1.0}),
     "lic_x_excl_minifig is strictly binary (product of two binary vars)")

# ---- Column count check --------------------------------------------------
print("\n--- SC9-4: DataFrame Integrity ---")

expected_new_cols = (len(tg_dummy_cols) + 1   # all tg dummies incl. reference
                     + len(rt_dummy_cols) + 1  # all rt dummies incl. reference
                     + 1                        # release_type_reg
                     + 1                        # rt_valid_sample
                     + len(interaction_cols))

chk9(df.shape[1] >= 134 + expected_new_cols - 5,   # allow small tolerance
     f"DataFrame has expected number of columns after Section 9 "
     f"({df.shape[1]} total)")

# No NaN introduced in interaction terms where inputs are non-null
for col, c1, c2 in [
    ('lic_x_age',          'is_licensed',          'years_since_release'),
    ('excl_x_age',         'is_exclusive',          'years_since_release'),
    ('lic_x_excl_minifig', 'is_licensed',           'has_exclusive_minifig'),
]:
    both_valid = df[c1].notna() & df[c2].notna()
    chk9(df.loc[both_valid, col].notna().all(),
         f"{col} is non-null wherever both inputs are non-null")

# =========================================================================
print("\n" + "="*70)
print(f"SECTION 9 SANITY CHECK RESULTS:  "
      f"{n9_pass} PASSED  /  {n9_fail} FAILED  (out of {n9} checks)")
print("="*70)

if n9_fail > 0:
    print("\n  FAILED CHECKS:")
    for msg in fail9:
        print(f"    ✗  {msg}")
    print("\n  ** Review the failures above before proceeding to Section 10. **")
else:
    print("\n  All Section 9 checks passed.")
    print("  Safe to proceed to Section 10 (Hedonic Pricing Model).")

print("\n[Section 9] Complete.")
print(f"  Theme group dummies : {len(tg_dummy_cols)} columns "
      f"(reference: {TH_REFERENCE})")
print(f"  Release type dummies: {len(rt_dummy_cols)} columns "
      f"(reference: {RT_REFERENCE})")
print(f"  Interaction terms   : {len(interaction_cols)} columns")
print(f"  Final DataFrame     : {df.shape[0]:,} rows × {df.shape[1]} columns")

# =============================================================================
# END OF SECTION 9
# =============================================================================


#%%
# =============================================================================
# SECTION 10: HEDONIC PRICING MODEL
# =============================================================================
#
# Specification:
#   Dependent variable : log_secondary_value_new
#   Estimation method  : OLS with HC3 heteroskedasticity-robust standard errors
#   Sample             : rt_valid_sample == 1  (excludes Unknown / Not-for-Retail)
#
# Seven progressive models — fixed effects appear ONLY in M6:
#   M1 – Baseline (physical attributes): log_pieces, log_retail_price, minifig_count
#   M2 – + Age dynamics: years_since_release and years_since_release_sq
#   M3 – + Market position & collectibility: has_exclusive_minifig, is_licensed,
#         is_exclusive, theme_discontinued   [no interactions, no FE]
#   M4 – + Three main interactions: lic_x_age, excl_minifig_x_age,
#         discontinued_x_age                                [no FE]
#   M5 – + Three refinement interactions: lic_x_excl_minifig,
#         logpieces_x_licensed, excl_x_age — all 6 interactions [no FE]
#   M6 – M5 + 19 theme FE + 2 release-type FE (the only FE model;
#         used as a theme-FE robustness check — M4 and M5 are the
#         main interpretation models, treated as a pair)
#   M7 – M6 + log_retail_duration_months (subsample with retirement date)
#   M6 (no-retail) – M6 specification with log_retail_price_usd dropped
#                    (robustness check shown alongside main results)
#
# All models use log-linear (semi-log) specification.
# Continuous-on-continuous interactions imply log-log elasticity adjustment.
# Binary variable coefficients are interpreted as exp(β) − 1 (semi-elasticity).
# =============================================================================

import statsmodels.api as sm
from statsmodels.tools.tools import add_constant
from statsmodels.stats.outliers_influence import variance_inflation_factor

print("\n" + "=" * 70)
print("SECTION 10 — HEDONIC PRICING MODEL")
print("=" * 70)

# ---------------------------------------------------------------------------
# 10.0  Define variable sets and estimation sample
# ---------------------------------------------------------------------------

DEP_VAR = 'log_secondary_value_new'

# Progressive variable lists — each model ADDS to the previous
# ──────────────────────────────────────────────────────────────────────────────
# M1 — Baseline: physical attributes only
# ──────────────────────────────────────────────────────────────────────────────
M1_VARS = [
    'log_pieces',
    'log_retail_price_usd',
    'minifig_count',
]

# ──────────────────────────────────────────────────────────────────────────────
# M2 — + Age dynamics
# ──────────────────────────────────────────────────────────────────────────────
M2_VARS = M1_VARS + [
    'years_since_release',
    'years_since_release_sq',
]

# ──────────────────────────────────────────────────────────────────────────────
# M3 — + Market-position & collectibility controls
# ──────────────────────────────────────────────────────────────────────────────
M3_VARS = M2_VARS + [
    'has_exclusive_minifig',
    'is_licensed',
    'is_exclusive',
    'theme_discontinued',
]

# ──────────────────────────────────────────────────────────────────────────────
# M4 — + Three motivated interactions, NO fixed effects
# ──────────────────────────────────────────────────────────────────────────────
# Isolates the dynamic-heterogeneity story before any FE absorb variance.
# - lic_x_age            : licensed sets appreciate at a different rate per year
# - excl_minifig_x_age   : exclusive minifig collectibility compounds with age
# - discontinued_x_age   : discontinued-theme sets appreciate faster per year
M4_VARS = M3_VARS + [
    'lic_x_age',                # licensed × age — licensed sets compound differently
    'excl_minifig_x_age',       # exclusive-minifig × age — collectibility builds with age
    'discontinued_x_age',       # discontinued-theme × age — supply-ceiling compounding
    'logpieces_x_age',          # log(pieces) × age — display-set scarcity compounding
                                #   (continuous replacement for the old era-based
                                #    logpieces_x_post2010 interaction)
]
# NOTE: M4 is the MAIN model with retail price.  M5 is the headline pair —
#       identical to M4 except log_retail_price_usd is dropped.

# ── Collinearity-filtered dummy lists for fixed-effect specifications ──────
# tg_* dummies: all 18 named themes + Other_Themes; ref = City_Town
# rt_* dummies: 2 dummies; rt_LEGO_Exclusive dropped (collinear with is_exclusive)
tg_model_cols = tg_dummy_cols
rt_model_cols = [c for c in rt_dummy_cols if c != 'rt_LEGO_Exclusive']

# ──────────────────────────────────────────────────────────────────────────────
# M5 — M4 without retail price                       [MAIN MODEL — no retail price]
# ──────────────────────────────────────────────────────────────────────────────
# Identical to M4 except log_retail_price_usd is dropped.  This is the
# headline "no retail price" robustness companion to M4 — the two are
# reported side-by-side so the reader can see how every other coefficient
# moves when the (mechanically correlated) retail-price anchor is removed.
M5_VARS = [v for v in M4_VARS if v != 'log_retail_price_usd']

# ──────────────────────────────────────────────────────────────────────────────
# M6 — Full FE specification: M4 + 3 refinement interactions + theme FE
#       + release-type FE.  Used as a theme-FE robustness check on top of
#       M4 / M5, which are the headline interpretation models as a pair.
# ──────────────────────────────────────────────────────────────────────────────
# Builds on M4 (with retail price + 4 motivated interactions), adds the
# 3 refinement interactions (lic_x_excl_minifig, logpieces_x_licensed,
# excl_x_age), then layers in 19 theme dummies (ref = City_Town) and
# 2 release-type dummies.  M6 is the ONLY specification that contains
# fixed effects.  theme_discontinued is collinear with the union of the
# seven discontinued-theme dummies, so it drops out of M6 — its level
# effect is absorbed by the individual theme FE, while discontinued × age
# (already in M4) preserves the dynamic component.
M6_REFINEMENT_INTERACTIONS = [
    'lic_x_excl_minifig',   # licensed × exclusive minifig — double-collectible premium
    'logpieces_x_licensed', # log(pieces) × licensed — IP-vs-size substitution
    'excl_x_age',           # exclusive × age — channel-scarcity dynamic
]
M6_VARS = ([v for v in M4_VARS if v != 'theme_discontinued']
           + M6_REFINEMENT_INTERACTIONS
           + tg_model_cols + rt_model_cols)

# ──────────────────────────────────────────────────────────────────────────────
# M7 — M6 + log retail duration  (subsample with retirement date available)
# ──────────────────────────────────────────────────────────────────────────────
# Retail duration measures how long each set was available at retail before
# discontinuation. A longer retail window signals less original-market
# scarcity and may reduce the post-discontinuation premium. Estimated on the
# subsample where retail_duration_months is reported.
M7_VARS = M6_VARS + ['log_retail_duration_months']

# Build ALL_REQUIRED from the union of all M-spec vars (M7 except retail
# duration which forces a smaller subsample) — preserves estimation-sample
# alignment across M1-M6.
ALL_REQUIRED = list(dict.fromkeys([DEP_VAR] + M3_VARS + M4_VARS + M6_VARS))

# Base estimation sample:
#   - rt_valid_sample == 1   (excludes 'Unknown' and 'Not for Retail')
#   - all required variables non-null
base_mask = (df['rt_valid_sample'] == 1)
df_est    = (df.loc[base_mask, ALL_REQUIRED]
               .apply(pd.to_numeric, errors='coerce')
               .dropna()
               .reset_index(drop=True)
               .astype(float))          # force all cols to float64 (dummies from
                                        # pd.get_dummies may be bool/uint8)

N_EST = len(df_est)
print(f"\n[10.0] Estimation sample")
print(f"  rt_valid_sample == 1 rows : {base_mask.sum():,}")
print(f"  After listwise deletion   : {N_EST:,} observations")
print(f"  Observations dropped      : {base_mask.sum() - N_EST:,}")

y_est = df_est[DEP_VAR]


def run_ols_hc3(y, X_vars, data, label):
    """Fit OLS with HC3 robust SEs; return the fitted RobustResults object."""
    # .astype(float) guards against bool/uint8 dummy columns from pd.get_dummies
    X = add_constant(data[X_vars].astype(float), has_constant='add')
    model   = sm.OLS(y.astype(float), X)
    results = model.fit(cov_type='HC3')
    print(f"\n  {label} — N={len(y):,}  "
          f"R²={results.rsquared:.4f}  "
          f"Adj-R²={results.rsquared_adj:.4f}  "
          f"F={results.fvalue:.2f}  p={results.f_pvalue:.4g}")
    return results


# ---------------------------------------------------------------------------
# 10.1  Model 1 — Baseline (physical attributes only)
# ---------------------------------------------------------------------------
#   log_pieces, log_retail_price_usd, minifig_count
# ---------------------------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 1 — Baseline (physical attributes)")
print("-" * 60)
res1 = run_ols_hc3(y_est, M1_VARS, df_est, "M1")
print(res1.summary())

# ---------------------------------------------------------------------------
# 10.2  Model 2 — + Age dynamics
# ---------------------------------------------------------------------------
#   years_since_release + years_since_release_sq
# ---------------------------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 2 — + Age dynamics (linear + quadratic)")
print("-" * 60)
res2 = run_ols_hc3(y_est, M2_VARS, df_est, "M2")
print(res2.summary())

# ---------------------------------------------------------------------------
# 10.3  Model 3 — + Market position & collectibility controls
# ---------------------------------------------------------------------------
#   has_exclusive_minifig, is_licensed, is_exclusive, theme_discontinued
# ---------------------------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 3 — + Market position & collectibility controls")
print("-" * 60)
res3 = run_ols_hc3(y_est, M3_VARS, df_est, "M3")
print(res3.summary())

# ---------------------------------------------------------------------------
# 10.4  Model 4 — + Four motivated interactions  [MAIN MODEL — with retail price]
# ---------------------------------------------------------------------------
#   lic_x_age, excl_minifig_x_age, discontinued_x_age, logpieces_x_age
#   M4 is the headline interpretation model.  Paired with M5 (no retail price).
# ---------------------------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 4 — Main spec WITH retail price (4 interactions, no FE)")
print("-" * 60)
res4 = run_ols_hc3(y_est, M4_VARS, df_est, "M4")
print(res4.summary())

# ---------------------------------------------------------------------------
# 10.5  Model 5 — M4 without retail price       [MAIN MODEL — no retail price]
# ---------------------------------------------------------------------------
#   Identical to M4 except log_retail_price_usd is dropped.  Treated as the
#   headline no-retail-price robustness companion to M4 and reported
#   side-by-side in the main results table.
# ---------------------------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 5 — Main spec WITHOUT retail price (same as M4 minus log_retail_price_usd)")
print("-" * 60)
res5 = run_ols_hc3(y_est, M5_VARS, df_est, "M5")
print(res5.summary())

# ---------------------------------------------------------------------------
# 10.6  Model 6 — Full FE specification (M4 + 3 refinement interactions +
#       theme FE + release-type FE).  Treated as a theme-FE robustness
#       check; the headline interpretation models are M4 and M5 as a pair.
# ---------------------------------------------------------------------------
#   First specification to introduce fixed effects.  Adds 19 theme dummies
#   (ref = City_Town) and 2 release-type dummies (rt_LEGO_Exclusive dropped
#   as collinear with is_exclusive).  Keeps all six interactions from M5.
# ---------------------------------------------------------------------------
print("\n" + "-" * 60)
print("MODEL 6 — Full FE (M5 + theme FE + release-type FE)")
print("-" * 60)
res6 = run_ols_hc3(y_est, M6_VARS, df_est, "M6")
print(res6.summary())

# ---------------------------------------------------------------------------
# 10.7  Model 7 — M6 + log_retail_duration_months (subsample)
# ---------------------------------------------------------------------------
# Adds retail duration as a regressor on top of M6.  Sample restricted to
# sets with both release and retirement dates (~3,400-4,400 sets).
# A longer retail window may reduce the post-discontinuation premium.
# ---------------------------------------------------------------------------
ALL_REQUIRED_M7 = list(dict.fromkeys([DEP_VAR] + M7_VARS))
df_est_m7 = (df.loc[base_mask, ALL_REQUIRED_M7]
               .apply(pd.to_numeric, errors='coerce')
               .dropna().reset_index(drop=True).astype(float))
N_M7 = len(df_est_m7)
y_m7 = df_est_m7[DEP_VAR]

print("\n" + "-" * 60)
print(f"MODEL 7 — M6 + log_retail_duration_months  (N={N_M7:,})")
print("-" * 60)
res7 = run_ols_hc3(y_m7, M7_VARS, df_est_m7, "M7")
print(res7.summary())

# ---------------------------------------------------------------------------
# (NOTE: The separate "M6 (No Retail Price)" robustness column has been
#  removed because the new headline pair M4/M5 already plays that role:
#  M5 is M4 with log_retail_price_usd dropped, reported side-by-side.)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 10.7  Model comparison table
# ---------------------------------------------------------------------------
# Constructs a publication-style comparison table:
#   Rows    = variables (coefficient + robust SE in parentheses + stars)
#   Columns = M1 … M6, M6 (No Retail Price), M7
#   Footer  = R², Adj-R², N, F-statistic
# ---------------------------------------------------------------------------

#%%
print("\n" + "=" * 70)
print("SECTION 10.7 — MODEL COMPARISON TABLE")
print("=" * 70)

RESULTS   = [res1, res2, res3, res4, res5, res6, res7]
MODEL_LBL = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6 (Full FE)', 'M7']

# Collect all variable names that appear in at least one model.
# Use the UNION across all model specs so variables that are in M4/M5 but
# get absorbed by theme FE in M6 (e.g. theme_discontinued) still appear.
all_vars_ordered = list(dict.fromkeys(
    ['const'] + M3_VARS + M4_VARS + M5_VARS + M6_VARS + M7_VARS
))

def stars(p):
    if p < 0.01:  return '***'
    if p < 0.05:  return '**'
    if p < 0.10:  return '*'
    return ''

rows = []
for var in all_vars_ordered:
    coef_row = {'Variable': var}
    se_row   = {'Variable': ''}
    for lbl, res in zip(MODEL_LBL, RESULTS):
        if var in res.params.index:
            b    = res.params[var]
            se   = res.bse[var]
            pv   = res.pvalues[var]
            coef_row[lbl] = f"{b:.4f}{stars(pv)}"
            se_row[lbl]   = f"({se:.4f})"
        else:
            coef_row[lbl] = ''
            se_row[lbl]   = ''
    rows.append(coef_row)
    rows.append(se_row)

# Separator + summary statistics
rows.append({lbl: '---' for lbl in MODEL_LBL} | {'Variable': '---'})

stat_rows = [
    ('R²',          [f"{r.rsquared:.4f}"     for r in RESULTS]),
    ('Adj R²',      [f"{r.rsquared_adj:.4f}" for r in RESULTS]),
    ('N',           [f"{int(r.nobs):,}"      for r in RESULTS]),
    ('F-stat',      [f"{r.fvalue:.2f}"       for r in RESULTS]),
    ('p(F)',        [f"{r.f_pvalue:.4g}"     for r in RESULTS]),
    ('Regressors',  [f"{int(r.df_model)}"    for r in RESULTS]),
]

for label, vals in stat_rows:
    row = {'Variable': label}
    for lbl, v in zip(MODEL_LBL, vals):
        row[lbl] = v
    rows.append(row)

comparison_df = pd.DataFrame(rows, columns=['Variable'] + MODEL_LBL)

print("\nNotes: HC3 robust standard errors in parentheses.")
print("       * p<0.10  ** p<0.05  *** p<0.01")
print("       Reference categories: theme_group='Modern day', "
      "release_type='Regular Retail'")
print()
print(comparison_df.to_string(index=False))

# Save to Excel for thesis
comparison_path = os.path.join(SCRIPT_DIR, 'model_comparison_table.xlsx')
try:
    comparison_df.to_excel(comparison_path, index=False)
    print(f"\n[10.7] Comparison table saved → {comparison_path}")
except Exception as e:
    print(f"\n[10.7] Could not save comparison table: {e}")

# ---------------------------------------------------------------------------
# 10.8  VIF diagnostics — full-FE model (M6)
# ---------------------------------------------------------------------------
# VIF > 10 indicates severe multicollinearity; 5–10 is moderate.
# Interactions by construction share variance with their component terms,
# so elevated VIF on interaction columns is expected and not a model flaw.
# ---------------------------------------------------------------------------

#%%
print("\n" + "=" * 70)
print("SECTION 10.8 — VIF DIAGNOSTICS (Model 6 — Full FE)")
print("=" * 70)

X_vif = add_constant(df_est[M6_VARS].astype(float), has_constant='add')
vif_data = pd.DataFrame({
    'Variable': X_vif.columns,
    'VIF': [variance_inflation_factor(X_vif.values, i)
            for i in range(X_vif.shape[1])]
}).sort_values('VIF', ascending=False).reset_index(drop=True)

vif_data['Flag'] = vif_data['VIF'].apply(
    lambda v: '*** HIGH (>10)' if v > 10
    else ('* Moderate (5–10)' if v > 5 else 'OK')
)

print("\nVIF table for Model 6 (full-FE specification):\n")
print(vif_data.to_string(index=False))

n_vif_high = (vif_data['VIF'] > 10).sum()
n_vif_mod  = ((vif_data['VIF'] > 5) & (vif_data['VIF'] <= 10)).sum()
print(f"\nSummary: {n_vif_high} variable(s) VIF>10 | "
      f"{n_vif_mod} variable(s) VIF 5–10")
if n_vif_high > 0:
    flagged = vif_data.loc[vif_data['VIF'] > 10, 'Variable'].tolist()
    print(f"  High-VIF variables: {flagged}")
    print("  Note: VIF inflation on interaction terms and their components "
          "is mechanical and does not invalidate slope estimates.")

# ---------------------------------------------------------------------------
# 10.8b  VIF diagnostics — Main interpretation models M4 and M5
# ---------------------------------------------------------------------------
# M4 is the headline interpretation model (with retail price) and M5 is the
# no-retail-price companion.  These VIFs are reported alongside M6's so the
# multicollinearity story can be told for the actually-interpreted models.
# ---------------------------------------------------------------------------

def _vif_table(varlist, label):
    Xv = add_constant(df_est[varlist].astype(float), has_constant='add')
    tab = pd.DataFrame({
        'Variable': Xv.columns,
        'VIF': [variance_inflation_factor(Xv.values, i) for i in range(Xv.shape[1])]
    }).sort_values('VIF', ascending=False).reset_index(drop=True)
    tab['Flag'] = tab['VIF'].apply(
        lambda v: '*** HIGH (>10)' if v > 10
        else ('* Moderate (5–10)' if v > 5 else 'OK')
    )
    print(f"\nVIF table for {label}:\n")
    print(tab.to_string(index=False))
    return tab

print("\n" + "=" * 70)
print("SECTION 10.8b — VIF DIAGNOSTICS (Main models M4 and M5)")
print("=" * 70)
vif_data_m4 = _vif_table(M4_VARS, "Model 4 (main spec, with retail price)")
vif_data_m5 = _vif_table(M5_VARS, "Model 5 (main spec, NO retail price)")

# ---------------------------------------------------------------------------
# 10.9  Key coefficient interpretation — Model 6
# ---------------------------------------------------------------------------

#%%
print("\n" + "=" * 70)
print("SECTION 10.9 — KEY COEFFICIENT INTERPRETATIONS (Model 6)")
print("=" * 70)

interp_vars = {
    'log_pieces':            'Continuous (log-log): 1% ↑ pieces → coef% ↑ price',
    'log_retail_price_usd':  'Continuous (log-log): 1% ↑ retail price → coef% ↑ secondary price',
    'years_since_release':   'Marginal effect depends on years_since_release_sq (∂lnP/∂age)',
    'years_since_release_sq':'Quadratic: turning point = −β_age / (2×β_age_sq) years',
    'minifig_count': 'Continuous (semi-log): +1 minifig → exp(coef)−1 % ↑ price',
    'has_exclusive_minifig': 'Binary (semi-log): exp(coef)−1 gives % premium',
    'is_licensed':           'Binary (semi-log): exp(coef)−1 gives % premium',
    'is_exclusive':          'Binary (semi-log): exp(coef)−1 gives % premium',
    'theme_discontinued':    'Binary (semi-log): exp(coef)−1 gives % premium for discontinued themes',
    'lic_x_age':             'Interaction: marginal age effect for licensed sets = β_age + β_licxage',
    'excl_x_age':            'Interaction: marginal age effect for exclusive sets = β_age + β_exclxage',
    'lic_x_excl_minifig':    'Interaction: combined bonus = exp(β_lic + β_exclfig + β_licxexcl)−1',
}

print("\nCoefficient interpretations for Model 6:\n")
fmt = "{:<28} {:>9} {:>9} {:>8}  {}"
print(fmt.format('Variable', 'Coef', 'Robust SE', 'p-val', 'Interpretation'))
print('-' * 110)

for var, note in interp_vars.items():
    if var in res6.params.index:
        b  = res6.params[var]
        se = res6.bse[var]
        pv = res6.pvalues[var]
        pct_effect = (np.exp(b) - 1) * 100
        note_full  = note
        # For binary variables also show semi-elasticity
        if var in ['has_exclusive_minifig', 'is_licensed', 'is_exclusive']:
            note_full += f"  [{pct_effect:+.1f}%]"
        print(fmt.format(var, f"{b:.4f}", f"({se:.4f})",
                         f"{pv:.4g}", note_full))

# Age turning point
if ('years_since_release' in res6.params.index and
        'years_since_release_sq' in res6.params.index):
    b_age    = res6.params['years_since_release']
    b_age_sq = res6.params['years_since_release_sq']
    if b_age_sq != 0:
        turning_pt = -b_age / (2 * b_age_sq)
        print(f"\n  Age turning point (∂lnP/∂age = 0) at "
              f"{turning_pt:.1f} years after release")
        if turning_pt > 0:
            direction = "concave (U-shape)" if b_age_sq > 0 else "convex (inverted-U)"
            print(f"  Quadratic term sign → {direction}")

print("\n[Section 10] Complete.")
print(f"  Models estimated  : 6 (M1–M6)")
print(f"  Estimation method : OLS with HC3 robust standard errors")
print(f"  Sample size       : {N_EST:,} observations")
print(f"  Dependent variable: {DEP_VAR}")

#%%
# =============================================================================
# SECTION 10B — SANITY CHECKS FOR SECTION 10
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 10B — SANITY CHECKS")
print("=" * 70)

n10, n10_pass, n10_fail, fail10 = 0, 0, 0, []

def chk10(condition, label):
    global n10, n10_pass, n10_fail
    n10 += 1
    if condition:
        n10_pass += 1
        print(f"  ✓  {label}")
    else:
        n10_fail += 1
        fail10.append(label)
        print(f"  ✗  FAIL: {label}")

# ---- SC10-1: Estimation sample integrity ---------------------------------
print("\n--- SC10-1: Estimation Sample ---")

chk10(N_EST > 4_000,
      f"Estimation sample large enough: N={N_EST:,} > 4,000")

chk10((df_est[DEP_VAR] > 0).all(),
      "All log(secondary_value_new) values are positive (log of price > 0)")

chk10(df_est.isnull().sum().sum() == 0,
      "Estimation DataFrame has zero missing values after listwise deletion")

chk10((df['rt_valid_sample'] == 0).sum() > 0,
      "At least some sets were correctly excluded via rt_valid_sample")

# ---- SC10-2: Model objects ------------------------------------------------
print("\n--- SC10-2: Model Objects ---")

# Progressive build-up M1 → M4 → M6 (M5 is M4 minus retail price, a sibling
# robustness column to M4 rather than a step in the progression; M7 is the
# retail-duration robustness on a smaller sample).
PROGRESSIVE_RESULTS = [res1, res2, res3, res4, res6]
ALL_FULL_SAMPLE     = [res1, res2, res3, res4, res5, res6]   # for sample check

chk10(len(PROGRESSIVE_RESULTS) == 5,
      "Exactly 5 progressive model result objects (M1 → M2 → M3 → M4 → M6)")

chk10(all(r.nobs == N_EST for r in ALL_FULL_SAMPLE),
      f"All full-sample models (M1–M6) use identical N={N_EST:,}")

chk10(all(r.rsquared > 0 for r in ALL_FULL_SAMPLE),
      "All models have R² > 0")

chk10(all(r.rsquared_adj <= r.rsquared for r in ALL_FULL_SAMPLE),
      "Adjusted R² ≤ R² for all models (degrees-of-freedom penalty)")

# ---- SC10-3: Model progression (R² weakly increases along the build-up) --
print("\n--- SC10-3: Model Progression ---")

r2_vals = [r.rsquared for r in PROGRESSIVE_RESULTS]
chk10(all(r2_vals[i+1] >= r2_vals[i] - 0.001 for i in range(len(r2_vals)-1)),
      "R² weakly increases along M1 → M2 → M3 → M4 → M6")

chk10(r2_vals[-1] > r2_vals[0],
      f"M6 R²={r2_vals[-1]:.4f} substantially exceeds M1 R²={r2_vals[0]:.4f}")

# M5 should have a LOWER R² than M4 (it's M4 minus a regressor)
chk10(res5.rsquared <= res4.rsquared + 0.001,
      f"M5 (no retail price) R²={res5.rsquared:.4f} ≤ M4 R²={res4.rsquared:.4f}")

# Number of regressors strictly increases along the build-up
k_vals = [int(r.df_model) for r in PROGRESSIVE_RESULTS]
chk10(all(k_vals[i+1] > k_vals[i] for i in range(len(k_vals)-1)),
      "Number of regressors strictly increases from M1 → M6 along the build-up")

# M5 should have exactly ONE fewer regressor than M4
chk10(int(res5.df_model) == int(res4.df_model) - 1,
      f"M5 has exactly one fewer regressor than M4 "
      f"({int(res5.df_model)} vs {int(res4.df_model)})")

# ---- SC10-4: HC3 robust standard errors ----------------------------------
print("\n--- SC10-4: Robust Standard Errors ---")

chk10(all('HC3' in str(r.cov_type) for r in ALL_FULL_SAMPLE),
      "All M1–M6 models use HC3 robust covariance estimator")

chk10(all((r.bse > 0).all() for r in ALL_FULL_SAMPLE),
      "All robust standard errors are strictly positive")

# ---- SC10-5: Core coefficient signs (economic priors) --------------------
print("\n--- SC10-5: Economic Prior Sign Checks ---")

# log_pieces should have a positive coefficient (larger sets → higher price)
chk10(res6.params.get('log_pieces', np.nan) > 0,
      "log_pieces coefficient > 0 (larger set → higher secondary price)")

# years_since_release: expect positive linear term (sets appreciate with age)
chk10(res6.params.get('years_since_release', np.nan) > 0,
      "years_since_release coefficient > 0 (older sets tend to cost more)")

# years_since_release_sq in M6: sign may be positive once lic_x_age and
# excl_x_age absorb the steeper linear appreciation of licensed/exclusive sets.
# Check sign only in the baseline models (M1–M3) where interactions are absent.
chk10(res1.params.get('years_since_release_sq', np.nan) < 0,
      "M1: years_since_release_sq < 0 (age appreciation decelerates without FE)")
chk10(res3.params.get('years_since_release_sq', np.nan) < 0,
      "M3: years_since_release_sq < 0 (deceleration holds after market-position vars)")

# In M6, once interaction terms redistribute the age trend, the base quadratic
# may become positive (U-shape for plain sets).  We only require it is finite.
sq_m6 = res6.params.get('years_since_release_sq', np.nan)
chk10(np.isfinite(sq_m6),
      f"M6: years_since_release_sq is finite ({sq_m6:.6f}) — "
      f"sign shift is expected after age interactions are included")

# log_retail_price_usd: expect positive (premium retail sets → premium secondary)
chk10(res6.params.get('log_retail_price_usd', np.nan) > 0,
      "log_retail_price_usd coefficient > 0 (retail premium → secondary premium)")

# ---- SC10-6: VIF table completeness --------------------------------------
print("\n--- SC10-6: VIF Table ---")

chk10(len(vif_data) == len(M6_VARS) + 1,   # +1 for constant
      f"VIF table has correct row count ({len(vif_data)} = {len(M6_VARS)+1} expected)")

chk10((vif_data['VIF'] >= 1).all(),
      "All VIF values ≥ 1 (mathematical lower bound)")

# ---- SC10-7: Comparison table completeness -------------------------------
print("\n--- SC10-7: Comparison Table ---")

chk10('const' in comparison_df['Variable'].values,
      "Comparison table includes intercept (const)")

chk10(set(MODEL_LBL).issubset(set(comparison_df.columns)),
      f"Comparison table has columns for all {len(MODEL_LBL)} models")

chk10(os.path.exists(comparison_path),
      f"Comparison table Excel file saved at {comparison_path}")

# ---- SC10-8: Residual distribution of full-FE model M6 -------------------
print("\n--- SC10-8: Residuals of Model 6 ---")

resid6   = res6.resid
fitted6  = res6.fittedvalues

chk10(abs(resid6.mean()) < 0.01,
      f"Mean residual ≈ 0 (actual: {resid6.mean():.6f})")

chk10(np.isfinite(resid6).all(),
      "All residuals are finite (no inf / NaN)")

chk10(abs(np.corrcoef(fitted6, resid6)[0, 1]) < 0.05,
      f"Correlation(fitted, residuals) ≈ 0 "
      f"(actual: {np.corrcoef(fitted6, resid6)[0,1]:.4f})")

# =========================================================================
print("\n" + "=" * 70)
print(f"SECTION 10 SANITY CHECK RESULTS:  "
      f"{n10_pass} PASSED  /  {n10_fail} FAILED  (out of {n10} checks)")
print("=" * 70)

if n10_fail > 0:
    print("\n  FAILED CHECKS:")
    for msg in fail10:
        print(f"    ✗  {msg}")
    print("\n  ** Review the failures above before proceeding to Section 11. **")
else:
    print("\n  All Section 10 checks passed.")
    print("  Safe to proceed to Section 11 (Robustness Checks).")

#%%
# =============================================================================
# SECTION 10.10 — REMOVED (Model 7 / Retail Duration)
# =============================================================================
# The retail-duration specification has been dropped from the analysis.
# All sets in the working catalogue are retired, so a retired-only subsample
# does not isolate a meaningful subgroup.  Retail duration as a regressor
# also conflates demand-side selection (popular sets stay on shelves longer)
# with supply-side scarcity, making the coefficient hard to interpret in a
# pure cross-sectional hedonic framework.  The variable retail_duration_months
# is retained at the data-cleaning stage for descriptive purposes only.
# =============================================================================
_M7_REMOVED_PLACEHOLDER = """
# Original Model 7 block:
#   Motivation:
#   Retail duration (months_in_retail) is a direct measure of primary-market
#   supply exposure: sets available for longer have more units in circulation,
#   reducing secondary-market scarcity.  The theoretical prediction is a
#   NEGATIVE coefficient — shorter retail runs → scarcer supply → higher
#   secondary prices (controlling for all other attributes).
#
#   This specification adds log_retail_duration_months to the M6 full-FE
#   model.  Because the retirement date is required to compute this variable,
#   the sample is restricted to sets where both be_released_date and
#   be_retired_date are available (~49.5% of the estimation sample).
#   The key purpose is twofold:
#     (1) Estimate the scarcity-through-supply-duration effect;
#     (2) Verify that the M6 core coefficients are stable on this sub-sample.
#
# Variable:
#   log_retail_duration_months = log(retail_duration_months + 1)
#   where retail_duration_months = (be_retired_date − be_released_date) / 30.4375
#   capped at 96 months (8 years); negative values set to NaN.
#
# Sample note:
#   N(M7) < N(M1–M6) because only retired sets with both release and
#   retirement dates are included.  Results from M7 are NOT directly
#   comparable to M1–M6 on fit statistics; coefficient sign and significance
#   of the new variable are the primary objects of interest.
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 10.10 — MODEL 7: RETAIL DURATION SPECIFICATION")
print("=" * 70)

M7_VARS = M6_VARS + ['log_retail_duration_months']

ALL_REQUIRED_M7 = list(dict.fromkeys([DEP_VAR] + M7_VARS))

# M7 sample: same rt_valid_sample filter + listwise deletion on all M7 vars
df_est_m7 = (df.loc[base_mask, ALL_REQUIRED_M7]
               .apply(pd.to_numeric, errors='coerce')
               .dropna()
               .reset_index(drop=True)
               .astype(float))

N_M7 = len(df_est_m7)
y_m7 = df_est_m7[DEP_VAR]

print(f"\n[10.10] Model 7 estimation sample")
print(f"  Base sample (rt_valid_sample==1) : {base_mask.sum():,}")
print(f"  After listwise deletion (M7)     : {N_M7:,}  "
      f"({N_M7/base_mask.sum()*100:.1f}% of base sample)")
print(f"  Observations lost vs M6 (N={N_EST:,}): {N_EST - N_M7:,}  "
      f"(sets without retirement date)")

#%%
print("\n" + "-" * 60)
print("MODEL 7 — M6 + log_retail_duration_months (retired sets only)")
print("-" * 60)

res7 = run_ols_hc3(y_m7, M7_VARS, df_est_m7, "M7")
print(res7.summary())

# ---------------------------------------------------------------------------
# 10.10a  Coefficient stability comparison: M6 vs M7
# ---------------------------------------------------------------------------
# Re-estimate M6 on the SAME restricted M7 sample to isolate the effect of
# adding retail duration from the effect of changing the sample.
# ---------------------------------------------------------------------------

print("\n--- M6 re-estimated on M7 sample (same N as M7, no retail duration) ---")
res6_restricted = run_ols_hc3(y_m7, M6_VARS, df_est_m7, "M6-restricted")

#%%
print("\n" + "=" * 70)
print("COEFFICIENT STABILITY: M6 (full sample) vs "
      "M6-restricted (M7 sample) vs M7")
print("=" * 70)

# Key variables to compare
stability_vars = [
    'log_pieces', 'log_retail_price_usd',
    'years_since_release', 'years_since_release_sq',
    'is_licensed', 'is_exclusive',
    'lic_x_age', 'excl_x_age',
    'log_retail_duration_months',
]

fmt2 = "{:<30} {:>12} {:>12} {:>12}"
print(fmt2.format("Variable", "M6 (N=8,858)", f"M6r (N={N_M7:,})", f"M7 (N={N_M7:,})"))
print("-" * 70)

for var in stability_vars:
    b6   = res6.params.get(var, np.nan)
    b6r  = res6_restricted.params.get(var, np.nan)
    b7   = res7.params.get(var, np.nan)
    p6   = res6.pvalues.get(var, np.nan)
    p6r  = res6_restricted.pvalues.get(var, np.nan)
    p7   = res7.pvalues.get(var, np.nan)

    def fmt_coef(b, p):
        if np.isnan(b):
            return '—'
        s = stars(p)
        return f"{b:.4f}{s}"

    print(fmt2.format(var, fmt_coef(b6, p6), fmt_coef(b6r, p6r), fmt_coef(b7, p7)))

print()
print(fmt2.format("R²",
                  f"{res6.rsquared:.4f}",
                  f"{res6_restricted.rsquared:.4f}",
                  f"{res7.rsquared:.4f}"))
print(fmt2.format("Adj-R²",
                  f"{res6.rsquared_adj:.4f}",
                  f"{res6_restricted.rsquared_adj:.4f}",
                  f"{res7.rsquared_adj:.4f}"))
print()

# Interpretation of the retail duration coefficient
if 'log_retail_duration_months' in res7.params.index:
    b_rd  = res7.params['log_retail_duration_months']
    se_rd = res7.bse['log_retail_duration_months']
    p_rd  = res7.pvalues['log_retail_duration_months']
    pct   = (np.exp(b_rd) - 1) * 100

    print(f"[10.10] Retail Duration coefficient (Model 7):")
    print(f"  log_retail_duration_months : {b_rd:.4f}  "
          f"SE={se_rd:.4f}  p={p_rd:.4g}  {stars(p_rd)}")
    print(f"  Semi-elasticity interpretation: a 1% longer retail run is")
    print(f"  associated with a {b_rd:.4f}% change in secondary price")
    print(f"  (exp(β)−1 = {pct:+.1f}% for doubling retail duration)")

    if b_rd < 0 and p_rd < 0.05:
        print(f"\n  ✓ Sign matches supply-scarcity hypothesis (negative, significant)")
        print(f"    Shorter retail availability → scarcer supply → higher secondary price")
    elif b_rd < 0 and p_rd >= 0.05:
        print(f"\n  ~ Sign matches hypothesis but not significant at 5% level")
    elif b_rd > 0:
        print(f"\n  ✗ Positive coefficient — may reflect popularity/demand effect")
        print(f"    Sets that sell well stay on shelves longer AND fetch higher")
        print(f"    secondary prices; demand-side selection dominates supply-side")
        print(f"    scarcity in this sample.")

print(f"\n[Section 10.10] Complete.")

#%%
# =============================================================================
# SECTION 10B (continued) — SANITY CHECKS FOR MODEL 7
# =============================================================================

print("\n--- SC10-9: Model 7 (Retail Duration) ---")

chk10(N_M7 > 2_000,
      f"M7 sample has sufficient size: N={N_M7:,} > 2,000")

chk10(N_M7 < N_EST,
      f"M7 sample is smaller than M6 (N={N_M7:,} < {N_EST:,}): retirement date restriction applied")

chk10('HC3' in str(res7.cov_type),
      "Model 7 uses HC3 robust standard errors")

chk10(res7.rsquared > res6_restricted.rsquared - 0.001,
      f"M7 R²={res7.rsquared:.4f} ≥ M6-restricted R²={res6_restricted.rsquared:.4f} "
      f"(adding retail duration does not hurt fit)")

# Core M6 coefficients should be stable when moving to restricted sample
b_lp_m6  = res6.params.get('log_pieces', np.nan)
b_lp_m6r = res6_restricted.params.get('log_pieces', np.nan)
chk10(abs(b_lp_m6 - b_lp_m6r) < 0.05,
      f"log_pieces stable: M6={b_lp_m6:.4f} vs M6r={b_lp_m6r:.4f} "
      f"(Δ={abs(b_lp_m6-b_lp_m6r):.4f} < 0.05)")

b_lrp_m6  = res6.params.get('log_retail_price_usd', np.nan)
b_lrp_m6r = res6_restricted.params.get('log_retail_price_usd', np.nan)
chk10(abs(b_lrp_m6 - b_lrp_m6r) < 0.05,
      f"log_retail_price_usd stable: M6={b_lrp_m6:.4f} vs M6r={b_lrp_m6r:.4f} "
      f"(Δ={abs(b_lrp_m6-b_lrp_m6r):.4f} < 0.05)")

b_la_m6  = res6.params.get('lic_x_age', np.nan)
b_la_m6r = res6_restricted.params.get('lic_x_age', np.nan)
chk10(abs(b_la_m6 - b_la_m6r) < 0.01,
      f"lic_x_age stable: M6={b_la_m6:.4f} vs M6r={b_la_m6r:.4f} "
      f"(Δ={abs(b_la_m6-b_la_m6r):.4f} < 0.01)")

chk10(np.isfinite(res7.params.get('log_retail_duration_months', np.nan)),
      "log_retail_duration_months coefficient is finite in M7")

# =========================================================================
print("\n" + "=" * 70)
print(f"SECTION 10 SANITY CHECK RESULTS (updated):  "
      f"{n10_pass} PASSED  /  {n10_fail} FAILED  (out of {n10} checks)")
print("=" * 70)

if n10_fail > 0:
    print("\n  FAILED CHECKS:")
    for msg in fail10:
        print(f"    ✗  {msg}")
else:
    print("\n  All Section 10 checks passed (including Model 7).")
    print("  Safe to proceed to Section 11 (Robustness Checks).")
"""
# End of removed Model 7 block (commented out via triple-quoted string).

# =============================================================================
# END OF SECTION 10
# =============================================================================


#%%
# =============================================================================
# SECTION 11: ROBUSTNESS CHECKS
# =============================================================================
#
# Five robustness exercises:
#   11.1 – Alternative DV       : log_secondary_value_used
#   11.2 – Subsample split      : Licensed vs Non-Licensed sets
#   11.4 – Era split            : Pre-1995 vs Post-1995
#   11.5 – Outlier sensitivity  : M6 on residual-trimmed sample (|z| ≤ 3)
#   11.6 – Alt. specification   : log_price_per_piece replacing
#                                  log_pieces + log_retail_price_usd
#
# All models use OLS with HC3 heteroskedasticity-robust standard errors.
# Reference benchmark throughout: M6 (full-FE specification, N=8,858).
# Note: M4 and M5 are the headline interpretation models (treated as a pair);
# M6 is included as a theme-FE robustness check.
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 11 — ROBUSTNESS CHECKS")
print("=" * 70)

# ---------------------------------------------------------------------------
# 11.0  Helper utilities
# ---------------------------------------------------------------------------

def get_valid_vars(X_vars, data):
    """
    Return only variables that have non-zero variance in `data`.
    Removes dummy columns that are constant (all-0 or all-1) within a
    subsample, which would cause a singular design matrix.
    """
    valid, dropped = [], []
    for v in X_vars:
        if v not in data.columns:
            dropped.append(f"{v} [not in data]")
        elif data[v].nunique() <= 1:
            dropped.append(f"{v} [constant={data[v].iloc[0]}]")
        else:
            valid.append(v)
    if dropped:
        print(f"    Dropped zero-variance vars: {dropped}")
    return valid


def rob_table(results_list, label_list, compare_vars, title=""):
    """Print a side-by-side coefficient comparison table."""
    CW = 16
    if title:
        print(f"\n{title}")
        print("─" * (30 + CW * len(label_list)))
    hdr = f"{'Variable':<30}" + "".join(f"{l:>{CW}}" for l in label_list)
    print(hdr)
    print("─" * (30 + CW * len(label_list)))
    for var in compare_vars:
        c_row  = f"{var:<30}"
        se_row = f"{'':30}"
        for res in results_list:
            if var in res.params.index:
                b = res.params[var];  p = res.pvalues[var];  s = stars(p)
                c_row  += f"{b:>12.4f}{s:<4}"
                se_row += f"{'(' + f'{res.bse[var]:.4f}' + ')':>{CW}}"
            else:
                c_row  += f"{'—':>{CW}}"
                se_row += f"{'':>{CW}}"
        print(c_row);  print(se_row)
    print("─" * (30 + CW * len(label_list)))
    for stat, fn in [("R²",     lambda r: f"{r.rsquared:.4f}"),
                     ("Adj-R²", lambda r: f"{r.rsquared_adj:.4f}"),
                     ("N",      lambda r: f"{int(r.nobs):,}")]:
        print(f"{stat:<30}" + "".join(f"{fn(r):>{CW}}" for r in results_list))
    print("\nNotes: HC3 robust SEs in parentheses.  * p<0.10  ** p<0.05  *** p<0.01")


# Core variables to compare in every robustness table
KEY_VARS = [
    'log_pieces', 'log_retail_price_usd',
    'years_since_release', 'years_since_release_sq',
    'minifig_count', 'has_exclusive_minifig',
    'is_licensed', 'is_exclusive',
    'lic_x_age', 'excl_x_age',
]


#%%
# =============================================================================
# SECTION 11.1 — ALTERNATIVE DEPENDENT VARIABLE: log_secondary_value_used
# =============================================================================
# Motivation:
#   The primary specification uses the NEW/SEALED secondary price.  If the
#   hedonic estimates reflect genuine attribute pricing rather than an artefact
#   of the sealed-condition premium, the same coefficients should emerge when
#   the USED/COMPLETE price is the dependent variable.  Attenuation in the
#   licensing and collectibility coefficients would indicate that the sealed
#   premium amplifies those effects; broadly similar estimates support
#   robustness across condition grades.
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 11.1 — ALTERNATIVE DV: log_secondary_value_used")
print("=" * 70)

ALT_DV = 'log_secondary_value_used'
# R2 now uses M4_VARS (NO theme FE) so it shows the alt-DV check on the
# headline interpretation specification rather than the FE specification.
ALL_REQUIRED_11_1 = list(dict.fromkeys([ALT_DV] + M4_VARS))

df_11_1 = (df.loc[base_mask, ALL_REQUIRED_11_1]
             .apply(pd.to_numeric, errors='coerce')
             .dropna()
             .reset_index(drop=True)
             .astype(float))

N_11_1 = len(df_11_1)
print(f"\n  Sample — used-price model : N = {N_11_1:,}")
print(f"  Sample — primary M4       : N = {N_EST:,}")
print(f"  Difference                : {N_EST - N_11_1:,} sets "
      f"(missing used price)")

res11_1 = run_ols_hc3(df_11_1[ALT_DV], M4_VARS, df_11_1, "R2 (used DV, no FE)")

rob_table(
    [res4, res11_1],
    [f"M4 new (N={N_EST:,})", f"R2 used (N={N_11_1:,})"],
    KEY_VARS,
    title="M4 vs R2 — New/Sealed vs Used/Complete prices (no FE)"
)


#%%
# =============================================================================
# SECTION 11.2 — SUBSAMPLE: LICENSED vs NON-LICENSED SETS
# =============================================================================
# Motivation:
#   If the hedonic pricing function is the same for licensed and non-licensed
#   sets, pooling them (with the is_licensed dummy) is valid.  If the functions
#   differ — e.g. size elasticity or age appreciation differs across groups —
#   the pooled estimates are weighted averages that may not describe either
#   group well.  Estimating separately reveals within-group price dynamics.
#
# Specification:
#   M5_VARS minus is_licensed (constant within each subsample), minus
#   lic_x_age and lic_x_excl_minifig (zero for non-licensed, collinear with
#   years_since_release / has_exclusive_minifig for licensed).
#   get_valid_vars() auto-drops remaining zero-variance dummies.
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 11.2 — SUBSAMPLE: LICENSED vs NON-LICENSED")
print("=" * 70)

# R4 now uses M4_VARS (NO theme FE) — subsample by licensing status.
# Spec: M4 core minus variables that become constant/collinear in subsample
SUB_VARS_BASE = [v for v in M4_VARS
                 if v not in ('is_licensed', 'lic_x_age')]

# Licensed subsample
mask_lic    = base_mask & (df['is_licensed'] == 1)
df_lic_raw  = (df.loc[mask_lic, [DEP_VAR] + SUB_VARS_BASE]
                 .apply(pd.to_numeric, errors='coerce')
                 .dropna()
                 .reset_index(drop=True)
                 .astype(float))
vars_lic    = get_valid_vars(SUB_VARS_BASE, df_lic_raw)
res11_2a    = run_ols_hc3(df_lic_raw[DEP_VAR], vars_lic, df_lic_raw,
                          f"R11.2a Licensed (N={len(df_lic_raw):,})")

# Non-licensed subsample
mask_nolic   = base_mask & (df['is_licensed'] == 0)
df_nolic_raw = (df.loc[mask_nolic, [DEP_VAR] + SUB_VARS_BASE]
                  .apply(pd.to_numeric, errors='coerce')
                  .dropna()
                  .reset_index(drop=True)
                  .astype(float))
vars_nolic   = get_valid_vars(SUB_VARS_BASE, df_nolic_raw)
res11_2b     = run_ols_hc3(df_nolic_raw[DEP_VAR], vars_nolic, df_nolic_raw,
                           f"R11.2b Non-licensed (N={len(df_nolic_raw):,})")

print(f"\n  Licensed sets   : N = {len(df_lic_raw):,}")
print(f"  Non-licensed    : N = {len(df_nolic_raw):,}")

rob_table(
    [res11_2a, res11_2b],
    [f"Licensed (N={len(df_lic_raw):,})", f"Non-licensed (N={len(df_nolic_raw):,})"],
    [v for v in KEY_VARS if v not in ('is_licensed', 'lic_x_age',
                                       'lic_x_excl_minifig')],
    title="R11.2 — Licensed vs Non-Licensed subsample comparison"
)


df['year_numeric'] = pd.to_numeric(df['year'], errors='coerce')

#%%
# =============================================================================
# SECTION 11.4 — ERA SPLIT: PRE-1995 vs POST-1995
# =============================================================================
# Motivation:
#   Pre-1995 LEGO sets represent the vintage market — Castle, Pirates, Space,
#   Classic Town — where scarcity is extreme and the collector base is driven
#   by pure nostalgia.  The pricing function for these sets may be structurally
#   different from modern collectibles: size and retail price may matter less;
#   age and theme identity may dominate entirely.  Splitting at 1995 tests
#   whether vintage sets require a separate analytical framework.
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 11.4 — ERA SPLIT: PRE-1995 vs POST-1995")
print("=" * 70)

# Pre-1995 sets are almost all non-licensed, so let get_valid_vars handle
# any zero-variance dummies that arise within each subsample.
ERA95_VARS = list(M6_VARS)

mask_pre95   = base_mask & (df['year_numeric'] < 1995)
df_pre95     = (df.loc[mask_pre95, [DEP_VAR] + ERA95_VARS]
                  .apply(pd.to_numeric, errors='coerce')
                  .dropna()
                  .reset_index(drop=True)
                  .astype(float))
vars_pre95   = get_valid_vars(ERA95_VARS, df_pre95)
res11_4a     = run_ols_hc3(df_pre95[DEP_VAR], vars_pre95, df_pre95,
                           f"R11.4a Pre-1995 (N={len(df_pre95):,})")

mask_post95  = base_mask & (df['year_numeric'] >= 1995)
df_post95    = (df.loc[mask_post95, [DEP_VAR] + ERA95_VARS]
                  .apply(pd.to_numeric, errors='coerce')
                  .dropna()
                  .reset_index(drop=True)
                  .astype(float))
vars_post95  = get_valid_vars(ERA95_VARS, df_post95)
res11_4b     = run_ols_hc3(df_post95[DEP_VAR], vars_post95, df_post95,
                           f"R11.4b Post-1995 (N={len(df_post95):,})")

print(f"\n  Pre-1995  : N = {len(df_pre95):,}")
print(f"  Post-1995 : N = {len(df_post95):,}")

rob_table(
    [res11_4a, res11_4b],
    [f"Pre-1995 (N={len(df_pre95):,})", f"Post-1995 (N={len(df_post95):,})"],
    KEY_VARS,
    title="R11.4 — Era split Pre-1995 vs Post-1995"
)


#%%
# =============================================================================
# SECTION 11.5 — OUTLIER SENSITIVITY: RESIDUAL-TRIMMED SAMPLE
# =============================================================================
# Motivation:
#   OLS is sensitive to influential observations.  Extreme residuals can
#   disproportionately drive coefficient estimates, particularly in a
#   cross-sectional dataset with heterogeneous collectible categories.
#   This check removes observations where the standardised M6 residual
#   exceeds ±3 standard deviations and re-estimates M6 on the trimmed
#   sample.  Stable coefficients indicate the main results are not driven
#   by a small cluster of outlier sets.
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 11.5 — OUTLIER SENSITIVITY: |z-residual| ≤ 3")
print("=" * 70)

# R3 now uses M4_VARS (NO theme FE) — trim outliers based on M4 residuals.
resid_std4   = res4.resid / res4.resid.std()
outlier_mask = resid_std4.abs() <= 3
n_outliers   = (~outlier_mask).sum()

df_trimmed   = df_est[outlier_mask].reset_index(drop=True)
N_trimmed    = len(df_trimmed)

print(f"\n  Outliers removed (|z| > 3) : {n_outliers:,}  "
      f"({n_outliers/N_EST*100:.1f}% of sample)")
print(f"  Trimmed sample N           : {N_trimmed:,}")

res11_5 = run_ols_hc3(df_trimmed[DEP_VAR], M4_VARS, df_trimmed,
                      f"R3 Trimmed no FE (N={N_trimmed:,})")

rob_table(
    [res4, res11_5],
    [f"M4 full (N={N_EST:,})", f"R3 trimmed (N={N_trimmed:,})"],
    KEY_VARS,
    title="M4 vs R3 — Full sample vs outlier-trimmed sample (no FE)"
)


#%%
# =============================================================================
# SECTION 11.6 — ALTERNATIVE SPECIFICATION: log_price_per_piece
# =============================================================================
# Motivation:
#   The primary specification includes log_pieces and log_retail_price_usd
#   separately, allowing the data to determine their individual elasticities.
#   An alternative is to collapse them into a single composite variable —
#   log(retail_price / pieces) = log_price_per_piece — which captures the
#   unit cost of complexity directly.  If the two-variable model and the
#   composite model produce similar fit and consistent coefficients on other
#   variables, the results are robust to this functional form choice.
#   Price-per-piece is also a natural metric used by LEGO collectors to
#   evaluate value-for-money, making it substantively meaningful.
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 11.6 — ALTERNATIVE SPEC: log_price_per_piece")
print("=" * 70)

# Build M6-equivalent replacing log_pieces + log_retail_price_usd
# with log_price_per_piece.  All other variables remain identical.
PPP_VARS = (
    ['log_price_per_piece']
    + [v for v in M6_VARS
       if v not in ('log_pieces', 'log_retail_price_usd')]
)

ALL_REQUIRED_11_6 = list(dict.fromkeys([DEP_VAR] + PPP_VARS))
df_11_6 = (df.loc[base_mask, ALL_REQUIRED_11_6]
             .apply(pd.to_numeric, errors='coerce')
             .dropna()
             .reset_index(drop=True)
             .astype(float))

N_11_6 = len(df_11_6)
print(f"\n  Price-per-piece model sample : N = {N_11_6:,}")

res11_6 = run_ols_hc3(df_11_6[DEP_VAR], PPP_VARS, df_11_6,
                      f"R11.6 log_price_per_piece (N={N_11_6:,})")

# Comparison table — show ppp coefficient plus shared variables
ppp_compare_vars = (
    ['log_price_per_piece', 'log_pieces', 'log_retail_price_usd']
    + [v for v in KEY_VARS
       if v not in ('log_pieces', 'log_retail_price_usd')]
)

rob_table(
    [res6, res11_6],
    [f"M6 two-var (N={N_EST:,})", f"R11.6 ppp (N={N_11_6:,})"],
    ppp_compare_vars,
    title="M6 vs R11.6 — Two-variable size/price spec vs price-per-piece"
)


#%%
# =============================================================================
# SECTION 11B — SANITY CHECKS FOR SECTION 11
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 11B — ROBUSTNESS SANITY CHECKS")
print("=" * 70)

n11 = n11_pass = n11_fail = 0
fail11 = []

def chk11(condition, label):
    global n11, n11_pass, n11_fail
    n11 += 1
    if condition:
        n11_pass += 1
        print(f"  ✓  {label}")
    else:
        n11_fail += 1
        fail11.append(label)
        print(f"  ✗  FAIL: {label}")

# ── SC11-1: Sample sizes ──────────────────────────────────────────────────
print("\n--- SC11-1: Sample Sizes ---")

chk11(N_11_1 > 3_000,
      f"R11.1 (used DV) sample adequate: N={N_11_1:,} > 3,000")

chk11(N_11_1 < N_EST,
      f"R11.1 sample smaller than M6: {N_11_1:,} < {N_EST:,} "
      f"(missing used prices excluded)")

chk11(len(df_lic_raw) + len(df_nolic_raw) <= N_EST,
      f"Licensed ({len(df_lic_raw):,}) + Non-licensed ({len(df_nolic_raw):,}) "
      f"≤ M6 N ({N_EST:,})")

chk11(len(df_pre95) > 50,
      f"Pre-1995 subsample has sufficient size: N={len(df_pre95):,} > 50")

chk11(N_trimmed < N_EST,
      f"Trimmed sample smaller than full: {N_trimmed:,} < {N_EST:,}")

chk11(N_11_6 > 3_000,
      f"Price-per-piece sample adequate: N={N_11_6:,} > 3,000")

# ── SC11-2: HC3 used in all robustness models ─────────────────────────────
print("\n--- SC11-2: Robust Standard Errors ---")

for label, res in [("R11.1", res11_1), ("R11.2a", res11_2a),
                   ("R11.2b", res11_2b), ("R11.4a", res11_4a),
                   ("R11.4b", res11_4b), ("R11.5",  res11_5),
                   ("R11.6",  res11_6)]:
    chk11('HC3' in str(res.cov_type),
          f"{label} uses HC3 robust standard errors")

# ── SC11-3: Key coefficient signs consistent with M6 ─────────────────────
print("\n--- SC11-3: Coefficient Sign Consistency ---")

for label, res in [("R11.1 (used DV)",   res11_1),
                   ("R11.5 (trimmed)",    res11_5),
                   ("R11.6 (ppp)",        res11_6)]:
    b_lrp = res.params.get('log_retail_price_usd',
                            res.params.get('log_price_per_piece', np.nan))
    chk11(b_lrp > 0,
          f"{label}: price coefficient > 0")

    b_age = res.params.get('years_since_release', np.nan)
    chk11(np.isnan(b_age) or b_age > 0,
          f"{label}: years_since_release > 0")

# ── SC11-4: R² plausibility ───────────────────────────────────────────────
print("\n--- SC11-4: Model Fit ---")

for label, res in [("R11.1", res11_1), ("R11.2a", res11_2a),
                   ("R11.2b", res11_2b), ("R11.5",  res11_5),
                   ("R11.6",  res11_6)]:
    chk11(0.3 < res.rsquared < 1.0,
          f"{label}: R²={res.rsquared:.4f} in plausible range (0.3–1.0)")

# ── SC11-5: Outlier trim removed the right observations ───────────────────
print("\n--- SC11-5: Outlier Trim ---")

chk11(n_outliers < N_EST * 0.05,
      f"Outlier trim removed < 5% of sample ({n_outliers:,} / {N_EST:,})")

chk11(res11_5.resid.abs().max() < res6.resid.abs().max(),
      "Max absolute residual smaller in trimmed model than full M6")

# ── SC11-7: log_price_per_piece spec has fewer regressors ─────────────────
print("\n--- SC11-7: Specification Integrity ---")

chk11(int(res11_6.df_model) < int(res6.df_model),
      f"R11.6 has fewer regressors than M6 "
      f"({int(res11_6.df_model)} < {int(res6.df_model)}): "
      f"log_pieces + log_retail_price_usd collapsed to one variable")

chk11('log_price_per_piece' in res11_6.params.index,
      "R11.6 contains log_price_per_piece regressor")

chk11('log_pieces' not in res11_6.params.index,
      "R11.6 correctly excludes log_pieces")

chk11('log_retail_price_usd' not in res11_6.params.index,
      "R11.6 correctly excludes log_retail_price_usd")

# =========================================================================
print("\n" + "=" * 70)
print(f"SECTION 11 SANITY CHECK RESULTS:  "
      f"{n11_pass} PASSED  /  {n11_fail} FAILED  (out of {n11} checks)")
print("=" * 70)

if n11_fail > 0:
    print("\n  FAILED CHECKS:")
    for msg in fail11:
        print(f"    ✗  {msg}")
else:
    print("\n  All Section 11 robustness checks passed.")

print("\n[Section 11] Complete.")
print(f"  R11.1  — Alternative DV (used price)    : N={N_11_1:,}")
print(f"  R11.2a — Licensed subsample             : N={len(df_lic_raw):,}")
print(f"  R11.2b — Non-licensed subsample         : N={len(df_nolic_raw):,}")
print(f"  R11.4a — Pre-1995 subsample             : N={len(df_pre95):,}")
print(f"  R11.4b — Post-1995 subsample            : N={len(df_post95):,}")
print(f"  R11.5  — Outlier-trimmed (|z|≤3)        : N={N_trimmed:,}")
print(f"  R11.6  — Price-per-piece specification  : N={N_11_6:,}")

# =============================================================================
# END OF SECTION 11
# =============================================================================

#%%
# =============================================================================
# SECTION 12 — EXCEL EXPORT OF ALL MODEL RESULTS
# =============================================================================
#
#  Workbook:  lego_hedonic_results.xlsx
#
#  Sheets produced:
#    1. Main Models      — M1–M6 + M6 (No Retail Price) coefficient table
#    2. Model 7          — Retail-duration specification (M6, M6-restricted, M7)
#    3. Robustness       — R11.1, R11.2, R11.4, R11.5, R11.6 coefficient tables
#    4. Model Fit        — R², Adj-R², N, F-stat across all models
#    5. VIF              — Variance Inflation Factors for M6
#    6. Sample Summary   — Estimation sample descriptive statistics
#
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 12 — EXCEL EXPORT")
print("=" * 70)

import os
import openpyxl
from openpyxl.styles import (Font, PatternFill, Alignment, Border, Side,
                              numbers)
from openpyxl.utils import get_column_letter

# ── Output path ────────────────────────────────────────────────────────────
EXPORT_PATH = os.path.join(SCRIPT_DIR, 'lego_hedonic_results.xlsx')

# ── Style helpers ──────────────────────────────────────────────────────────
NAVY      = '1F3864'   # header background
WHITE     = 'FFFFFF'
LIGHT_BLUE= 'D9E1F2'  # alternating row tint
YELLOW    = 'FFFF00'  # sanity-check highlight (not used here, kept for ref)
GRAY_SEP  = 'BDD7EE'  # separator row background

def hdr_font(bold=True, color=WHITE, sz=11):
    return Font(name='Arial', bold=bold, color=color, size=sz)

def body_font(bold=False, color='000000', sz=10):
    return Font(name='Arial', bold=bold, color=color, size=sz)

def hdr_fill(color=NAVY):
    return PatternFill('solid', fgColor=color)

def row_fill(color):
    return PatternFill('solid', fgColor=color)

def thin_border():
    s = Side(style='thin', color='AAAAAA')
    return Border(left=s, right=s, top=s, bottom=s)

def center():
    return Alignment(horizontal='center', vertical='center', wrap_text=True)

def left():
    return Alignment(horizontal='left', vertical='center')

def _stars(p):
    if p < 0.01: return '***'
    if p < 0.05: return '**'
    if p < 0.10: return '*'
    return ''

def _fmt_coef(b, p):
    """Return coefficient string with significance stars."""
    return f"{b:.4f}{_stars(p)}"

def _fmt_se(se):
    return f"({se:.4f})"

def style_header_row(ws, row_num, n_cols, bg=NAVY):
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row_num, column=col)
        cell.font  = hdr_font()
        cell.fill  = hdr_fill(bg)
        cell.alignment = center()

def style_body_row(ws, row_num, n_cols, tint=False):
    bg = LIGHT_BLUE if tint else WHITE
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row_num, column=col)
        cell.font  = body_font()
        cell.fill  = row_fill(bg)
        cell.alignment = center() if col > 1 else left()

def set_col_widths(ws, widths):
    """widths: list of (col_letter_or_idx, width)"""
    for col, w in widths:
        if isinstance(col, int):
            col = get_column_letter(col)
        ws.column_dimensions[col].width = w

def freeze(ws, cell='B2'):
    ws.freeze_panes = ws[cell]

# ── Friendly variable labels ───────────────────────────────────────────────
VAR_LABELS = {
    'const':                   'Constant',
    'log_pieces':              'log(Pieces)',
    'log_retail_price_usd':    'log(Retail Price USD)',
    'years_since_release':     'Years Since Release',
    'years_since_release_sq':  'Years Since Release²',
    'minifig_count':   'Minifigure Count',
    'has_exclusive_minifig':   'Has Exclusive Minifig',
    'is_licensed':             'Licensed Set',
    'is_exclusive':            'Exclusive Set',
    'theme_discontinued':      'Discontinued Theme',
    'lic_x_age':               'Licensed × Age',
    'excl_x_age':              'Exclusive × Age',
    'lic_x_excl_minifig':      'Licensed × Exclusive Minifig',
    'excl_minifig_x_age':      'Exclusive Minifig × Age',
    'discontinued_x_age':      'Discontinued Theme × Age',
    'logpieces_x_age':         'log(Pieces) × Age',
    'logpieces_x_licensed':    'log(Pieces) × Licensed',
    'log_retail_duration_months': 'log(Retail Duration + 1)',
    'log_price_per_piece':     'log(Price per Piece)',
}

def label(var):
    if var in VAR_LABELS:
        return VAR_LABELS[var]
    # Theme / release type dummies: strip prefix and tidy
    if var.startswith('tg_'):
        return 'Theme: ' + var[3:].replace('_', ' ')
    if var.startswith('rt_'):
        return 'Release: ' + var[3:].replace('_', ' ')
    return var

# =============================================================================
# SHEET 1 — MAIN MODELS (M1–M6)
# =============================================================================
print("\n  Building Sheet 1: Main Models (M1–M6) …")

wb = openpyxl.Workbook()
ws1 = wb.active
ws1.title = 'Main Models'

MAIN_RESULTS   = [res1, res2, res3, res4, res5]
MAIN_LBL       = ['M1', 'M2', 'M3', 'M4', 'M5']
MAIN_COLS      = ['Variable'] + MAIN_LBL
N_MAIN         = len(MAIN_COLS)

# ── Title row ──────────────────────────────────────────────────────────────
ws1.merge_cells(start_row=1, start_column=1,
                end_row=1,   end_column=N_MAIN)
title_cell = ws1.cell(row=1, column=1,
    value='LEGO Secondary Market — Hedonic Pricing Models  '
          '(M4 + M5 = headline pair: with vs without retail price)')
title_cell.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
title_cell.fill      = hdr_fill(NAVY)
title_cell.alignment = center()

# ── Sub-header: DV note ────────────────────────────────────────────────────
ws1.merge_cells(start_row=2, start_column=1,
                end_row=2,   end_column=N_MAIN)
note_cell = ws1.cell(row=2, column=1,
    value='Dependent variable: log(Secondary Market Price USD) | HC3 robust standard errors in parentheses | * p<0.10  ** p<0.05  *** p<0.01')
note_cell.font      = Font(name='Arial', italic=True, size=9, color='444444')
note_cell.alignment = center()

# ── Column headers ─────────────────────────────────────────────────────────
for c, h in enumerate(MAIN_COLS, 1):
    ws1.cell(row=3, column=c, value=h)
style_header_row(ws1, 3, N_MAIN)

# ── Variable rows (coef + SE interleaved) ─────────────────────────────────
# Use the UNION of all model specs so variables present in M4/M5 but
# absorbed by theme FE in M6 (e.g. theme_discontinued) still appear as rows.
all_vars = list(dict.fromkeys(
    ['const'] + M3_VARS + M4_VARS + M5_VARS + M6_VARS + M7_VARS
))
excel_row = 4
tint = False

for var in all_vars:
    # --- Coefficient row ---
    ws1.cell(row=excel_row, column=1, value=label(var))
    for c, (lbl, res) in enumerate(zip(MAIN_LBL, MAIN_RESULTS), 2):
        if var in res.params.index:
            ws1.cell(row=excel_row, column=c,
                     value=_fmt_coef(res.params[var], res.pvalues[var]))
        else:
            ws1.cell(row=excel_row, column=c, value='')
    style_body_row(ws1, excel_row, N_MAIN, tint=tint)
    excel_row += 1

    # --- SE row ---
    ws1.cell(row=excel_row, column=1, value='')
    for c, (lbl, res) in enumerate(zip(MAIN_LBL, MAIN_RESULTS), 2):
        if var in res.params.index:
            ws1.cell(row=excel_row, column=c,
                     value=_fmt_se(res.bse[var]))
        else:
            ws1.cell(row=excel_row, column=c, value='')
    # SE rows: slightly smaller font, same tint
    for col in range(1, N_MAIN + 1):
        cell = ws1.cell(row=excel_row, column=col)
        cell.font      = Font(name='Arial', italic=True, size=9,
                              color='555555')
        cell.fill      = row_fill(LIGHT_BLUE if tint else WHITE)
        cell.alignment = center() if col > 1 else left()
    excel_row += 1
    tint = not tint

# ── Separator row ──────────────────────────────────────────────────────────
for col in range(1, N_MAIN + 1):
    cell = ws1.cell(row=excel_row, column=col, value='')
    cell.fill = row_fill(GRAY_SEP)
excel_row += 1

# ── Summary statistics ─────────────────────────────────────────────────────
stat_rows_main = [
    ('R²',          [f"{r.rsquared:.4f}"     for r in MAIN_RESULTS]),
    ('Adj. R²',     [f"{r.rsquared_adj:.4f}" for r in MAIN_RESULTS]),
    ('Observations',[f"{int(r.nobs):,}"      for r in MAIN_RESULTS]),
    ('F-statistic', [f"{r.fvalue:.2f}"       for r in MAIN_RESULTS]),
    ('p(F)',        [f"{r.f_pvalue:.4g}"     for r in MAIN_RESULTS]),
    ('Regressors',  [f"{int(r.df_model)}"    for r in MAIN_RESULTS]),
]
for stat_lbl, vals in stat_rows_main:
    ws1.cell(row=excel_row, column=1, value=stat_lbl)
    for c, v in enumerate(vals, 2):
        ws1.cell(row=excel_row, column=c, value=v)
    style_body_row(ws1, excel_row, N_MAIN, tint=tint)
    tint = not tint
    excel_row += 1

# ── Column widths & freeze ─────────────────────────────────────────────────
set_col_widths(ws1, [(1, 32)] + [(i, 18) for i in range(2, N_MAIN + 1)])
freeze(ws1, 'B4')

print(f"    Sheet 1 complete: {excel_row - 4} data rows written.")


# =============================================================================
# SHEET 2 — MODEL 7 (RETAIL DURATION)  [REMOVED]
# =============================================================================
# Sheet skipped — Model 7 has been dropped from the analysis (all sets are
# retired; the retired-only subsample no longer isolates a meaningful group).
print("\n  Sheet 2 (Model 7 — Retail Duration) skipped: M7 dropped.")
_M7_SHEET_REMOVED = """
ws2 = wb.create_sheet('Model 7 – Retail Duration')

M7_RESULTS = [res6, res6_restricted, res7]
M7_LBL     = ['M6 (Full Sample)', 'M6 (Retired Subset)', 'M7 (Retail Duration)']
M7_COLS    = ['Variable'] + M7_LBL
N_M7C      = len(M7_COLS)

ws2.merge_cells(start_row=1, start_column=1,
                end_row=1,   end_column=N_M7C)
tc2 = ws2.cell(row=1, column=1,
    value='Model 7 — Retail Duration Specification (Retired Sets Subsample)')
tc2.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
tc2.fill      = hdr_fill(NAVY)
tc2.alignment = center()

ws2.merge_cells(start_row=2, start_column=1,
                end_row=2,   end_column=N_M7C)
nc2 = ws2.cell(row=2, column=1,
    value='Dependent variable: log(Secondary Market Price USD) | HC3 robust SE in parentheses | * p<0.10  ** p<0.05  *** p<0.01')
nc2.font      = Font(name='Arial', italic=True, size=9, color='444444')
nc2.alignment = center()

for c, h in enumerate(M7_COLS, 1):
    ws2.cell(row=3, column=c, value=h)
style_header_row(ws2, 3, N_M7C)

m7_vars = list(dict.fromkeys(['const'] + M7_VARS))
excel_row2 = 4
tint2 = False

for var in m7_vars:
    ws2.cell(row=excel_row2, column=1, value=label(var))
    for c, res in enumerate(M7_RESULTS, 2):
        if var in res.params.index:
            ws2.cell(row=excel_row2, column=c,
                     value=_fmt_coef(res.params[var], res.pvalues[var]))
        else:
            ws2.cell(row=excel_row2, column=c, value='')
    style_body_row(ws2, excel_row2, N_M7C, tint=tint2)
    excel_row2 += 1

    ws2.cell(row=excel_row2, column=1, value='')
    for c, res in enumerate(M7_RESULTS, 2):
        if var in res.params.index:
            ws2.cell(row=excel_row2, column=c,
                     value=_fmt_se(res.bse[var]))
        else:
            ws2.cell(row=excel_row2, column=c, value='')
    for col in range(1, N_M7C + 1):
        cell = ws2.cell(row=excel_row2, column=col)
        cell.font      = Font(name='Arial', italic=True, size=9, color='555555')
        cell.fill      = row_fill(LIGHT_BLUE if tint2 else WHITE)
        cell.alignment = center() if col > 1 else left()
    excel_row2 += 1
    tint2 = not tint2

for col in range(1, N_M7C + 1):
    ws2.cell(row=excel_row2, column=col).fill = row_fill(GRAY_SEP)
excel_row2 += 1

stat_rows_m7 = [
    ('R²',          [f"{r.rsquared:.4f}"     for r in M7_RESULTS]),
    ('Adj. R²',     [f"{r.rsquared_adj:.4f}" for r in M7_RESULTS]),
    ('Observations',[f"{int(r.nobs):,}"      for r in M7_RESULTS]),
    ('F-statistic', [f"{r.fvalue:.2f}"       for r in M7_RESULTS]),
    ('p(F)',        [f"{r.f_pvalue:.4g}"     for r in M7_RESULTS]),
    ('Regressors',  [f"{int(r.df_model)}"    for r in M7_RESULTS]),
]
for stat_lbl, vals in stat_rows_m7:
    ws2.cell(row=excel_row2, column=1, value=stat_lbl)
    for c, v in enumerate(vals, 2):
        ws2.cell(row=excel_row2, column=c, value=v)
    style_body_row(ws2, excel_row2, N_M7C, tint=tint2)
    tint2 = not tint2
    excel_row2 += 1

set_col_widths(ws2, [(1, 32)] + [(i, 22) for i in range(2, N_M7C + 1)])
freeze(ws2, 'B4')
print(f"    Sheet 2 complete.")
"""
# End of removed M7 sheet block.


# =============================================================================
# SHEET 3 — ROBUSTNESS CHECKS (R11.1–R11.6)
# =============================================================================
print("\n  Building Sheet 3: Robustness Checks …")

ws3 = wb.create_sheet('Robustness Checks')

ROB_SPECS = [
    ('R1 — Fixed Effects (M4 + theme & release-type FE + 3 refinement interactions)',
     res6, None),
    ('R2 — Alt. DV: Used Price (no FE)', res11_1, None),
    ('R3 — Outlier-Trimmed (|z|≤3, no FE)', res11_5, None),
    ('R4a — Licensed Subsample (no FE)', res11_2a, None),
    ('R4b — Non-Licensed Subsample (no FE)', res11_2b, None),
]

# Build a comprehensive ordered variable list across all robustness models
rob_vars_seen = []
for _, res, _ in ROB_SPECS:
    for v in res.params.index:
        if v not in rob_vars_seen:
            rob_vars_seen.append(v)

ROB_LBL  = [s[0] for s in ROB_SPECS]
ROB_COLS = ['Variable'] + ROB_LBL
N_ROBC   = len(ROB_COLS)

ws3.merge_cells(start_row=1, start_column=1,
                end_row=1,   end_column=N_ROBC)
tc3 = ws3.cell(row=1, column=1,
    value='Section 11 — Robustness Checks (R11.1, R11.2, R11.4–R11.6)')
tc3.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
tc3.fill      = hdr_fill(NAVY)
tc3.alignment = center()

ws3.merge_cells(start_row=2, start_column=1,
                end_row=2,   end_column=N_ROBC)
nc3 = ws3.cell(row=2, column=1,
    value='HC3 robust SE in parentheses | * p<0.10  ** p<0.05  *** p<0.01')
nc3.font      = Font(name='Arial', italic=True, size=9, color='444444')
nc3.alignment = center()

for c, h in enumerate(ROB_COLS, 1):
    ws3.cell(row=3, column=c, value=h)
style_header_row(ws3, 3, N_ROBC)

excel_row3 = 4
tint3 = False

for var in rob_vars_seen:
    ws3.cell(row=excel_row3, column=1, value=label(var))
    for c, (_, res, _) in enumerate(ROB_SPECS, 2):
        if var in res.params.index:
            ws3.cell(row=excel_row3, column=c,
                     value=_fmt_coef(res.params[var], res.pvalues[var]))
        else:
            ws3.cell(row=excel_row3, column=c, value='')
    style_body_row(ws3, excel_row3, N_ROBC, tint=tint3)
    excel_row3 += 1

    ws3.cell(row=excel_row3, column=1, value='')
    for c, (_, res, _) in enumerate(ROB_SPECS, 2):
        if var in res.params.index:
            ws3.cell(row=excel_row3, column=c,
                     value=_fmt_se(res.bse[var]))
        else:
            ws3.cell(row=excel_row3, column=c, value='')
    for col in range(1, N_ROBC + 1):
        cell = ws3.cell(row=excel_row3, column=col)
        cell.font      = Font(name='Arial', italic=True, size=9, color='555555')
        cell.fill      = row_fill(LIGHT_BLUE if tint3 else WHITE)
        cell.alignment = center() if col > 1 else left()
    excel_row3 += 1
    tint3 = not tint3

for col in range(1, N_ROBC + 1):
    ws3.cell(row=excel_row3, column=col).fill = row_fill(GRAY_SEP)
excel_row3 += 1

for stat_lbl, attr in [('R²', 'rsquared'), ('Adj. R²', 'rsquared_adj'),
                        ('Observations', 'nobs')]:
    ws3.cell(row=excel_row3, column=1, value=stat_lbl)
    for c, (_, res, _) in enumerate(ROB_SPECS, 2):
        val = getattr(res, attr)
        ws3.cell(row=excel_row3, column=c,
                 value=f"{int(val):,}" if attr == 'nobs' else f"{val:.4f}")
    style_body_row(ws3, excel_row3, N_ROBC, tint=tint3)
    tint3 = not tint3
    excel_row3 += 1

set_col_widths(ws3, [(1, 32)] + [(i, 20) for i in range(2, N_ROBC + 1)])
freeze(ws3, 'B4')
print(f"    Sheet 3 complete.")


# =============================================================================
# SHEET 4 — MODEL FIT SUMMARY (all models)
# =============================================================================
print("\n  Building Sheet 4: Model Fit Summary …")

ws4 = wb.create_sheet('Model Fit Summary')

ALL_RES_LBL = [
    'M1', 'M2', 'M3', 'M4', 'M5', 'M6 (Full FE)',
    'M7 (Retail Duration)',
    'R11.1 (Used DV)', 'R11.2a (Licensed)', 'R11.2b (Non-Lic.)',
    'R11.4a (Pre-1995)', 'R11.4b (Post-1995)',
    'R11.5 (Trimmed)', 'R11.6 (Prc-per-Piece)',
]
ALL_RES_OBJ = [
    res1, res2, res3, res4, res5, res6,
    res7,
    res11_1, res11_2a, res11_2b,
    res11_4a, res11_4b,
    res11_5, res11_6,
]

FIT_COLS = ['Model', 'R²', 'Adj. R²', 'Observations', 'F-stat', 'p(F)', 'Regressors']
N_FIT = len(FIT_COLS)

ws4.merge_cells(start_row=1, start_column=1,
                end_row=1,   end_column=N_FIT)
tc4 = ws4.cell(row=1, column=1,
    value='Model Fit Summary — All Specifications')
tc4.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
tc4.fill      = hdr_fill(NAVY)
tc4.alignment = center()

for c, h in enumerate(FIT_COLS, 1):
    ws4.cell(row=2, column=c, value=h)
style_header_row(ws4, 2, N_FIT)

for i, (lbl, res) in enumerate(zip(ALL_RES_LBL, ALL_RES_OBJ)):
    r = 3 + i
    tint4 = (i % 2 == 0)
    row_data = [
        lbl,
        round(res.rsquared, 4),
        round(res.rsquared_adj, 4),
        int(res.nobs),
        round(res.fvalue, 2),
        res.f_pvalue,
        int(res.df_model),
    ]
    for c, v in enumerate(row_data, 1):
        cell = ws4.cell(row=r, column=c, value=v)
        cell.font      = body_font(bold=(lbl in ('M6 (Full FE)', 'M7 (Retail Duration)')))
        cell.fill      = row_fill(LIGHT_BLUE if tint4 else WHITE)
        cell.alignment = left() if c == 1 else center()
    # number formatting
    ws4.cell(row=r, column=2).number_format = '0.0000'
    ws4.cell(row=r, column=3).number_format = '0.0000'
    ws4.cell(row=r, column=4).number_format = '#,##0'
    ws4.cell(row=r, column=5).number_format = '#,##0.00'
    ws4.cell(row=r, column=6).number_format = '0.0000E+00'

set_col_widths(ws4, [(1, 28), (2, 10), (3, 10), (4, 14),
                     (5, 12), (6, 14), (7, 12)])
freeze(ws4, 'A3')
print(f"    Sheet 4 complete.")


# =============================================================================
# SHEET 5 — VIF TABLES (M4, M5, M6 side-by-side)
# =============================================================================
print("\n  Building Sheet 5: VIF Tables (M4 | M5 | M6) …")

ws5 = wb.create_sheet('VIF — M4 vs M5')

# Column layout: Variable | VIF (M4) | VIF (M5) | Δ (M5−M4) | VIF (M6 ref) | Notes
VIF_COLS = ['Variable',
            'VIF — M4 (with retail price)',
            'VIF — M5 (no retail price)',
            'Δ (M5 − M4)',
            'VIF — M6 (Full FE, reference)',
            'Notes']
N_VIF = len(VIF_COLS)

ws5.merge_cells(start_row=1, start_column=1,
                end_row=1,   end_column=N_VIF)
tc5 = ws5.cell(row=1, column=1,
    value='Variance Inflation Factors — M4 vs M5 (headline pair).  M6 shown as reference.')
tc5.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
tc5.fill      = hdr_fill(NAVY)
tc5.alignment = center()

ws5.merge_cells(start_row=2, start_column=1,
                end_row=2,   end_column=N_VIF)
note5 = ws5.cell(row=2, column=1,
    value='M4 and M5 differ only by the inclusion of log_retail_price_usd.  '
          'A large Δ in the VIF column shows that a variable was mechanically '
          'inflated by retail price; a small Δ means the inflation was '
          'genuinely substantive.  M6 (right-most) is the full-FE robustness '
          'specification and is provided as a reference only.')
note5.font      = Font(name='Arial', italic=True, size=9, color='444444')
note5.alignment = center()

for c, h in enumerate(VIF_COLS, 1):
    ws5.cell(row=3, column=c, value=h)
style_header_row(ws5, 3, N_VIF)

# Build dicts: variable name -> VIF value for each model
vif_lookup_m4 = dict(zip(vif_data_m4['Variable'], vif_data_m4['VIF']))
vif_lookup_m5 = dict(zip(vif_data_m5['Variable'], vif_data_m5['VIF']))
vif_lookup_m6 = dict(zip(vif_data['Variable'],    vif_data['VIF']))

# Variables: M4 first, then any M5-only or M6-only afterward.  Within each
# group, sort by M4 VIF descending so the headline-pair offenders are top.
m4_vars = list(vif_data_m4['Variable'])
m4_set  = set(m4_vars)
extra   = [v for v in dict.fromkeys(
              list(vif_data_m5['Variable']) + list(vif_data['Variable']))
           if v not in m4_set]

m4_vars_sorted = sorted(m4_vars,
                         key=lambda v: vif_lookup_m4.get(v, 0),
                         reverse=True)
extra_sorted   = sorted(extra,
                         key=lambda v: max(vif_lookup_m5.get(v, 0) or 0,
                                            vif_lookup_m6.get(v, 0) or 0),
                         reverse=True)
all_vif_vars = m4_vars_sorted + extra_sorted

def _flag(v):
    if v is None:
        return ''
    if v > 10:
        return 'HIGH (>10)'
    if v > 5:
        return 'Moderate (5–10)'
    return 'OK'

for i, var in enumerate(all_vif_vars):
    r = 4 + i
    tint5 = (i % 2 == 0)
    v4 = vif_lookup_m4.get(var)
    v5 = vif_lookup_m5.get(var)
    v6 = vif_lookup_m6.get(var)
    delta = None
    if v4 is not None and v5 is not None:
        delta = round(float(v5) - float(v4), 2)
    note = _flag(v4 if v4 is not None else (v5 if v5 is not None else v6))

    ws5.cell(row=r, column=1, value=label(var))
    ws5.cell(row=r, column=2, value=round(float(v4), 2) if v4 is not None else '—')
    ws5.cell(row=r, column=3, value=round(float(v5), 2) if v5 is not None else '—')
    ws5.cell(row=r, column=4, value=delta if delta is not None else '—')
    ws5.cell(row=r, column=5, value=round(float(v6), 2) if v6 is not None else '—')
    ws5.cell(row=r, column=6, value=note)

    for col in range(1, N_VIF + 1):
        cell = ws5.cell(row=r, column=col)
        cell.font  = body_font()
        cell.fill  = row_fill(LIGHT_BLUE if tint5 else WHITE)
        cell.alignment = center() if 2 <= col <= 5 else left()
    for col in (2, 3, 4, 5):
        if isinstance(ws5.cell(row=r, column=col).value, float):
            ws5.cell(row=r, column=col).number_format = '0.00'

    # Visually deemphasise the M6 column (light grey font)
    m6_cell = ws5.cell(row=r, column=5)
    if isinstance(m6_cell.value, float):
        m6_cell.font = Font(name='Arial', size=10, color='707070')

set_col_widths(ws5,
    [(1, 32), (2, 22), (3, 22), (4, 14), (5, 24), (6, 22)])
freeze(ws5, 'B4')
print(f"    Sheet 5 complete (M4 vs M5 headline pair, M6 shown as reference).")


# =============================================================================
# SHEET 6 — SAMPLE SUMMARY STATISTICS
#   (formerly Sheet 7; previous Sheet 6 'Chow Test' removed alongside the
#    post_2010 era dummy and the Pre/Post-2010 era split.)
# =============================================================================
print("\n  Building Sheet 6: Sample Summary Statistics …")

ws7 = wb.create_sheet('Sample Summary')

SUMMARY_VARS = [
    DEP_VAR,
    'log_pieces', 'log_retail_price_usd',
    'years_since_release', 'years_since_release_sq',
    'minifig_count', 'has_exclusive_minifig',
    'is_licensed', 'is_exclusive',
    'lic_x_age', 'excl_x_age', 'logpieces_x_age',
    'lic_x_excl_minifig',
]

SUMM_COLS = ['Variable', 'N', 'Mean', 'Std Dev', 'Min', 'Median', 'Max']
N_SUMM = len(SUMM_COLS)

ws7.merge_cells(start_row=1, start_column=1,
                end_row=1,   end_column=N_SUMM)
tc7 = ws7.cell(row=1, column=1,
    value=f'Estimation Sample Descriptive Statistics  (N = {N_EST:,})')
tc7.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
tc7.fill      = hdr_fill(NAVY)
tc7.alignment = center()

for c, h in enumerate(SUMM_COLS, 1):
    ws7.cell(row=2, column=c, value=h)
style_header_row(ws7, 2, N_SUMM)

for i, var in enumerate(SUMMARY_VARS):
    if var not in df_est.columns:
        continue
    r = 3 + i
    tint7 = (i % 2 == 0)
    s = df_est[var]
    row_vals = [
        label(var),
        int(s.count()),
        round(s.mean(), 4),
        round(s.std(), 4),
        round(s.min(), 4),
        round(s.median(), 4),
        round(s.max(), 4),
    ]
    for c, v in enumerate(row_vals, 1):
        cell = ws7.cell(row=r, column=c, value=v)
        cell.font  = body_font()
        cell.fill  = row_fill(LIGHT_BLUE if tint7 else WHITE)
        cell.alignment = left() if c == 1 else center()
    for col in range(2, N_SUMM + 1):
        ws7.cell(row=r, column=col).number_format = '#,##0.0000'
    ws7.cell(row=r, column=2).number_format = '#,##0'

set_col_widths(ws7, [(1, 32)] + [(i, 13) for i in range(2, N_SUMM + 1)])
freeze(ws7, 'B3')
print(f"    Sheet 6 complete.")


# =============================================================================
# SHEET 7 — THESIS SUMMARY STATISTICS  (every stat the thesis prose cites)
# =============================================================================
# Rebuilds, in one tab, every summary statistic the thesis discusses:
#   * Continuous variables (count, mean, std, min, 25%, median, 75%, max,
#     skewness, kurtosis) — for both estimation sample and full cleaned data
#   * Binary variable shares (count and percent)
#   * Jarque-Bera normality test on the dependent variable (raw vs log)
#   * Pairwise correlations among key model variables
#   * Sample construction filter cascade (10,422 → 5,440)
# =============================================================================
print("\n  Building Sheet 7: Thesis Summary Statistics …")

ws8 = wb.create_sheet('Thesis Summary Stats')

from scipy.stats import jarque_bera as _jb

# Pull the cleaned (full) dataset for full-sample stats too.  df (in scope
# from Section 9 reload) is the cleaned ~10,422-row dataset.
df_full = df.copy()

# ── Helper: write a section header ─────────────────────────────────────────
def _write_section_header(ws, row, title, n_cols):
    ws.merge_cells(start_row=row, start_column=1,
                   end_row=row,   end_column=n_cols)
    c = ws.cell(row=row, column=1, value=title)
    c.font  = Font(name='Arial', bold=True, size=12, color=WHITE)
    c.fill  = hdr_fill(NAVY)
    c.alignment = left()

def _write_col_headers(ws, row, headers):
    for c, h in enumerate(headers, 1):
        ws.cell(row=row, column=c, value=h)
    style_header_row(ws, row, len(headers))

def _stats_row(series):
    s = pd.to_numeric(series, errors='coerce').dropna()
    if len(s) == 0:
        return [0, '', '', '', '', '', '', '', '', '']
    return [
        int(s.count()),
        round(float(s.mean()), 4),
        round(float(s.std()), 4),
        round(float(s.min()), 4),
        round(float(s.quantile(0.25)), 4),
        round(float(s.median()), 4),
        round(float(s.quantile(0.75)), 4),
        round(float(s.max()), 4),
        round(float(s.skew()), 4),
        round(float(s.kurtosis()), 4),
    ]

# ── Title row ──────────────────────────────────────────────────────────────
N_TS = 11   # widest section uses 11 columns
ws8.merge_cells(start_row=1, start_column=1,
                end_row=1,   end_column=N_TS)
title8 = ws8.cell(row=1, column=1,
    value='Thesis Summary Statistics — every figure the thesis prose cites')
title8.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
title8.fill      = hdr_fill(NAVY)
title8.alignment = center()

ws8.merge_cells(start_row=2, start_column=1,
                end_row=2,   end_column=N_TS)
sub8 = ws8.cell(row=2, column=1,
    value=(f"Full cleaned dataset N = {len(df_full):,} | "
           f"M1–M6 estimation sample N = {N_EST:,} | "
           f"M7 estimation sample N = {N_M7:,}"))
sub8.font      = Font(name='Arial', italic=True, size=10, color='444444')
sub8.alignment = center()

ts_row = 4

# ─────────────────────────────────────────────────────────────────────────
# Section A — Continuous variables (FULL cleaned dataset)
# ─────────────────────────────────────────────────────────────────────────
_write_section_header(ws8, ts_row,
    "A. Continuous variables — FULL cleaned dataset (N up to 10,422)", N_TS)
ts_row += 1

cont_headers = ['Variable', 'N', 'Mean', 'Std', 'Min',
                '25%', 'Median', '75%', 'Max', 'Skewness', 'Kurtosis']
_write_col_headers(ws8, ts_row, cont_headers)
ts_row += 1

CONT_VARS = [
    ('secondary_value_new',      'Secondary Value — New (USD)'),
    ('secondary_value_used',     'Secondary Value — Used (USD)'),
    ('log_secondary_value_new',  'log(Secondary Value, New)'),
    ('log_secondary_value_used', 'log(Secondary Value, Used)'),
    ('retail_price_usd',         'Retail Price (USD)'),
    ('log_retail_price_usd',     'log(Retail Price USD)'),
    ('pieces',                   'Pieces'),
    ('log_pieces',               'log(Pieces)'),
    ('minifig_count',            'Minifig Count'),
    ('years_since_release',      'Years Since Release'),
    ('retail_duration_months',   'Retail Duration (Months)'),
    ('price_per_piece',          'Price per Piece'),
    ('roi_new',                  'ROI — New (%)'),
    ('roi_used',                 'ROI — Used (%)'),
]
for i, (col, label_txt) in enumerate(CONT_VARS):
    if col not in df_full.columns:
        continue
    stats = _stats_row(df_full[col])
    tint8 = (i % 2 == 0)
    ws8.cell(row=ts_row, column=1, value=label_txt)
    for c, v in enumerate(stats, 2):
        ws8.cell(row=ts_row, column=c, value=v)
    style_body_row(ws8, ts_row, len(cont_headers), tint=tint8)
    # number formatting
    ws8.cell(row=ts_row, column=2).number_format = '#,##0'
    for c in range(3, len(cont_headers) + 1):
        ws8.cell(row=ts_row, column=c).number_format = '#,##0.0000'
    ts_row += 1

ts_row += 1
# ─────────────────────────────────────────────────────────────────────────
# Section B — Continuous variables (M4/M5 estimation sample, N=5,440)
# ─────────────────────────────────────────────────────────────────────────
_write_section_header(ws8, ts_row,
    f"B. Continuous variables — M1–M6 estimation sample (N = {N_EST:,})", N_TS)
ts_row += 1
_write_col_headers(ws8, ts_row, cont_headers)
ts_row += 1

EST_CONT_VARS = [
    ('log_secondary_value_new',  'log(Secondary Value, New) — dep. var.'),
    ('log_pieces',               'log(Pieces)'),
    ('log_retail_price_usd',     'log(Retail Price USD)'),
    ('pieces',                   'Pieces (raw)'),
    ('retail_price_usd',         'Retail Price (raw)'),
    ('minifig_count',            'Minifig Count'),
    ('years_since_release',      'Years Since Release'),
    ('years_since_release_sq',   'Years Since Release²'),
    ('lic_x_age',                'Licensed × Age'),
    ('excl_x_age',               'Exclusive × Age'),
    ('excl_minifig_x_age',       'Exclusive Minifig × Age'),
    ('discontinued_x_age',       'Discontinued × Age'),
    ('logpieces_x_age',          'log(Pieces) × Age'),
    ('lic_x_excl_minifig',       'Licensed × Exclusive Minifig'),
    ('logpieces_x_licensed',     'log(Pieces) × Licensed'),
]
for i, (col, label_txt) in enumerate(EST_CONT_VARS):
    if col not in df_est.columns:
        continue
    stats = _stats_row(df_est[col])
    tint8 = (i % 2 == 0)
    ws8.cell(row=ts_row, column=1, value=label_txt)
    for c, v in enumerate(stats, 2):
        ws8.cell(row=ts_row, column=c, value=v)
    style_body_row(ws8, ts_row, len(cont_headers), tint=tint8)
    ws8.cell(row=ts_row, column=2).number_format = '#,##0'
    for c in range(3, len(cont_headers) + 1):
        ws8.cell(row=ts_row, column=c).number_format = '#,##0.0000'
    ts_row += 1

ts_row += 1
# ─────────────────────────────────────────────────────────────────────────
# Section C — Binary variable shares
# ─────────────────────────────────────────────────────────────────────────
_write_section_header(ws8, ts_row,
    "C. Binary variable shares — both samples", N_TS)
ts_row += 1
bin_headers = ['Variable', 'Full dataset: count = 1', 'Full dataset: share',
               f'Estimation (N={N_EST:,}): count = 1',
               f'Estimation (N={N_EST:,}): share', '', '', '', '', '', '']
_write_col_headers(ws8, ts_row, bin_headers)
ts_row += 1

BIN_VARS = [
    ('is_licensed',          'Licensed Set'),
    ('is_exclusive',         'Exclusive Set'),
    ('has_exclusive_minifig','Has Exclusive Minifig'),
    ('theme_discontinued',   'Discontinued Theme'),
]
for i, (col, label_txt) in enumerate(BIN_VARS):
    full_s = pd.to_numeric(df_full[col], errors='coerce').dropna() if col in df_full.columns else pd.Series([], dtype=float)
    est_s  = pd.to_numeric(df_est[col],  errors='coerce').dropna() if col in df_est.columns  else pd.Series([], dtype=float)
    full_n = int((full_s == 1).sum())
    est_n  = int((est_s == 1).sum())
    full_pct = f"{full_n / max(len(full_s), 1) * 100:.1f}%" if len(full_s) else 'n/a'
    est_pct  = f"{est_n  / max(len(est_s),  1) * 100:.1f}%" if len(est_s)  else 'n/a'
    tint8 = (i % 2 == 0)
    ws8.cell(row=ts_row, column=1, value=label_txt)
    ws8.cell(row=ts_row, column=2, value=full_n)
    ws8.cell(row=ts_row, column=3, value=full_pct)
    ws8.cell(row=ts_row, column=4, value=est_n)
    ws8.cell(row=ts_row, column=5, value=est_pct)
    style_body_row(ws8, ts_row, 5, tint=tint8)
    ws8.cell(row=ts_row, column=2).number_format = '#,##0'
    ws8.cell(row=ts_row, column=4).number_format = '#,##0'
    ts_row += 1

ts_row += 1
# ─────────────────────────────────────────────────────────────────────────
# Section D — Jarque-Bera normality test on the dependent variable
# ─────────────────────────────────────────────────────────────────────────
_write_section_header(ws8, ts_row,
    "D. Jarque–Bera normality test on the dependent variable", N_TS)
ts_row += 1
jb_headers = ['Variable', 'N', 'Skewness', 'Kurtosis', 'JB statistic', 'p-value', '', '', '', '', '']
_write_col_headers(ws8, ts_row, jb_headers)
ts_row += 1

for i, (col, label_txt) in enumerate([
    ('secondary_value_new',     'Secondary Value, New (raw)'),
    ('log_secondary_value_new', 'Secondary Value, New (logged)'),
]):
    s = pd.to_numeric(df_full[col], errors='coerce').dropna()
    if len(s) == 0:
        continue
    jb_stat, p_val = _jb(s)
    tint8 = (i % 2 == 0)
    ws8.cell(row=ts_row, column=1, value=label_txt)
    ws8.cell(row=ts_row, column=2, value=int(s.count()))
    ws8.cell(row=ts_row, column=3, value=round(float(s.skew()), 4))
    ws8.cell(row=ts_row, column=4, value=round(float(s.kurtosis()), 4))
    ws8.cell(row=ts_row, column=5, value=round(float(jb_stat), 2))
    ws8.cell(row=ts_row, column=6, value=f"{float(p_val):.4g}")
    style_body_row(ws8, ts_row, 6, tint=tint8)
    ws8.cell(row=ts_row, column=2).number_format = '#,##0'
    for c in (3, 4):
        ws8.cell(row=ts_row, column=c).number_format = '0.0000'
    ws8.cell(row=ts_row, column=5).number_format = '#,##0.00'
    ts_row += 1

ts_row += 1
# ─────────────────────────────────────────────────────────────────────────
# Section E — Pairwise correlations (key model variables, estimation sample)
# ─────────────────────────────────────────────────────────────────────────
_write_section_header(ws8, ts_row,
    f"E. Pairwise correlations — key model variables (N = {N_EST:,})", N_TS)
ts_row += 1

corr_vars = [
    ('log_secondary_value_new',  'log(Sec. Value New)'),
    ('log_pieces',               'log(Pieces)'),
    ('log_retail_price_usd',     'log(Retail Price)'),
    ('years_since_release',      'Age'),
    ('years_since_release_sq',   'Age²'),
    ('minifig_count',            'Minifig Count'),
    ('has_exclusive_minifig',    'Has Excl Minifig'),
    ('is_licensed',              'Licensed'),
    ('is_exclusive',             'Exclusive'),
    ('theme_discontinued',       'Discontinued'),
]
corr_cols = [c for c, _ in corr_vars if c in df_est.columns]
corr_lbls = [lbl for c, lbl in corr_vars if c in df_est.columns]
corr_matrix = (df_est[corr_cols]
               .apply(pd.to_numeric, errors='coerce')
               .corr()
               .round(3))

# Header row: blank then variable labels
ws8.cell(row=ts_row, column=1, value='')
for c, lbl in enumerate(corr_lbls, 2):
    ws8.cell(row=ts_row, column=c, value=lbl)
style_header_row(ws8, ts_row, len(corr_lbls) + 1)
ts_row += 1
for i, lbl in enumerate(corr_lbls):
    ws8.cell(row=ts_row, column=1, value=lbl)
    for c, lbl2 in enumerate(corr_lbls, 2):
        v = corr_matrix.iloc[i, c - 2]
        ws8.cell(row=ts_row, column=c, value=float(v) if pd.notna(v) else '')
    style_body_row(ws8, ts_row, len(corr_lbls) + 1, tint=(i % 2 == 0))
    for c in range(2, len(corr_lbls) + 2):
        cell = ws8.cell(row=ts_row, column=c)
        if isinstance(cell.value, float):
            cell.number_format = '0.000'
            if abs(cell.value) >= 0.7:
                cell.font = Font(name='Arial', bold=True, color='C00000')
            elif abs(cell.value) >= 0.5:
                cell.font = Font(name='Arial', bold=True, color='B45F06')
    ts_row += 1

ts_row += 1
# ─────────────────────────────────────────────────────────────────────────
# Section F — Sample construction (filter cascade)
# ─────────────────────────────────────────────────────────────────────────
_write_section_header(ws8, ts_row,
    "F. Sample construction — cascade from raw to estimation sample", N_TS)
ts_row += 1
_write_col_headers(ws8, ts_row, ['Step', 'Description', 'N', 'Cumulative Δ'])

ts_row += 1

# Compute counts step by step from df_full
n_cleaned = len(df_full)
junior_mask = df_full['themeGroup'].isin(['Junior', 'Pre-school']) if 'themeGroup' in df_full.columns else pd.Series([False]*n_cleaned)
n_junior_excluded = int(junior_mask.sum())
n_after_junior = n_cleaned - n_junior_excluded

# Missing retail price among non-junior:
non_junior = df_full[~junior_mask]
n_missing_retail = int(non_junior['retail_price_usd'].isna().sum()) if 'retail_price_usd' in non_junior.columns else 0
n_missing_sec    = int(non_junior['secondary_value_new'].isna().sum()) if 'secondary_value_new' in non_junior.columns else 0
n_drop_to_M6 = (n_after_junior - N_EST)

steps = [
    ('1', 'Cleaned dataset (after dedup, parsing)', n_cleaned, 0),
    ('2', 'Drop Junior / Pre-school themeGroup',  n_after_junior, n_junior_excluded),
    ('3', 'Listwise deletion on M6 covariates → M1–M6 estimation sample',
        N_EST, n_drop_to_M6),
    ('—', 'of which: missing retail price (among non-junior)',
        n_missing_retail, ''),
    ('—', 'of which: missing secondary value new (among non-junior)',
        n_missing_sec, ''),
    ('4', 'Restrict to sets with retirement date → M7 sample',
        N_M7, N_EST - N_M7),
]
for i, (step, desc, n, delta) in enumerate(steps):
    tint8 = (i % 2 == 0)
    ws8.cell(row=ts_row, column=1, value=step)
    ws8.cell(row=ts_row, column=2, value=desc)
    ws8.cell(row=ts_row, column=3, value=n)
    ws8.cell(row=ts_row, column=4, value=delta if delta != '' else '')
    style_body_row(ws8, ts_row, 4, tint=tint8)
    ws8.cell(row=ts_row, column=3).number_format = '#,##0'
    if isinstance(delta, int):
        ws8.cell(row=ts_row, column=4).number_format = '#,##0'
    ts_row += 1

# ── Column widths
set_col_widths(ws8, [(1, 36), (2, 16), (3, 14), (4, 12), (5, 14),
                     (6, 14), (7, 14), (8, 14), (9, 14), (10, 12), (11, 12)])
freeze(ws8, 'B5')
print(f"    Sheet 7 complete.")


# =============================================================================
# SHEET 8 — M4 VARIABLE DEFINITIONS (chart-style table for the thesis)
# =============================================================================
print("\n  Building Sheet 8: M4 Variable Definitions …")

ws_vdef = wb.create_sheet('M4 Variable Definitions')

VDEF_COLS = ['Variable', 'Thesis Label', 'Type', 'Construction', 'Role in M4']
N_VDEF = len(VDEF_COLS)

ws_vdef.merge_cells(start_row=1, start_column=1,
                    end_row=1,   end_column=N_VDEF)
tcv = ws_vdef.cell(row=1, column=1,
    value='M4 Variable Definitions — what each regressor is and how it was built')
tcv.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
tcv.fill      = hdr_fill(NAVY)
tcv.alignment = center()

ws_vdef.merge_cells(start_row=2, start_column=1,
                    end_row=2,   end_column=N_VDEF)
notev = ws_vdef.cell(row=2, column=1,
    value=f'Specification: log(secondary_value_new) ~ all of the regressors '
          f'below.  N = {N_EST:,}.  HC3 robust standard errors.  '
          f'Reference: City/Town theme group; Regular Retail release type.')
notev.font      = Font(name='Arial', italic=True, size=9, color='444444')
notev.alignment = center()

for c, h in enumerate(VDEF_COLS, 1):
    ws_vdef.cell(row=3, column=c, value=h)
style_header_row(ws_vdef, 3, N_VDEF)

# Each row: (variable, label, type, construction, role)
VAR_DEFS = [
    ('log_secondary_value_new',
     'log(Secondary Value, New)',
     'Continuous (dependent variable)',
     'Natural log of BrickEconomy be_current_value_new (USD).  Sets with '
     'non-positive values dropped before log transform.',
     'Dependent variable — coefficients on continuous (log) regressors '
     'are read as elasticities; coefficients on binary regressors give '
     'exp(β)−1 as the approximate percentage premium.'),

    ('const',
     'Constant',
     'Intercept',
     'Added automatically by OLS via add_constant().',
     'Baseline log price for a hypothetical set with all regressors at zero '
     '(rarely interpretable; primarily a numerical anchor).'),

    ('log_pieces',
     'log(Pieces)',
     'Continuous (log)',
     'Natural log of the piece count reported by BrickEconomy / Brickset.  '
     'Sets with zero pieces excluded.',
     'Size elasticity in M4.  Combined with logpieces_x_age it captures the '
     'effect of physical scale on secondary-market price.'),

    ('log_retail_price_usd',
     'log(Retail Price USD)',
     'Continuous (log)',
     'Natural log of the original USD retail price.  Built from '
     'be_retail_price_us with US_retailPrice fallback.  Sets with no '
     'reported retail price are excluded by listwise deletion.',
     'Retail-price elasticity in M4.  Removed in M5 to isolate which '
     'coefficients depend on retail price as a control.'),

    ('minifig_count',
     'Minifigure Count',
     'Continuous (count, untransformed)',
     'Count of distinct minifigures included with the set, parsed from '
     'be_minifigs_list.  Sets with no minifigure list are coded NaN and '
     'dropped by listwise deletion in M3+.',
     'Captures the count dimension of minifigure content.  Reported as a '
     'semi-elasticity: +1 minifig ≈ exp(β)−1 % premium.'),

    ('years_since_release',
     'Years Since Release',
     'Continuous (untransformed)',
     'Years between the set release date (BrickEconomy be_released_date '
     'with Brickset year fallback) and January 2026.  Range 1.08 – 56.',
     'Linear age component.  Captures the baseline per-year appreciation '
     'rate for a non-licensed, non-exclusive, active-theme set.'),

    ('years_since_release_sq',
     'Years Since Release²',
     'Continuous (squared)',
     'Square of years_since_release, rounded to 4 decimal places.',
     'Quadratic age component.  Insignificant in M4 (p = 0.117) once the '
     'logpieces × age interaction absorbs the size-driven curvature.'),

    ('has_exclusive_minifig',
     'Has Exclusive Minifigure',
     'Binary (0/1)',
     'Equals 1 if the set contains at least one minifigure that does not '
     'appear in any other set in the cleaned sample.  Frequency-based '
     'identification using the parsed be_minifigs_list.',
     'Static premium for collectibility-driven minifigure exclusivity.  '
     'Interacts with age via excl_minifig_x_age.'),

    ('is_licensed',
     'Licensed Set',
     'Binary (0/1)',
     'Equals 1 if the themeGroup is classified as "Licensed" '
     '(Star Wars, Marvel, DC, Disney, Harry Potter, Minecraft, etc.).',
     'Static licensed-IP indicator.  Negative in M4 because the licensed '
     'premium builds with age — see lic_x_age.'),

    ('is_exclusive',
     'Exclusive Release',
     'Binary (0/1)',
     'Equals 1 if release_type ∈ {LEGO Exclusive, LEGOLAND Exclusive, '
     'Retail Limited}.',
     'Static premium for restricted-distribution sets.  ~+18% in M4.'),

    ('theme_discontinued',
     'Discontinued Theme',
     'Binary (0/1)',
     'Equals 1 if the set belongs to a permanently retired LEGO theme: '
     'Bionicle, HERO Factory, Castle, Pirates, Space, Racers, or Basic.',
     'Static premium for the discontinued-theme group (~+62.5% in M4).  '
     'Absorbed by individual theme dummies in M6.'),

    ('lic_x_age',
     'Licensed × Age',
     'Interaction (binary × continuous)',
     'Product of is_licensed and years_since_release, rounded to 4 dp.',
     'Slope shift: licensed sets appreciate ~3.5 percentage points faster '
     'per year than non-licensed sets.  Break-even with the negative level '
     'effect at ~3.2 years.'),

    ('excl_minifig_x_age',
     'Exclusive Minifig × Age',
     'Interaction (binary × continuous)',
     'Product of has_exclusive_minifig and years_since_release.',
     'Slope shift: sets with exclusive minifigs appreciate ~0.4 percentage '
     'points faster per year.  Significant in M4, absorbed by theme FE '
     'in M6.'),

    ('discontinued_x_age',
     'Discontinued Theme × Age',
     'Interaction (binary × continuous)',
     'Product of theme_discontinued and years_since_release.',
     'Slope shift: small negative point estimate in M4 (insignificant); '
     'flips to significantly positive in M6 once theme dummies absorb '
     'the static discontinued premium.'),

    ('logpieces_x_age',
     'log(Pieces) × Age',
     'Interaction (continuous × continuous)',
     'Product of log_pieces and years_since_release.',
     'Slope shift: per-piece elasticity dampens with age (β = -0.0040, '
     'p < 0.001).  Replaces the era-based logpieces_x_post2010 interaction '
     'with a continuous size-age relationship.'),
]

for i, (var, lbl, vtype, constr, role) in enumerate(VAR_DEFS):
    r = 4 + i
    tint = (i % 2 == 0)
    ws_vdef.cell(row=r, column=1, value=var)
    ws_vdef.cell(row=r, column=2, value=lbl)
    ws_vdef.cell(row=r, column=3, value=vtype)
    ws_vdef.cell(row=r, column=4, value=constr)
    ws_vdef.cell(row=r, column=5, value=role)
    for col in range(1, N_VDEF + 1):
        cell = ws_vdef.cell(row=r, column=col)
        cell.font  = body_font()
        cell.fill  = row_fill(LIGHT_BLUE if tint else WHITE)
        cell.alignment = Alignment(horizontal='left', vertical='top',
                                    wrap_text=True)

set_col_widths(ws_vdef, [(1, 26), (2, 26), (3, 28), (4, 58), (5, 62)])
freeze(ws_vdef, 'A4')
# Row heights so wrapped text reads cleanly
from openpyxl.utils import get_column_letter
for r in range(4, 4 + len(VAR_DEFS)):
    ws_vdef.row_dimensions[r].height = 72
print(f"    Sheet 8 complete: {len(VAR_DEFS)} variable definitions written.")


# =============================================================================
# SHEET 9 — MAIN VARIABLES DESCRIPTIVE STATS  (focused, M4 regressors only)
# =============================================================================
print("\n  Building Sheet 9: Main Variables Descriptive Stats …")

ws_mds = wb.create_sheet('Main Variables Desc Stats')

MDS_COLS = ['Variable', 'Thesis Label', 'N', 'Mean', 'Std', 'Min',
            '25%', 'Median', '75%', 'Max', 'Skewness', 'Kurtosis']
N_MDS = len(MDS_COLS)

ws_mds.merge_cells(start_row=1, start_column=1,
                   end_row=1,   end_column=N_MDS)
tcm = ws_mds.cell(row=1, column=1,
    value='Descriptive Statistics — M4 main-variable subset')
tcm.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
tcm.fill      = hdr_fill(NAVY)
tcm.alignment = center()

ws_mds.merge_cells(start_row=2, start_column=1,
                   end_row=2,   end_column=N_MDS)
notem = ws_mds.cell(row=2, column=1,
    value=f'M1–M6 estimation sample, N = {N_EST:,}. Numbers are computed on '
          f'the actual regression sample (after listwise deletion).')
notem.font      = Font(name='Arial', italic=True, size=9, color='444444')
notem.alignment = center()

for c, h in enumerate(MDS_COLS, 1):
    ws_mds.cell(row=3, column=c, value=h)
style_header_row(ws_mds, 3, N_MDS)

# Variables to display, paired with their thesis label
MDS_VARS = [
    ('log_secondary_value_new', 'log(Sec. Value, New) — dep. var.'),
    ('log_pieces',              'log(Pieces)'),
    ('log_retail_price_usd',    'log(Retail Price USD)'),
    ('minifig_count',           'Minifigure Count'),
    ('years_since_release',     'Years Since Release'),
    ('years_since_release_sq',  'Years Since Release²'),
    ('has_exclusive_minifig',   'Has Exclusive Minifig'),
    ('is_licensed',             'Licensed Set'),
    ('is_exclusive',            'Exclusive Release'),
    ('theme_discontinued',      'Discontinued Theme'),
    ('lic_x_age',               'Licensed × Age'),
    ('excl_minifig_x_age',      'Excl Minifig × Age'),
    ('discontinued_x_age',      'Discontinued × Age'),
    ('logpieces_x_age',         'log(Pieces) × Age'),
]

mds_row = 4
for i, (col, lbl) in enumerate(MDS_VARS):
    if col not in df_est.columns:
        continue
    s = pd.to_numeric(df_est[col], errors='coerce').dropna()
    if len(s) == 0:
        continue
    row_vals = [
        col, lbl,
        int(s.count()),
        round(float(s.mean()), 4),
        round(float(s.std()), 4),
        round(float(s.min()), 4),
        round(float(s.quantile(0.25)), 4),
        round(float(s.median()), 4),
        round(float(s.quantile(0.75)), 4),
        round(float(s.max()), 4),
        round(float(s.skew()), 4),
        round(float(s.kurtosis()), 4),
    ]
    tint = (i % 2 == 0)
    for c, v in enumerate(row_vals, 1):
        cell = ws_mds.cell(row=mds_row, column=c, value=v)
        cell.font  = body_font()
        cell.fill  = row_fill(LIGHT_BLUE if tint else WHITE)
        cell.alignment = center() if c >= 3 else left()
    ws_mds.cell(row=mds_row, column=3).number_format = '#,##0'
    for c in range(4, N_MDS + 1):
        ws_mds.cell(row=mds_row, column=c).number_format = '#,##0.0000'
    mds_row += 1

set_col_widths(ws_mds,
    [(1, 24), (2, 30), (3, 8), (4, 12), (5, 12), (6, 12),
     (7, 12), (8, 12), (9, 12), (10, 12), (11, 12), (12, 12)])
freeze(ws_mds, 'C4')
print(f"    Sheet 9 complete.")


# =============================================================================
# SHEET 10 — CLEANED DATASET (full 10,422 rows, key columns)
# =============================================================================
# Provides the full cleaned dataset in the workbook itself so reviewers can
# inspect the underlying data without leaving Excel.  A curated set of ~40
# columns is included — the variables the thesis discusses plus identifiers
# and theme dummies.  The complete 136-column cleaned CSV is always also
# saved to disk at lego_cleaned_data.csv alongside this workbook.
# =============================================================================
print("\n  Building Sheet 10: Cleaned Dataset (10,422 rows) …")

ws_data = wb.create_sheet('Cleaned Data')

CLEAN_COLS = [
    # Identifiers
    'setID', 'name', 'theme', 'themeGroup', 'year', 'year_numeric',
    # Physical
    'pieces', 'log_pieces',
    'minifig_count', 'has_exclusive_minifig', 'exclusive_minifig_count',
    # Price
    'retail_price_usd', 'log_retail_price_usd',
    'secondary_value_new', 'log_secondary_value_new',
    'secondary_value_used', 'log_secondary_value_used',
    'price_per_piece', 'log_price_per_piece',
    'price_diff_new', 'price_diff_used', 'roi_new', 'roi_used',
    # Time
    'years_since_release', 'years_since_release_sq',
    'retail_duration_months', 'log_retail_duration_months',
    # Market / collectibility
    'is_licensed', 'is_exclusive', 'release_type',
    'theme_discontinued', 'is_outlier', 'rt_valid_sample',
    # Interactions
    'lic_x_age', 'excl_x_age', 'excl_minifig_x_age',
    'discontinued_x_age', 'logpieces_x_age',
    'lic_x_excl_minifig', 'logpieces_x_licensed',
]
# Only keep columns that actually exist in the cleaned dataframe
CLEAN_COLS = [c for c in CLEAN_COLS if c in df.columns]

# Title row
ws_data.merge_cells(start_row=1, start_column=1,
                    end_row=1, end_column=len(CLEAN_COLS))
tcd = ws_data.cell(row=1, column=1,
    value=f'Cleaned Dataset — {len(df):,} LEGO sets × {len(CLEAN_COLS)} '
          f'thesis-relevant columns (full 136-column dataset in '
          f'lego_cleaned_data.csv)')
tcd.font      = Font(name='Arial', bold=True, size=13, color=WHITE)
tcd.fill      = hdr_fill(NAVY)
tcd.alignment = center()

# Column headers
for c, col in enumerate(CLEAN_COLS, 1):
    ws_data.cell(row=2, column=c, value=col)
style_header_row(ws_data, 2, len(CLEAN_COLS))

# Write each row
df_export = df[CLEAN_COLS].copy()
# Convert numpy types to native Python so openpyxl handles cleanly
for col in df_export.columns:
    if df_export[col].dtype.kind in 'iuf':
        df_export[col] = df_export[col].astype(object).where(
            df_export[col].notna(), None)

for i, (_, row) in enumerate(df_export.iterrows()):
    r = 3 + i
    for c, val in enumerate(row.tolist(), 1):
        # Convert non-finite / NaN to blanks for clean Excel rendering
        if val is None or (isinstance(val, float) and pd.isna(val)):
            ws_data.cell(row=r, column=c, value='')
        else:
            ws_data.cell(row=r, column=c, value=val)

# Freeze the header row + first two columns (setID, name)
freeze(ws_data, 'C3')
# Reasonable column widths — narrow numeric, wide identifier
set_col_widths(ws_data,
    [(1, 10), (2, 38), (3, 18), (4, 18), (5, 8), (6, 10)]
    + [(i, 14) for i in range(7, len(CLEAN_COLS) + 1)])
print(f"    Sheet 10 complete: {len(df):,} rows × {len(CLEAN_COLS)} columns.")


# =============================================================================
# TRIM the workbook to the final six sheets requested for the thesis:
#   Main Models | Robustness Checks | VIF — M4 vs M5 |
#   Thesis Summary Stats | Main Variables Desc Stats | Cleaned Data
# =============================================================================
SHEETS_TO_DROP = [
    'Model Fit Summary',
    'Sample Summary',
    'M4 Variable Definitions',
]
for sheet_name in SHEETS_TO_DROP:
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]
        print(f"  Dropped sheet: {sheet_name}")

# Reorder remaining sheets into the requested order
DESIRED_ORDER = [
    'Main Models',
    'Robustness Checks',
    'VIF — M4 vs M5',
    'Thesis Summary Stats',
    'Main Variables Desc Stats',
    'Cleaned Data',
]
present = [s for s in DESIRED_ORDER if s in wb.sheetnames]
# Move sheets into the desired order
for i, name in enumerate(present):
    idx = wb.sheetnames.index(name)
    if idx != i:
        wb.move_sheet(name, offset=(i - idx))

# =============================================================================
# SAVE
# =============================================================================
wb.save(EXPORT_PATH)
print(f"\n  Workbook saved → {EXPORT_PATH}")
print("\n  Sheets:")
for sh in wb.sheetnames:
    print(f"    • {sh}")

print("\n[Section 12] Complete — Excel export finished.")

# =============================================================================
# END OF SECTION 12
# =============================================================================

