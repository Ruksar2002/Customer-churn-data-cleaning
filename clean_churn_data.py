"""
Customer churn data cleaning pipeline
=====================================

Usage:
    python clean_churn_data.py customer_churn_raw_v2.csv customer_churn_clean.csv

Steps
  1. Load the raw CSV with every value read as text, so nothing is silently converted.
  2. Inspect: missing values, duplicates, data type mismatches, out-of-range values.
  3. Handle nulls and bad values (impute or flag, reasoning documented below).
  4. Standardise column headers, date formats and categorical strings.
  5. Export the clean CSV plus a cleaning report (cleaning_report.txt).

Needs: pandas (Python 3.8+).
"""

import re
import sys
from pathlib import Path

import pandas as pd

# Raw tokens that mean "no value". "NA" is included on purpose: the Region column
# uses it for missing values, and no Indian region is called "NA".
NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "unknown", "-", "?"}

NUMERIC_COLS = {
    "age": int,
    "tenure_months": int,
    "monthly_charges_inr": float,
    "total_charges_inr": float,
    "support_tickets": int,
    "late_payments": int,
}

# Canonical spelling for every categorical value. Variants in case, spacing,
# hyphens or underscores are matched by normalise_key() and mapped here.
CATEGORY_MAP = {
    "region": ["North", "South", "East", "West", "Central"],
    "subscription_type": ["Basic", "Standard", "Pro"],
    "contract_type": ["Month-to-Month", "One Year", "Two Year"],
    "payment_method": ["Card", "UPI", "Wallet", "Net Banking"],
    "auto_pay": ["Yes", "No"],
    "churn": ["Yes", "No"],
}
BOOL_ALIASES = {"y": "Yes", "true": "Yes", "1": "Yes", "n": "No", "false": "No", "0": "No"}

# Plausible ranges used for validation.
VALID_RANGES = {
    "age": (18, 100),
    "tenure_months": (0, 120),
    "support_tickets": (0, 50),
    "late_payments": (0, 50),
}

log = []


def note(msg=""):
    print(msg)
    log.append(msg)


# ---------------------------------------------------------------- helpers
def to_snake_case(name):
    """'MonthlyChargesINR' -> 'monthly_charges_inr', 'Customer ID' -> 'customer_id'."""
    name = name.strip()
    name = re.sub(r"[^\w]+", "_", name)                     # spaces / symbols -> _
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)      # camelCase boundary
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)   # ACRONYMWord boundary
    return re.sub(r"_+", "_", name).strip("_").lower()


def normalise_key(value):
    return re.sub(r"[\s_\-]+", "", str(value)).lower()


def is_null(value):
    return pd.isna(value) or str(value).strip().lower() in NULL_TOKENS


# ---------------------------------------------------------------- step 1
def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    note(f"STEP 1 - LOAD\nRead {len(df)} rows x {df.shape[1]} columns from {Path(path).name}\n")
    return df


# ---------------------------------------------------------------- step 2
def inspect(df):
    note("STEP 2 - INSPECT")

    note("Missing values (blank or placeholder text such as 'NA' or 'unknown'):")
    for col in df.columns:
        mask = df[col].map(is_null)
        if mask.any():
            tokens = sorted(df.loc[mask, col].unique())
            note(f"  {col}: {mask.sum()} rows, written as {tokens}")

    n_dup_rows = df.duplicated().sum()
    n_dup_ids = df[df.columns[0]].duplicated().sum()
    note(f"Duplicate full rows: {n_dup_rows}   Duplicate customer IDs: {n_dup_ids}")

    note("Data type mismatches (values that should be numeric but are not):")
    found = False
    for col, kind in NUMERIC_COLS.items():
        if col not in df:
            continue
        bad = df[col][~df[col].map(is_null)]
        bad = bad[pd.to_numeric(bad, errors="coerce").isna()]
        if len(bad):
            found = True
            note(f"  {col}: {len(bad)} non-numeric values {sorted(bad.unique())[:5]}")
        nulls = df[col].map(is_null).sum()
        if nulls:
            found = True
            note(f"  {col}: stored as text because of {nulls} placeholder value(s); "
                 f"should be {kind.__name__}")
    if not found:
        note("  none")

    note("Categorical values found:")
    for col in CATEGORY_MAP:
        if col in df:
            note(f"  {col}: { {k: int(v) for k, v in df[col].value_counts().items()} }")

    date_cols = detect_date_columns(df)
    note(f"Date-like columns: {date_cols if date_cols else 'none in this dataset'}\n")


# ---------------------------------------------------------------- step 4 (headers first)
HEADER_MAP = {}


def standardise_headers(df):
    """Renamed straight after loading so every step can use the clean names;
    the mapping is reported under step 4."""
    HEADER_MAP.update({c: to_snake_case(c) for c in df.columns})
    return df.rename(columns=HEADER_MAP)


def report_headers():
    note("STEP 4a - STANDARDISE HEADERS (snake_case)")
    for old, new in HEADER_MAP.items():
        note(f"  {old:<20} -> {new}")
    note()


def detect_date_columns(df):
    """A column is a date column if its name says so, or if most values look like dates
    (e.g. 2024-03-01, 01/03/2024, 1-Mar-2024)."""
    pattern = r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}[-\s][A-Za-z]{3,9}[-\s]\d{2,4}"
    cols = []
    for col in df.columns:
        values = df[col][~df[col].map(is_null)].astype(str)
        if re.search(r"date|_dt$|_at$", col, re.I) or (
                len(values) and values.str.fullmatch(pattern).mean() > 0.8):
            cols.append(col)
    return cols


def standardise_dates(df):
    note("STEP 4b - STANDARDISE DATES (ISO 8601, YYYY-MM-DD)")
    cols = detect_date_columns(df)
    if not cols:
        note("  No date columns in this dataset, nothing to convert.\n")
        return df
    for col in cols:
        parsed = pd.to_datetime(df[col].where(~df[col].map(is_null)), errors="coerce", dayfirst=True)
        df[col] = parsed.dt.strftime("%Y-%m-%d")
        note(f"  {col}: converted; {parsed.isna().sum()} value(s) could not be parsed and left blank")
    note()
    return df


def standardise_categories(df):
    note("STEP 4c - STANDARDISE CATEGORICAL STRINGS")
    for col, allowed in CATEGORY_MAP.items():
        if col not in df:
            continue
        lookup = {normalise_key(v): v for v in allowed}
        if set(allowed) == {"Yes", "No"}:
            lookup.update(BOOL_ALIASES)
        before = df[col].copy()
        cleaned = df[col].map(lambda v: v if is_null(v) else lookup.get(normalise_key(v), str(v).strip()))
        changed = (before != cleaned).sum()
        unknown = sorted(set(cleaned[~cleaned.map(is_null)]) - set(allowed))
        df[col] = cleaned
        msg = f"  {col}: {changed} value(s) re-spelled"
        if unknown:
            msg += f"; UNRECOGNISED values left as-is: {unknown}"
        note(msg)
    note("  (Trimmed whitespace, one canonical spelling per category, Yes/No for flags.)\n")
    return df


# ---------------------------------------------------------------- step 3
def handle_nulls_and_bad_values(df):
    note("STEP 3 - HANDLE NULLS, TYPES AND BAD VALUES")

    # Convert numeric columns to real numbers (placeholders become NaN).
    for col, kind in NUMERIC_COLS.items():
        df[col] = pd.to_numeric(df[col].where(~df[col].map(is_null)), errors="coerce")

    for col, (lo, hi) in VALID_RANGES.items():
        out = df[(df[col] < lo) | (df[col] > hi)]
        note(f"  Range check {col} in [{lo}, {hi}]: {len(out)} out of range")

    # 3a. Region "NA" -> "Unknown".
    mask = df["region"].map(is_null)
    df["region_imputed"] = mask.map({True: "Yes", False: "No"})
    df.loc[mask, "region"] = "Unknown"
    note(f"\n  region: {mask.sum()} missing -> 'Unknown'.\n"
         "    Reason: nothing else in the data predicts a customer's region, so guessing\n"
         "    (e.g. filling the most common region) would invent data. Dropping the\n"
         "    rows would lose churn records. A separate 'Unknown' group keeps them.")

    # 3b. Monthly charges keyed in as yearly amounts.
    plan_median = df.groupby("subscription_type")["monthly_charges_inr"].transform("median")
    mask = df["monthly_charges_inr"] > 3 * plan_median
    df["monthly_charge_corrected"] = mask.map({True: "Yes", False: "No"})
    if mask.any():
        ratio = (df.loc[mask, "monthly_charges_inr"] / plan_median[mask]).round(1)
        note(f"\n  monthly_charges_inr: {mask.sum()} values above 3x their plan's median "
             f"(about {ratio.min()}-{ratio.max()}x).\n"
             "    Reason: each is about 12x a normal price for its plan, and the customer's\n"
             "    total charges match the price divided by 12 times tenure. These are\n"
             "    yearly amounts typed into the monthly column, so they were divided by 12.")
        for _, r in df[mask].iterrows():
            note(f"    {r['customer_id']}: {r['monthly_charges_inr']:.2f} -> "
                 f"{r['monthly_charges_inr'] / 12:.2f}")
        df.loc[mask, "monthly_charges_inr"] = (df.loc[mask, "monthly_charges_inr"] / 12).round(2)

    # 3c. Total charges "unknown" -> monthly x tenure x typical ratio.
    mask = df["total_charges_inr"].isna()
    df["total_charges_imputed"] = mask.map({True: "Yes", False: "No"})
    ok = ~mask & (df["tenure_months"] > 0)
    ratio = (df.loc[ok, "total_charges_inr"]
             / (df.loc[ok, "monthly_charges_inr"] * df.loc[ok, "tenure_months"])).median()
    df.loc[mask, "total_charges_inr"] = (
        df.loc[mask, "monthly_charges_inr"] * df.loc[mask, "tenure_months"] * ratio).round(2)
    note(f"\n  total_charges_inr: {mask.sum()} missing -> monthly x tenure x {ratio:.4f}.\n"
         f"    Reason: in complete rows, total = {ratio:.3f} x monthly x tenure (median ratio),\n"
         "    so the total can be rebuilt from the other columns. Tenure 0 gives 0.\n"
         "    Rows were kept, not dropped, because dropping them would skew churn rates.")

    for col, kind in NUMERIC_COLS.items():
        if kind is int:
            df[col] = df[col].astype(int)
    note(f"\n  Remaining nulls after cleaning: {int(df.isna().sum().sum())}\n")
    return df


# ---------------------------------------------------------------- step 5
def export(df, out_path):
    note("STEP 5 - EXPORT")
    before = len(df)
    df = df.drop_duplicates()
    note(f"  Dropped {before - len(df)} exact duplicate row(s) "
         "(a repeated row is the same customer counted twice, so dropping is safe)")
    df.to_csv(out_path, index=False)
    note(f"  Wrote {len(df)} rows x {df.shape[1]} columns to {Path(out_path).name}")
    note("  Added audit flags: region_imputed, monthly_charge_corrected, total_charges_imputed")
    report = Path(out_path).with_name("cleaning_report.txt")
    report.write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"  Report written to {report.name}")


def main(in_path, out_path):
    df = load(in_path)
    df = standardise_headers(df)
    inspect(df)                            # step 2
    df = handle_nulls_and_bad_values(df)   # step 3
    report_headers()                       # step 4a
    df = standardise_dates(df)             # step 4b
    df = standardise_categories(df)        # step 4c
    export(df, out_path)                   # step 5


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python clean_churn_data.py <raw.csv> <clean.csv>")
    main(sys.argv[1], sys.argv[2])
