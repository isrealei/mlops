import os
import pandas as pd
import numpy as np
import holidays
import glob
import logging

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
RAW_DIR = "data/raw"

# Folder where the clean output will be saved
PROCESSED_DIR = "data/processed"

# The columns you want to KEEP from the raw file — everything else is dropped
COLUMNS_TO_KEEP = [
    "SETTLEMENT_DATE",
    "SETTLEMENT_PERIOD",
    "ND",                        # National Demand — your TARGET variable
    "TSD",                       # Transmission System Demand — input feature
    "ENGLAND_WALES_DEMAND",      # England & Wales demand — input feature
    "EMBEDDED_WIND_GENERATION",  # Wind generation — input feature
    "EMBEDDED_SOLAR_GENERATION", # Solar generation — input feature
]

# Output file name
OUTPUT_FILE = "demand_features.csv"

#─────────────────step 1: Load a single CSV file ─────────────────
def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Reads one annual CSV file, keeps only the useful columns,
    and does basic type cleanup.
    :param filepath:
    :return:
    """
    log.info(f"Loading raw data from {filepath}")
    df = pd.read_csv(filepath)
    #strip whitespace from column names (sometimes CSVs have hidden spaces)
    df.columns = df.columns.str.strip()
    #check all expected columns exist
    missing = [ c for c in COLUMNS_TO_KEEP if c not in df.columns]
    if missing:
        raise ValueError(
            f"File {filepath} is missing columns: {missing}\n"
            f"Columns found: {list(df.columns)}"
        )
    #Keep only the colums we need
    df = df[COLUMNS_TO_KEEP].copy()
    log.info(f"  → Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df

# ── Step 2: Parse the date and build a proper datetime index ─────────────────
def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts SETTLEMENT_DATE (e.g. '01-JAN-2021') and SETTLEMENT_PERIOD (1–48)
    into a proper hourly datetime column.

    Settlement period logic:
      Period 1  → 00:00
      Period 2  → 00:30
      Period 3  → 01:00
      ...
      Period 47 → 23:00
      Period 48 → 23:30
    """
    log.info("Parsing dates and settlement periods...")

    # Parse the unusual date format — pandas handles '01-JAN-2021' with dayfirst
    df["date_parsed"] = pd.to_datetime(df["SETTLEMENT_DATE"], format="mixed", dayfirst=True)

    # Convert settlement period to minutes offset from midnight
    # Period 1 = 0 minutes, Period 2 = 30 minutes, etc.
    df["minutes_offset"] = (df["SETTLEMENT_PERIOD"] - 1) * 30

    # Build full datetime by adding the offset to the date
    df["datetime"] = df["date_parsed"] + pd.to_timedelta(df["minutes_offset"], unit="m")

    # Drop the helper columns — no longer needed
    df = df.drop(columns=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD",
                           "date_parsed", "minutes_offset"])

    # Put datetime first
    df = df[["datetime"] + [c for c in df.columns if c != "datetime"]]

    log.info(f"  → Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    return df

# ── Step 3: Resample from 30-minute to hourly ─────────────────────────────────
def resample_to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Averages every two 30-minute periods into one hourly reading.
    This aligns the dataset to hourly resolution for modelling.

    Example:
      00:00 + 00:30 → averaged into 00:00 hourly row
      01:00 + 01:30 → averaged into 01:00 hourly row
    """
    log.info("Resampling from 30-minute to hourly...")

    df = df.set_index("datetime")

    # Resample all numeric columns to hourly mean
    df_hourly = df.resample("h").mean()

    # Reset index so datetime becomes a column again
    df_hourly = df_hourly.reset_index()

    rows_before = len(df) * 2  # approximate original count
    log.info(f"  → Resampled to {len(df_hourly):,} hourly rows")
    return df_hourly

# ── Step 4: Handle missing values ─────────────────────────────────────────────
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Checks for missing values and fills small gaps using forward fill.
    Forward fill is correct for time series — it carries the last known
    value forward rather than making up data.

    Gaps larger than 3 consecutive hours are flagged as warnings.
    """
    log.info("Checking for missing values...")

    numeric_cols = ["ND", "TSD", "ENGLAND_WALES_DEMAND",
                    "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION"]

    for col in numeric_cols:
        missing_count = df[col].isna().sum()
        if missing_count > 0:
            log.warning(f"  ⚠ {col}: {missing_count} missing values — forward filling")

            # Flag if any gap is larger than 3 hours (suspicious)
            consecutive_missing = df[col].isna().astype(int)
            max_gap = (consecutive_missing.groupby(
                (consecutive_missing != consecutive_missing.shift()).cumsum()
            ).sum().max())
            if max_gap > 3:
                log.warning(f"  ⚠ {col}: largest gap is {max_gap} hours — check raw data")

            df[col] = df[col].ffill()
        else:
            log.info(f"  ✓ {col}: no missing values")

    return df

# ── Step 5: Add derived time features ─────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates new columns from the datetime index.
    These help the model understand cyclical patterns in demand.

    hour         → 0–23  (demand peaks at ~18:00, troughs at ~03:00)
    day_of_week  → 0=Monday, 6=Sunday (weekends have lower demand)
    month        → 1–12  (winter demand much higher than summer)
    is_uk_holiday → 0 or 1 (bank holidays behave like Sundays)
    """
    log.info("Adding derived time features...")

    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek   # 0=Monday, 6=Sunday
    df["month"] = df["datetime"].dt.month
    df["year"] = df["datetime"].dt.year

    # UK bank holidays — covers England, Wales and Scotland
    uk_holidays = holidays.UK(years=range(2020, 2025))
    df["is_uk_holiday"] = df["datetime"].dt.date.astype("datetime64[ns]").isin(
        pd.to_datetime(list(uk_holidays.keys()))
    ).astype(int)

    holiday_count = df["is_uk_holiday"].sum()
    log.info(f"  → Added hour, day_of_week, month, year, is_uk_holiday")
    log.info(f"  → {holiday_count:,} hourly rows fall on UK bank holidays")

    return df

# ── Step 6: Final validation ───────────────────────────────────────────────────

def validate_output(df: pd.DataFrame) -> None:
    """
    Runs basic sanity checks on the final cleaned dataset.
    Raises an error if something looks wrong so you catch it
    before it corrupts your model training.
    """
    log.info("Running validation checks...")

    # Check no nulls remain
    null_counts = df.isnull().sum()
    if null_counts.any():
        raise ValueError(f"Null values remain after cleaning:\n{null_counts[null_counts > 0]}")

    # Check ND is within realistic range (MW)
    # GB demand is typically 15,000–60,000 MW
    nd_min = df["ND"].min()
    nd_max = df["ND"].max()
    if nd_min < 5000 or nd_max > 70000:
        log.warning(f"  ⚠ ND range looks unusual: min={nd_min:.0f} max={nd_max:.0f} MW")
    else:
        log.info(f"  ✓ ND range looks healthy: min={nd_min:.0f} max={nd_max:.0f} MW")

    # Check datetime is sorted and has no duplicates
    if not df["datetime"].is_monotonic_increasing:
        raise ValueError("datetime column is not sorted — check raw file ordering")

    dupes = df["datetime"].duplicated().sum()
    if dupes > 0:
        raise ValueError(f"{dupes} duplicate timestamps found — check raw files overlap")

    # Check expected row count (5 years × 365.25 days × 24 hours ≈ 43,800)
    expected_min = 40000
    expected_max = 45000
    if not (expected_min <= len(df) <= expected_max):
        log.warning(f"  ⚠ Row count {len(df):,} outside expected range "
                    f"{expected_min:,}–{expected_max:,}")
    else:
        log.info(f"  ✓ Row count {len(df):,} looks correct")

    log.info("  ✓ All validation checks passed")

# ── Main pipeline ──────────────────────────────────────────────────────────────
def run_pipeline():
    """
    Runs all steps in sequence.
    Reads all CSVs in data/raw/, processes them, and writes
    the final clean file to data/processed/demand_features.csv
    """
    log.info("=" * 60)
    log.info("MLOps Phase 2 — Data Ingestion & Cleaning Pipeline")
    log.info("=" * 60)

    # Create output directory if it doesn't exist
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Find all CSV files in the raw directory
    csv_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{RAW_DIR}'. "
            f"Make sure your downloaded files are in that folder."
        )

    log.info(f"Found {len(csv_files)} CSV files: {[os.path.basename(f) for f in csv_files]}")

    # ── Process each file individually then combine ────────────────────────
    all_dataframes = []

    for filepath in csv_files:
        # Step 1: Load
        df = load_raw_data(filepath)

        # Step 2: Parse datetime
        df = parse_datetime(df)

        # Step 3: Resample to hourly
        df = resample_to_hourly(df)

        all_dataframes.append(df)

    # ── Combine all years into one dataframe ───────────────────────────────
    log.info("Combining all years into one dataset...")
    df_combined = pd.concat(all_dataframes, ignore_index=True)
    df_combined = df_combined.sort_values("datetime").reset_index(drop=True)
    log.info(f"  → Combined shape: {df_combined.shape}")

    # Step 4: Handle missing values (on combined dataset)
    df_combined = handle_missing_values(df_combined)

    # Step 5: Add time features (on combined dataset)
    df_combined = add_time_features(df_combined)

    # Step 6: Validate
    validate_output(df_combined)

    # ── Save output ────────────────────────────────────────────────────────
    output_path = os.path.join(PROCESSED_DIR, OUTPUT_FILE)
    df_combined.to_csv(output_path, index=False)

    log.info("=" * 60)
    log.info(f"✅ Clean dataset saved to: {output_path}")
    log.info(f"   Rows: {len(df_combined):,}")
    log.info(f"   Columns: {list(df_combined.columns)}")
    log.info(f"   Date range: {df_combined['datetime'].min()} → {df_combined['datetime'].max()}")
    log.info("=" * 60)
    log.info("Phase 2 complete. Ready for Phase 3 — Model Training.")

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_pipeline()