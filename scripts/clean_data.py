
import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "trips.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT = OUTPUT_DIR / "trips_cleaned.csv"
DB_PATH = OUTPUT_DIR / "dedup_index.sqlite"

CHUNK_SIZE = 100_000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if OUTPUT.exists():
    OUTPUT.unlink()

if DB_PATH.exists():
    DB_PATH.unlink()

print("Starting Metro Mobility data cleaning...")

# --------------------------------------------------
# Global exact duplicate detection
# Uses SQLite so duplicates across chunks are caught.
# --------------------------------------------------

connection = sqlite3.connect(DB_PATH)

connection.execute("""
CREATE TABLE seen (
    row_hash TEXT PRIMARY KEY
)
""")

connection.execute("""
CREATE TEMP TABLE batch (
    row_hash TEXT PRIMARY KEY
)
""")

# --------------------------------------------------
# Timestamp parser
# --------------------------------------------------

def parse_timestamps(series):
    s = series.astype("string").str.strip()

    result = pd.Series(
        pd.NaT,
        index=s.index,
        dtype="datetime64[ns, UTC]"
    )

    formats = [
        (
            r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$",
            "%Y-%m-%d %H:%M:%S"
        ),
        (
            r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$",
            "%d/%m/%Y %H:%M"
        ),
        (
            r"^[A-Za-z]{3} \d{1,2}, \d{4} \d{2}:\d{2} [AP]M$",
            "%b %d, %Y %I:%M %p"
        ),
        (
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$",
            "%Y-%m-%dT%H:%M:%SZ"
        )
    ]

    matched = pd.Series(False, index=s.index)

    for pattern, date_format in formats:
        mask = s.str.match(pattern, na=False)
        matched |= mask

        if mask.any():
            result.loc[mask] = pd.to_datetime(
                s.loc[mask],
                format=date_format,
                errors="coerce",
                utc=True
            )

    if (s.notna() & ~matched).any():
        examples = s.loc[s.notna() & ~matched].head(5).tolist()
        raise ValueError(
            f"Unrecognized timestamp formats: {examples}"
        )

    if result[s.notna()].isna().any():
        raise ValueError("Some non-empty timestamps could not be parsed.")

    return result

# --------------------------------------------------
# Payment type normalization
# --------------------------------------------------

payment_mapping = {
    "cash": "Cash",
    "csh": "Cash",
    "card": "Card",
    "crd": "Card",
    "creditcard": "Card",
    "wallet": "Wallet",
    "wlt": "Wallet",
    "ewallet": "Wallet"
}

# --------------------------------------------------
# Process CSV in chunks
# --------------------------------------------------

first_chunk = True
total_rows = 0
duplicate_rows = 0
written_rows = 0

try:
    for chunk_number, chunk in enumerate(
        pd.read_csv(
            INPUT,
            dtype=str,
            keep_default_na=False,
            chunksize=CHUNK_SIZE
        ),
        start=1
    ):

        original_count = len(chunk)
        total_rows += original_count

        # Hash original raw rows before cleaning.
        # This ensures duplicate detection uses exact
        # original records, including their original text.
        row_hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        ).map(lambda x: f"{x:016x}")

        # Keep only one copy inside the current chunk.
        unique_mask = ~row_hashes.duplicated()
        unique_hashes = row_hashes[unique_mask]

        connection.execute("DELETE FROM batch")

        connection.executemany(
            "INSERT OR IGNORE INTO batch VALUES (?)",
            [(h,) for h in unique_hashes]
        )

        # Find hashes not encountered in previous chunks.
        new_hashes = pd.read_sql_query(
            """
            SELECT b.row_hash
            FROM batch b
            LEFT JOIN seen s
            ON b.row_hash = s.row_hash
            WHERE s.row_hash IS NULL
            """,
            connection
        )["row_hash"]

        new_hash_set = set(new_hashes)

        # Preserve only globally unique records.
        keep_mask = unique_mask & row_hashes.isin(new_hash_set)
        chunk = chunk.loc[keep_mask].copy()

        duplicate_rows += original_count - len(chunk)

        # Register this batch's hashes globally.
        connection.execute("""
            INSERT OR IGNORE INTO seen
            SELECT row_hash FROM batch
        """)
        connection.commit()

        if chunk.empty:
            continue

        # --------------------------------------------------
        # Official missing-value rules
        # --------------------------------------------------

        chunk = chunk.replace(
            ["", "N/A", "?", "--"],
            np.nan
        )

        # --------------------------------------------------
        # Convert numeric columns
        # --------------------------------------------------

        numeric_columns = [
            "pickup_lat",
            "pickup_lon",
            "dropoff_lat",
            "dropoff_lon",
            "distance_km",
            "duration_min",
            "fare"
        ]

        for column in numeric_columns:
            chunk[column] = pd.to_numeric(
                chunk[column],
                errors="coerce"
            )

        # --------------------------------------------------
        # Fare correction
        # --------------------------------------------------

        fare_mask = (
            chunk["fare"].notna()
            & (chunk["fare"] < 20)
        )

        chunk.loc[fare_mask, "fare"] *= 100

        # --------------------------------------------------
        # Payment normalization
        # --------------------------------------------------

        normalized_payment = (
            chunk["payment_type"]
            .astype("string")
            .str.lower()
            .str.replace(r"[^a-z]", "", regex=True)
        )

        chunk["payment_type"] = (
            normalized_payment.map(payment_mapping)
        )

        # --------------------------------------------------
        # Correct swapped GPS coordinates
        # --------------------------------------------------

        swapped = chunk["pickup_lat"] > 60

        for lat_col, lon_col in [
            ("pickup_lat", "pickup_lon"),
            ("dropoff_lat", "dropoff_lon")
        ]:
            old_lat = chunk.loc[swapped, lat_col].copy()

            chunk.loc[swapped, lat_col] = (
                chunk.loc[swapped, lon_col].values
            )

            chunk.loc[swapped, lon_col] = old_lat.values

        # --------------------------------------------------
        # Parse all timestamp formats
        # --------------------------------------------------

        pickup = parse_timestamps(chunk["pickup_time"])
        dropoff = parse_timestamps(chunk["dropoff_time"])

        chunk["pickup_time"] = pickup
        chunk["dropoff_time"] = dropoff

        # Duration must come from timestamps.
        chunk["trip_duration_min"] = (
            (dropoff - pickup).dt.total_seconds() / 60
        )

        # --------------------------------------------------
        # Save timestamps in a consistent format
        # --------------------------------------------------

        chunk["pickup_time"] = (
            pickup.dt.strftime("%Y-%m-%d %H:%M:%S")
        )

        chunk["dropoff_time"] = (
            dropoff.dt.strftime("%Y-%m-%d %H:%M:%S")
        )

        # --------------------------------------------------
        # Save cleaned chunk
        # --------------------------------------------------

        chunk.to_csv(
            OUTPUT,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False
        written_rows += len(chunk)

        print(
            f"Chunk {chunk_number}: "
            f"read {total_rows:,} | "
            f"kept {written_rows:,} | "
            f"duplicates {duplicate_rows:,}"
        )

finally:
    connection.close()

print("\n========== CLEANING SUMMARY ==========")
print(f"Original rows:    {total_rows:,}")
print(f"Duplicate rows:   {duplicate_rows:,}")
print(f"Cleaned rows:     {written_rows:,}")
print(f"Output:           {OUTPUT}")
print("======================================")
