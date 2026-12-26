import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
AUDIT_FILE = BASE / "audit_trips.csv"
CLEAN_FILE = BASE / "data" / "processed" / "trips_cleaned.csv"
OUTPUT_DIR = BASE / "outputs" / "analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

audit = pd.read_csv(AUDIT_FILE, dtype={"trip_id": "string"})

if audit["trip_id"].duplicated().any():
    raise ValueError("Duplicate IDs in audit_trips.csv")

audit_ids = audit["trip_id"].tolist()
audit_set = set(audit_ids)

results = {}
duplicate_rows = 0

print("Scanning cleaned trips...")

for chunk_number, chunk in enumerate(
    pd.read_csv(CLEAN_FILE, dtype={"trip_id": "string"}, chunksize=200_000),
    start=1
):
    selected = chunk[chunk["trip_id"].isin(audit_set)].copy()

    if selected.empty:
        continue

    for column in [
        "pickup_lat", "pickup_lon",
        "dropoff_lat", "dropoff_lon"
    ]:
        selected[column] = pd.to_numeric(
            selected[column], errors="coerce"
        )

    pickup_inside = (
        selected["pickup_lat"].between(18.00, 18.40) &
        selected["pickup_lon"].between(72.80, 73.20)
    )

    dropoff_inside = (
        selected["dropoff_lat"].between(18.00, 18.40) &
        selected["dropoff_lon"].between(72.80, 73.20)
    )

    identical = (
        (selected["pickup_lat"] == selected["dropoff_lat"]) &
        (selected["pickup_lon"] == selected["dropoff_lon"])
    )

    bad_gps = (~pickup_inside) | (~dropoff_inside) | identical

    for trip_id, bad in zip(selected["trip_id"], bad_gps):
        value = int(bad)

        if trip_id in results:
            duplicate_rows += 1

            if results[trip_id] != value:
                raise ValueError(
                    f"Conflicting GPS classification for {trip_id}"
                )
            continue

        results[trip_id] = value

    if chunk_number % 5 == 0:
        print(
            f"Chunks scanned: {chunk_number} | "
            f"Unique audit IDs matched: {len(results)}"
        )

missing_ids = [trip_id for trip_id in audit_ids if trip_id not in results]

if missing_ids:
    raise ValueError(
        f"{len(missing_ids)} audit IDs missing: {missing_ids[:10]}"
    )

output = pd.DataFrame({
    "id": ["B_" + trip_id for trip_id in audit_ids],
    "value": [results[trip_id] for trip_id in audit_ids]
})

output_file = OUTPUT_DIR / "part_b_gps_audit.csv"
output.to_csv(output_file, index=False)

summary = {
    "audit_trips": len(audit_ids),
    "unique_matched_trips": len(results),
    "repeated_rows_ignored": duplicate_rows,
    "bad_gps": int(output["value"].sum()),
    "good_gps": int((output["value"] == 0).sum()),
    "missing_ids": len(missing_ids),
    "output_file": str(output_file)
}

summary_file = OUTPUT_DIR / "part_b_gps_audit_summary.json"
summary_file.write_text(json.dumps(summary, indent=4))

print("\nPART B GPS AUDIT COMPLETE")
print(json.dumps(summary, indent=4))
print("\nFirst 10 results:")
print(output.head(10).to_string(index=False))
