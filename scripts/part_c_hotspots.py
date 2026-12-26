import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
INPUT = BASE / "data" / "processed" / "trips_cleaned.csv"
OUTPUT = BASE / "outputs" / "analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

grid_counts = Counter()
total_trips = 0
excluded_bad_gps = 0
included_trips = 0

columns = [
    "pickup_lat", "pickup_lon",
    "dropoff_lat", "dropoff_lon"
]

print("Calculating pickup hotspots...")

for chunk_number, chunk in enumerate(
    pd.read_csv(INPUT, usecols=columns, chunksize=200_000),
    start=1
):
    total_trips += len(chunk)

    for col in columns:
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

    pickup_inside = (
        chunk["pickup_lat"].between(18.00, 18.40) &
        chunk["pickup_lon"].between(72.80, 73.20)
    )

    dropoff_inside = (
        chunk["dropoff_lat"].between(18.00, 18.40) &
        chunk["dropoff_lon"].between(72.80, 73.20)
    )

    identical = (
        (chunk["pickup_lat"] == chunk["dropoff_lat"]) &
        (chunk["pickup_lon"] == chunk["dropoff_lon"])
    )

    bad_gps = (~pickup_inside) | (~dropoff_inside) | identical

    excluded_bad_gps += int(bad_gps.sum())

    valid = ~bad_gps
    valid_chunk = chunk.loc[valid]

    if not valid_chunk.empty:
        lat_index = np.floor(
            valid_chunk["pickup_lat"].to_numpy() * 100
        ).astype("int64")

        lon_index = np.floor(
            valid_chunk["pickup_lon"].to_numpy() * 100
        ).astype("int64")

        grid = pd.Series(
            [
                f"{lat}_{lon}"
                for lat, lon in zip(lat_index, lon_index)
            ]
        )

        grid_counts.update(grid.value_counts().to_dict())
        included_trips += len(valid_chunk)

    if chunk_number % 5 == 0:
        print(
            f"Chunks: {chunk_number} | "
            f"Trips processed: {total_trips:,}"
        )

top10 = grid_counts.most_common(10)

if len(top10) != 10:
    raise ValueError("Fewer than 10 valid hotspot grid cells found.")

result = pd.DataFrame({
    "rank": range(1, 11),
    "id": [f"H_{i:02d}" for i in range(1, 11)],
    "value": [grid for grid, count in top10],
    "trip_count": [int(count) for grid, count in top10]
})

result.to_csv(OUTPUT / "part_c_hotspots.csv", index=False)

summary = {
    "total_cleaned_trips": total_trips,
    "excluded_bad_gps": excluded_bad_gps,
    "included_valid_trips": included_trips,
    "unique_grid_cells": len(grid_counts),
    "top_10": result.to_dict(orient="records")
}

(OUTPUT / "part_c_hotspots_summary.json").write_text(
    json.dumps(summary, indent=4)
)

print("\nPART C HOTSPOT RESULTS")
print(result.to_string(index=False))
print("\nSUMMARY")
print(json.dumps({
    "total_cleaned_trips": total_trips,
    "excluded_bad_gps": excluded_bad_gps,
    "included_valid_trips": included_trips,
    "unique_grid_cells": len(grid_counts)
}, indent=4))
