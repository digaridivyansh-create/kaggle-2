
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "trips_cleaned.csv"

CITY_LAT_MIN, CITY_LAT_MAX = 18.00, 18.40
CITY_LON_MIN, CITY_LON_MAX = 72.80, 73.20

total = 0
invalid_pickup = 0
invalid_dropoff = 0
swapped_remaining = 0
low_fares = 0
missing_fares = 0
bad_gps = 0
identical_gps = 0
outside_gps = 0
negative_duration = 0
zero_duration = 0
missing_zone = 0
missing_driver = 0

for df in pd.read_csv(FILE, chunksize=100_000):

    total += len(df)

    pickup = pd.to_datetime(df["pickup_time"], errors="coerce", utc=True)
    dropoff = pd.to_datetime(df["dropoff_time"], errors="coerce", utc=True)

    invalid_pickup += pickup.isna().sum()
    invalid_dropoff += dropoff.isna().sum()

    swapped_remaining += (df["pickup_lat"] > 60).sum()

    low_fares += (
        df["fare"].notna() & (df["fare"] < 60)
    ).sum()

    missing_fares += df["fare"].isna().sum()
    missing_zone += df["zone_id"].isna().sum()
    missing_driver += df["driver_id"].isna().sum()

    duration = df["trip_duration_min"]

    negative_duration += (duration < 0).sum()
    zero_duration += (duration == 0).sum()

    coords_present = df[
        ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon"]
    ].notna().all(axis=1)

    identical = (
        (df["pickup_lat"] == df["dropoff_lat"]) &
        (df["pickup_lon"] == df["dropoff_lon"])
    )

    pickup_inside = (
        df["pickup_lat"].between(CITY_LAT_MIN, CITY_LAT_MAX) &
        df["pickup_lon"].between(CITY_LON_MIN, CITY_LON_MAX)
    )

    dropoff_inside = (
        df["dropoff_lat"].between(CITY_LAT_MIN, CITY_LAT_MAX) &
        df["dropoff_lon"].between(CITY_LON_MIN, CITY_LON_MAX)
    )

    identical_gps += (coords_present & identical).sum()

    outside = ~(pickup_inside & dropoff_inside)

    outside_gps += (coords_present & outside).sum()

    bad_gps += (
        coords_present & (identical | outside)
    ).sum()

print("\n========== DATA VALIDATION ==========")
print(f"Total cleaned rows:       {total:,}")
print(f"Invalid pickup times:     {invalid_pickup:,}")
print(f"Invalid dropoff times:    {invalid_dropoff:,}")
print(f"Uncorrected swapped GPS:  {swapped_remaining:,}")
print(f"Fares below Rs.60:        {low_fares:,}")
print(f"Missing fares:            {missing_fares:,}")
print(f"Missing zones:            {missing_zone:,}")
print(f"Missing drivers:          {missing_driver:,}")
print(f"Negative durations:       {negative_duration:,}")
print(f"Zero durations:           {zero_duration:,}")
print(f"Identical GPS:             {identical_gps:,}")
print(f"Outside city GPS:          {outside_gps:,}")
print(f"Bad GPS total:             {bad_gps:,}")
print("=====================================")
