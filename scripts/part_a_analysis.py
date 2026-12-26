
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "trips_cleaned.csv"
OUTPUT = ROOT / "outputs" / "analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000

print("Starting Part A analysis...")

# Load zone-to-district mapping
with open(ROOT / "zones.json", encoding="utf-8") as f:
    zones = json.load(f)

zone_district = {
    z["zone_id"]: z["district"] for z in zones
}

# Load event dates and zone combinations
events = pd.read_excel(
    ROOT / "weather_events.xlsx",
    sheet_name="Events"
)

events["date"] = pd.to_datetime(
    events["date"], errors="coerce"
).dt.strftime("%Y-%m-%d")

event_pairs = set(
    zip(events["zone_id"], events["date"])
)

# Weather data
weather = pd.read_excel(
    ROOT / "weather_events.xlsx",
    sheet_name="Weather"
)

weather["date"] = pd.to_datetime(
    weather["date"], errors="coerce"
).dt.strftime("%Y-%m-%d")

# Exact values retained for statistics
fare_parts = []
distance_parts = []
duration_parts = []

# Aggregates
district_trips = Counter()
district_fare_sum = Counter()
district_fare_count = Counter()

zone_fare_sum = Counter()
zone_fare_count = Counter()

payment_counts = Counter()
hour_trips = Counter()
weekday_trips = Counter()
weekday_hour_trips = Counter()
hour_fare_sum = Counter()
hour_fare_count = Counter()
month_2024_trips = Counter()
year_trips = Counter()

driver_counts = Counter()
daily_trips = Counter()

wallet_known = 0
wallet_count = 0
card_fare_sum = 0.0
card_fare_count = 0
event_trip_count = 0
bad_gps_count = 0
processed = 0

columns = [
    "trip_id", "pickup_time", "dropoff_time",
    "pickup_lat", "pickup_lon",
    "dropoff_lat", "dropoff_lon",
    "zone_id", "distance_km", "fare",
    "payment_type", "driver_id"
]

for chunk_no, df in enumerate(
    pd.read_csv(DATA, usecols=columns, chunksize=CHUNK_SIZE),
    start=1
):
    processed += len(df)

    # Convert numeric fields
    for col in [
        "pickup_lat", "pickup_lon",
        "dropoff_lat", "dropoff_lon",
        "distance_km", "fare"
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    pickup = pd.to_datetime(
        df["pickup_time"], errors="coerce", utc=True
    )
    dropoff = pd.to_datetime(
        df["dropoff_time"], errors="coerce", utc=True
    )

    duration = (
        dropoff - pickup
    ).dt.total_seconds() / 60

    fare_parts.append(df["fare"].to_numpy(dtype="float64"))
    distance_parts.append(
        df["distance_km"].to_numpy(dtype="float64")
    )
    duration_parts.append(
        duration.to_numpy(dtype="float64")
    )

    # Dates and time features
    date = pickup.dt.strftime("%Y-%m-%d")
    hour = pickup.dt.hour
    weekday = pickup.dt.day_name()
    weekday_number = pickup.dt.dayofweek
    year = pickup.dt.year
    month = pickup.dt.month

    valid_time = pickup.notna()

    # Q02, Q15, Q16, Q17, Q28
    year_trips.update(
        year[valid_time].value_counts().to_dict()
    )

    weekday_trips.update(
        weekday[valid_time].value_counts().to_dict()
    )

    hour_trips.update(
        hour[valid_time].value_counts().to_dict()
    )

    weekday_mask = valid_time & (weekday_number < 5)

    weekday_hour_trips.update(
        hour[weekday_mask].value_counts().to_dict()
    )

    month_mask = valid_time & (year == 2024)

    month_2024_trips.update(
        month[month_mask].value_counts().to_dict()
    )

    # Daily trip counts for Q18 and Q19
    daily_trips.update(
        date[valid_time].value_counts().to_dict()
    )

    # District and zone aggregations
    df["district"] = df["zone_id"].map(zone_district)

    district_trips.update(
        df["district"].dropna().value_counts().to_dict()
    )

    district_fare = df.dropna(
        subset=["district", "fare"]
    )

    district_fare_sum.update(
        district_fare.groupby("district")["fare"].sum().to_dict()
    )

    district_fare_count.update(
        district_fare.groupby("district")["fare"].count().to_dict()
    )

    zone_fare = df.dropna(
        subset=["zone_id", "fare"]
    )

    zone_fare_sum.update(
        zone_fare.groupby("zone_id")["fare"].sum().to_dict()
    )

    zone_fare_count.update(
        zone_fare.groupby("zone_id")["fare"].count().to_dict()
    )

    # Payment types
    known_payment = df["payment_type"].dropna()
    payment_counts.update(known_payment.value_counts().to_dict())

    wallet_known += len(known_payment)
    wallet_count += (known_payment == "Wallet").sum()

    card_mask = (df["payment_type"] == "Card") & df["fare"].notna()
    card_fare_sum += df.loc[card_mask, "fare"].sum()
    card_fare_count += int(card_mask.sum())

    # Q27: mean fare by pickup hour
    hour_fare = pd.DataFrame({
        "hour": hour,
        "fare": df["fare"]
    }).dropna()

    hour_fare_sum.update(
        hour_fare.groupby("hour")["fare"].sum().to_dict()
    )

    hour_fare_count.update(
        hour_fare.groupby("hour")["fare"].count().to_dict()
    )

    # Q20: trips matching an event's zone and date
    event_mask = pd.Series(
        [
            (z, d) in event_pairs if pd.notna(z) and pd.notna(d)
            else False
            for z, d in zip(df["zone_id"], date)
        ],
        index=df.index
    )

    event_trip_count += event_mask.sum()

    # Q23: driver trip counts
    driver_counts.update(
        df["driver_id"].dropna().value_counts().to_dict()
    )

    # Q29: bad GPS
    coords = df[
        ["pickup_lat", "pickup_lon",
         "dropoff_lat", "dropoff_lon"]
    ]

    present = coords.notna().all(axis=1)

    pickup_inside = (
        df["pickup_lat"].between(18.00, 18.40) &
        df["pickup_lon"].between(72.80, 73.20)
    )

    dropoff_inside = (
        df["dropoff_lat"].between(18.00, 18.40) &
        df["dropoff_lon"].between(72.80, 73.20)
    )

    identical = (
        (df["pickup_lat"] == df["dropoff_lat"]) &
        (df["pickup_lon"] == df["dropoff_lon"])
    )

    bad = present & (
        ~pickup_inside | ~dropoff_inside | identical
    )

    bad_gps_count += bad.sum()

    print(
        f"Processed {processed:,} trips | "
        f"Bad GPS found: {bad_gps_count:,}"
    )

# --------------------------------------------------
# Exact statistics on all cleaned rows
# --------------------------------------------------

fare = np.concatenate(fare_parts)
distance = np.concatenate(distance_parts)
duration = np.concatenate(duration_parts)

fare_s = pd.Series(fare)
distance_s = pd.Series(distance)
duration_s = pd.Series(duration)

# Pairwise deletion
fd = pd.DataFrame({
    "fare": fare,
    "distance": distance
}).dropna()

ft = pd.DataFrame({
    "fare": fare,
    "duration": duration
}).dropna()

dt = pd.DataFrame({
    "distance": distance,
    "duration": duration
}).dropna()

# Q03: district with highest mean fare
district_mean_fare = {
    k: district_fare_sum[k] / district_fare_count[k]
    for k in district_fare_count
    if district_fare_count[k] > 0
}

# Q30: zone with highest mean fare
zone_mean_fare = {
    k: zone_fare_sum[k] / zone_fare_count[k]
    for k in zone_fare_count
    if zone_fare_count[k] > 0
}

# Q09: 1.5 x IQR outliers
valid_fare = fare_s.dropna()
q1 = valid_fare.quantile(0.25)
q3 = valid_fare.quantile(0.75)
iqr = q3 - q1

outliers = (
    (valid_fare < q1 - 1.5 * iqr) |
    (valid_fare > q3 + 1.5 * iqr)
).sum()

# Q13 and Q14: OLS
x = fd["distance"].to_numpy()
y = fd["fare"].to_numpy()

slope, intercept = np.polyfit(x, y, 1)

# Q25: mean trip speed
speed_mask = (
    np.isfinite(distance) &
    np.isfinite(duration) &
    (duration > 0)
)

mean_speed = np.mean(
    distance[speed_mask] / (duration[speed_mask] / 60)
)

# Q27: highest mean fare hour
hour_mean_fare = {
    h: hour_fare_sum[h] / hour_fare_count[h]
    for h in hour_fare_count
    if hour_fare_count[h] > 0
}

# Q18 and Q19: include all weather-sheet days,
# including days with zero trips.
weather["trip_count"] = (
    weather["date"].map(daily_trips).fillna(0)
)

rainy_mean = weather.loc[
    weather["rain_mm"] > 10, "trip_count"
].mean()

dry_mean = weather.loc[
    weather["rain_mm"] == 0, "trip_count"
].mean()

# --------------------------------------------------
# Drivers JSON
# --------------------------------------------------

with open(ROOT / "drivers.json", encoding="utf-8") as f:
    drivers = json.load(f)

all_ratings = []
vehicle_ratings = defaultdict(list)

for driver in drivers:
    vehicle_type = driver["vehicle"]["type"]

    for item in driver.get("ratings", []):
        rating = item.get("rating")

        if rating is not None:
            all_ratings.append(rating)
            vehicle_ratings[vehicle_type].append(rating)

vehicle_means = {
    k: np.mean(v)
    for k, v in vehicle_ratings.items()
    if v
}

# --------------------------------------------------
# Answers Q01-Q30
# --------------------------------------------------

answers = {}

answers["Q01"] = int(processed)
answers["Q02"] = int(year_trips.get(2023, 0))
answers["Q03"] = max(district_mean_fare, key=district_mean_fare.get)
answers["Q04"] = max(district_trips, key=district_trips.get)
assert card_fare_count > 0, "No Card trips with known fares found."
answers["Q05"] = float(card_fare_sum / card_fare_count)
answers["Q06"] = float(distance_s.median())
answers["Q07"] = float(fare_s.std(ddof=1))
answers["Q08"] = float(fare_s.skew())
answers["Q09"] = int(outliers)
answers["Q10"] = float(fd["fare"].corr(fd["distance"]))
answers["Q11"] = float(ft["fare"].corr(ft["duration"], method="spearman"))
answers["Q12"] = float(dt["distance"].cov(dt["duration"]))
answers["Q13"] = float(slope)
answers["Q14"] = float(intercept)

answers["Q15"] = int(max(weekday_hour_trips, key=weekday_hour_trips.get))
answers["Q16"] = max(weekday_trips, key=weekday_trips.get)
answers["Q17"] = int(max(month_2024_trips, key=month_2024_trips.get))
answers["Q18"] = float(rainy_mean)
answers["Q19"] = float(dry_mean)
answers["Q20"] = int(event_trip_count)
answers["Q21"] = float(np.mean(all_ratings))
answers["Q22"] = max(vehicle_means, key=vehicle_means.get)
answers["Q23"] = int(sum(v > 1000 for v in driver_counts.values()))
answers["Q24"] = float(duration_s.median())
answers["Q25"] = float(mean_speed)
answers["Q26"] = float(wallet_count / wallet_known)
answers["Q27"] = int(max(hour_mean_fare, key=hour_mean_fare.get))

count_2023 = year_trips.get(2023, 0)
count_2024 = year_trips.get(2024, 0)

answers["Q28"] = float(
    (count_2024 - count_2023) / count_2023 * 100
)

answers["Q29"] = int(bad_gps_count)
answers["Q30"] = max(zone_mean_fare, key=zone_mean_fare.get)

# Save preliminary results for inspection.
# Q05 is intentionally left blank until its dedicated
# payment accumulator is added.
with open(OUTPUT / "part_a_preliminary.json", "w") as f:
    json.dump(answers, f, indent=4)

print("\n========== PART A PRELIMINARY RESULTS ==========")

for question, value in answers.items():
    print(f"{question}: {value}")

print(f"\nQ05 Card fare mean calculated from {card_fare_count:,} trips.")
print("Results saved to outputs/analysis/part_a_preliminary.json")
