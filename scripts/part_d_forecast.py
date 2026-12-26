import json
import numpy as np
import pandas as pd
from pathlib import Path

print("Starting Part D forecasting...")

DATA = Path("data/processed/trips_cleaned.csv")
ZONES = Path("zones.json")
SAMPLE = Path("sample_submission (1).csv")
OUTPUT = Path("outputs/analysis/part_d_forecast.csv")

# Load the official zone list
with open(ZONES, "r", encoding="utf-8") as f:
    zone_data = json.load(f)

zones = sorted(z["zone_id"] for z in zone_data)

# Aggregate historical daily trips by zone
daily_parts = []

for chunk in pd.read_csv(
    DATA,
    usecols=["pickup_time", "zone_id"],
    chunksize=200000
):
    dates = pd.to_datetime(
        chunk["pickup_time"], errors="coerce", utc=True
    ).dt.tz_convert(None).dt.normalize()

    valid = dates.notna() & chunk["zone_id"].notna()

    temp = pd.DataFrame({
        "date": dates[valid].values,
        "zone": chunk.loc[valid, "zone_id"].values
    })

    daily_parts.append(
        temp.groupby(["date", "zone"]).size()
    )

    if len(daily_parts) % 5 == 0:
        print("Chunks processed:", len(daily_parts))

daily = pd.concat(daily_parts).groupby(level=[0, 1]).sum()

# Complete daily panel, including zero-trip days
all_dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")

full = (
    daily.unstack("zone")
    .reindex(index=all_dates, columns=zones)
    .fillna(0)
)

# Read official sample IDs and preserve their order
sample = pd.read_csv(SAMPLE, dtype={"id": str})
forecast_ids = sample.loc[
    sample["id"].str.startswith("F_"), "id"
].tolist()

if len(forecast_ids) != 280:
    raise ValueError(f"Expected 280 forecast IDs, found {len(forecast_ids)}")

results = []

for forecast_id in forecast_ids:
    parts = forecast_id.split("_")

    if len(parts) < 3:
        raise ValueError(f"Unexpected forecast ID: {forecast_id}")

    zone = parts[1]
    target_date = pd.Timestamp("_".join(parts[2:]))

    if zone not in zones:
        raise ValueError(f"Unknown zone in sample ID: {zone}")

    if not (pd.Timestamp("2025-01-01") <= target_date <=
            pd.Timestamp("2025-01-14")):
        raise ValueError(f"Unexpected forecast date: {target_date}")

    # Previous 56 days, selecting the same weekday (8 observations)
    # Use only dates with actual historical data.
    # Select the latest 8 observations matching the target weekday.
    history_dates = full.index[full.index < target_date]

    same_weekday = history_dates[
        history_dates.dayofweek == target_date.dayofweek
    ][-8:]

    if len(same_weekday) != 8:
        raise ValueError(
            f"Expected 8 historical observations for {zone}, {target_date}"
        )

    mean_forecast = full.loc[same_weekday, zone].mean()

    # Round to the nearest whole trip
    forecast_value = int(np.floor(mean_forecast + 0.5))

    results.append({
        "id": forecast_id,
        "value": forecast_value
    })

output = pd.DataFrame(results)
output.to_csv(OUTPUT, index=False)

print("\nPART D FORECAST COMPLETE")
print("Forecast rows:", len(output))
print("Unique IDs:", output["id"].nunique())
print("Zones:", output["id"].str.split("_").str[1].nunique())
print("Dates:", output["id"].str.split("_").str[2:].str.join("_").nunique())
print("Minimum forecast:", output["value"].min())
print("Maximum forecast:", output["value"].max())
print("Average forecast:", round(output["value"].mean(), 2))
print("\nFirst 10 forecasts:")
print(output.head(10).to_string(index=False))
print("\nSaved:", OUTPUT)
