
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

print("\n========== ZONES.JSON ==========")
with open(ROOT / "zones.json", encoding="utf-8") as f:
    zones = json.load(f)

print("Type:", type(zones).__name__)
if isinstance(zones, dict):
    print("Keys:", list(zones.keys()))
    for key, value in list(zones.items())[:2]:
        print(key, str(value)[:700])
elif isinstance(zones, list):
    print("Number of records:", len(zones))
    print("First records:", zones[:2])

print("\n========== DRIVERS.JSON ==========")
with open(ROOT / "drivers.json", encoding="utf-8") as f:
    drivers = json.load(f)

print("Type:", type(drivers).__name__)

if isinstance(drivers, dict):
    print("Top-level keys:", list(drivers.keys()))
    records = next(
        (v for v in drivers.values() if isinstance(v, list)),
        []
    )
else:
    records = drivers if isinstance(drivers, list) else []

print("Number of driver records:", len(records))
if records:
    print("First driver:", records[0])

print("\n========== WEATHER EXCEL ==========")
excel = pd.ExcelFile(ROOT / "weather_events.xlsx")
print("Sheets:", excel.sheet_names)

for sheet in excel.sheet_names:
    df = pd.read_excel(
        ROOT / "weather_events.xlsx",
        sheet_name=sheet,
        nrows=5
    )
    print(f"\nSheet: {sheet}")
    print("Columns:", df.columns.tolist())
    print(df.to_string(index=False))

print("\n========== SURGE MODEL ==========")
surge = pd.read_csv(ROOT / "surge_model.csv", nrows=10)
print("Columns:", surge.columns.tolist())
print(surge.to_string(index=False))

labels = pd.read_csv(
    ROOT / "surge_model.csv",
    usecols=["is_surge"]
)
print("\nSurge label distribution:")
print(labels["is_surge"].value_counts(dropna=False))

print("\n========== GPS AUDIT ==========")
audit = pd.read_csv(ROOT / "audit_trips.csv")
print("Shape:", audit.shape)
print("Columns:", audit.columns.tolist())
print(audit.head().to_string(index=False))

print("\n========== SAMPLE SUBMISSION ==========")
sample = pd.read_csv(ROOT / "sample_submission (1).csv")
print("Shape:", sample.shape)
print("Columns:", sample.columns.tolist())
print(sample.head().to_string(index=False))
print("\nID categories:")
print(sample["id"].astype(str).str.split("_").str[0].value_counts().to_string())

print("\n========== INSPECTION COMPLETE ==========")
