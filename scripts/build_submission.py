import json
import pandas as pd
from pathlib import Path

print("Building final Kaggle submission...")

sample = pd.read_csv("sample_submission (1).csv", dtype={"id": str})
expected_ids = sample["id"].tolist()

with open("outputs/analysis/part_a_preliminary.json", "r", encoding="utf-8") as f:
    part_a = json.load(f)

if "answers" in part_a and isinstance(part_a["answers"], dict):
    part_a = part_a["answers"]

answers = {}

# Part A: Q01-Q30
for q, value in part_a.items():
    if q.startswith("Q"):
        answers[q] = value

# Parts B, C, D and E
files = [
    "outputs/analysis/part_b_gps_audit.csv",
    "outputs/analysis/part_c_hotspots.csv",
    "outputs/analysis/part_d_forecast.csv",
    "outputs/analysis/part_e_surge_answers.csv"
]

for filename in files:
    df = pd.read_csv(filename, dtype={"id": str})

    if not {"id", "value"}.issubset(df.columns):
        raise ValueError(f"Invalid columns in {filename}")

    for row in df.itertuples(index=False):
        if row.id in answers:
            raise ValueError(f"Duplicate answer ID: {row.id}")
        answers[row.id] = row.value

# Check all expected IDs
missing = [x for x in expected_ids if x not in answers]
unexpected = [x for x in answers if x not in set(expected_ids)]

if missing:
    raise ValueError(f"Missing {len(missing)} IDs: {missing[:20]}")

if unexpected:
    raise ValueError(f"Unexpected IDs: {unexpected[:20]}")

if len(answers) != 10330:
    raise ValueError(f"Expected 10330 answers, got {len(answers)}")

# Preserve exact official sample order
submission = pd.DataFrame({
    "id": expected_ids,
    "value": [answers[x] for x in expected_ids]
})

output = Path("submission.csv")
submission.to_csv(output, index=False)

# Reopen and independently validate
check = pd.read_csv(output, dtype={"id": str})

assert len(check) == 10330
assert check["id"].tolist() == expected_ids
assert check["id"].is_unique
assert check["value"].notna().all()
assert list(check.columns) == ["id", "value"]

print("\n========== FINAL SUBMISSION VALIDATION ==========")
print("Total rows:", len(check))
print("Unique IDs:", check["id"].nunique())
print("Missing values:", check["value"].isna().sum())
print("Duplicate IDs:", check["id"].duplicated().sum())
print("ID order matches sample:", check["id"].tolist() == expected_ids)
print("\nCategory counts:")
print(check["id"].str.extract(r"^([A-Z]+)")[0].value_counts().to_string())
print("\nFirst 10 rows:")
print(check.head(10).to_string(index=False))
print("\nLast 10 rows:")
print(check.tail(10).to_string(index=False))
print("\nSUCCESS: submission.csv created and validated.")
print("File:", output.resolve())
print("================================================")
