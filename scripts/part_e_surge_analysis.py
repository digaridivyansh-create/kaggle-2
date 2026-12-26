import json
import numpy as np
import pandas as pd
from pathlib import Path

print("Starting surge-model analysis...")

df = pd.read_csv("surge_model.csv")

required = {"trip_id", "zone_id", "score", "is_surge"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

df["score"] = pd.to_numeric(df["score"], errors="raise")
df["is_surge"] = pd.to_numeric(df["is_surge"], errors="raise").astype(int)

if not df["is_surge"].isin([0, 1]).all():
    raise ValueError("is_surge must contain only 0 and 1")

if not df["score"].between(0, 1).all():
    raise ValueError("Scores must be between 0 and 1")

# Confusion matrix at threshold 0.50
actual = df["is_surge"].to_numpy()
score = df["score"].to_numpy()
pred = (score >= 0.50).astype(int)

TN = int(((actual == 0) & (pred == 0)).sum())
FP = int(((actual == 0) & (pred == 1)).sum())
FN = int(((actual == 1) & (pred == 0)).sum())
TP = int(((actual == 1) & (pred == 1)).sum())

recall = TP / (TP + FN) if TP + FN else 0
precision = TP / (TP + FP) if TP + FP else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

# Q38: threshold minimizing 8*FN + FP.
threshold_results = []

for threshold in np.round(np.arange(0.01, 1.00, 0.01), 2):
    predicted = (score >= threshold).astype(int)
    fn = int(((actual == 1) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    cost = 8 * fn + fp
    threshold_results.append((cost, threshold, fn, fp))

best_cost, best_threshold, best_fn, best_fp = min(
    threshold_results, key=lambda x: (x[0], x[1])
)

# Q39: district with highest false negative rate at threshold 0.50.
with open("zones.json", "r", encoding="utf-8") as f:
    zone_data = json.load(f)

zone_to_district = {
    z["zone_id"]: z["district"] for z in zone_data
}

df["district"] = df["zone_id"].map(zone_to_district)

if df["district"].isna().any():
    raise ValueError("Some surge-model zones could not be mapped to districts")

district_rows = []

for district, group in df.groupby("district"):
    y = group["is_surge"].to_numpy()
    p = (group["score"].to_numpy() >= 0.50).astype(int)

    fn = int(((y == 1) & (p == 0)).sum())
    tp = int(((y == 1) & (p == 1)).sum())
    positives = fn + tp

    if positives:
        district_rows.append({
            "district": district,
            "FN": fn,
            "TP": tp,
            "FNR": fn / positives
        })

district_results = pd.DataFrame(district_rows).sort_values(
    ["FNR", "district"], ascending=[False, True]
)

highest_fnr_district = district_results.iloc[0]["district"]

# Q40: ROC AUC using average ranks for tied scores.
ranks = pd.Series(score).rank(method="average").to_numpy()
positive_count = int((actual == 1).sum())
negative_count = int((actual == 0).sum())

if positive_count == 0 or negative_count == 0:
    raise ValueError("ROC AUC requires both positive and negative labels")

auc = (
    ranks[actual == 1].sum()
    - positive_count * (positive_count + 1) / 2
) / (positive_count * negative_count)

answers = {
    "Q31": TN,
    "Q32": FP,
    "Q33": FN,
    "Q34": TP,
    "Q35": recall,
    "Q36": precision,
    "Q37": f1,
    "Q38": float(best_threshold),
    "Q39": highest_fnr_district,
    "Q40": float(auc)
}

print("\n========== SURGE ANALYSIS RESULTS ==========")
print("Total records:", len(df))
print("Actual surge:", positive_count)
print("Actual non-surge:", negative_count)

for question, value in answers.items():
    print(f"{question}: {value}")

print("\nBest threshold cost:", best_cost)
print("False negatives at best threshold:", best_fn)
print("False positives at best threshold:", best_fp)

print("\nDistrict false-negative rates:")
print(district_results.to_string(index=False))

output_dir = Path("outputs/analysis")
output_dir.mkdir(parents=True, exist_ok=True)

pd.DataFrame(
    [{"id": q, "value": v} for q, v in answers.items()]
).to_csv(output_dir / "part_e_surge_answers.csv", index=False)

import json
with open(output_dir / "part_e_surge_summary.json", "w") as f:
    json.dump(answers, f, indent=4)

print("\nSaved surge answers successfully.")
print("============================================")
