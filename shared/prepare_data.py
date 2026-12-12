
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
SCALE = 200  


#Kaggle data (training + internal test)
kaggle = pd.read_csv(RAW / "train.csv")
assert kaggle["id"].is_unique, "Duplicate ids in train.csv"
assert not kaggle.isna().any().any(), "Missing values in train.csv"

#split the data
dev_ids, test_ids = train_test_split(kaggle["id"], test_size=0.20, random_state=SEED)
train_ids, val_ids = train_test_split(dev_ids, test_size=0.20, random_state=SEED)

split = pd.concat([
    pd.DataFrame({"id": train_ids, "split": "train"}),
    pd.DataFrame({"id": val_ids, "split": "validation"}),
    pd.DataFrame({"id": test_ids, "split": "test"}),
]).sort_values("id")
split.to_csv(OUT / "split.csv", index=False)

kaggle = kaggle.merge(split, on="id", how="left", validate="one_to_one")
assert kaggle["split"].notna().all(), "Some ids have no split label"

#eliminate rows with physically impossible values 
bad_height = kaggle["Height"] <= 0
print(f"[Kaggle] {len(kaggle)} rows read; removing {bad_height.sum()} with Height <= 0")
print(kaggle.loc[bad_height, ["id", "Sex", "Length", "Height", "Rings", "split"]].to_string(index=False))
kaggle = kaggle[~bad_height].reset_index(drop=True)

print("[Kaggle] rows per split after cleaning:")
print(kaggle["split"].value_counts().reindex(["train", "validation", "test"]).to_string())

kaggle.to_csv(OUT / "kaggle.csv", index=False)


#Korean farmed abalone data for independent evaluation
sheet = pd.read_excel(RAW / "korea_supplementary.xlsx",
                      sheet_name="Table S1", header=None)


# Sample, Body weight (g), Shell length (mm), Shell width (mm)
blocks = []
for age, first_col in [(1, 0), (2, 5), (3, 10)]:
    block = sheet.iloc[:, first_col:first_col + 4].copy()
    block.columns = ["sample", "weight_g", "length_mm", "width_mm"]
    # Keep data rows only
    is_data = pd.to_numeric(block["sample"], errors="coerce").notna()
    block = block[is_data].astype(float)
    block["age"] = age
    blocks.append(block)

korea = pd.concat(blocks, ignore_index=True)
korea["sample"] = korea["sample"].astype(int)
print(f"\n[Korea] {len(korea)} rows read; per age: {korea.groupby('age').size().to_dict()}")

# Convert to Kaggle units (Kaggle stores mm and g divided by 200)
korea["Length"] = korea["length_mm"] / SCALE
korea["Diameter"] = korea["width_mm"] / SCALE
korea["Whole weight"] = korea["weight_g"] / SCALE

korea.to_csv(OUT / "korea.csv", index=False)
print("\nDone. Files written to:", OUT)