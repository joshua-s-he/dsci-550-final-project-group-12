"""Step 4: one LightGBM experiment per call; scored on the validation dates with evaluate.py.

    python experiments.py --features medium --target target_jupiter_20 --every 4

--features  small | medium | all
--target    which target to TRAIN on (scoring is always on the official `target`)
--every     keep every Nth training week (4 = a quarter of the rows; keeps `all` within memory)
--trees / --lr / --leaves  LightGBM size; defaults are Numerai's example settings

Memory: features are stored as int8 but LightGBM works in floats, so training data is converted to float32
once and validation is predicted a few weeks at a time. Runs `all` features in ~7 GB of RAM.

Each run appends a row to results/experiments.csv and saves its validation predictions to
results/preds/<name>.parquet so step 5 can ensemble them without retraining.
"""

import argparse
import gc
import json
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate import DATE_COL, GAP_DAYS, TARGET, _download, add_benchmark, evaluate, feature_exposure

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("--features", default="small")
p.add_argument("--target", default=TARGET)
p.add_argument("--every", type=int, default=4)
p.add_argument("--trees", type=int, default=2000)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--leaves", type=int, default=31)
a = p.parse_args()
name = f"lgbm_{a.features}_{a.target}_every{a.every}_t{a.trees}_lr{a.lr}_l{a.leaves}"
print(name, flush=True)

with open(_download("features.json")) as f:
    features = [c for c in json.load(f)["feature_sets"][a.features] if c != "feature_country"]
TRAIN, VALID = _download("train.parquet"), _download("validation.parquet")

# --- train: every Nth week, ending GAP_DAYS before validation starts (filtered while reading)
valid_meta = pd.read_parquet(VALID, columns=["numerai_ticker", DATE_COL, TARGET]).dropna(subset=[TARGET])
valid_start = pd.to_datetime(valid_meta[DATE_COL]).min()
train_dates = pd.Series(pd.read_parquet(TRAIN, columns=[DATE_COL])[DATE_COL].unique()).sort_values()
train_dates = train_dates[pd.to_datetime(train_dates) < valid_start - pd.Timedelta(days=GAP_DAYS)].iloc[::a.every]
# read a few weeks at a time straight into one preallocated float32 array (concatenating would need 2 copies)
keys = pd.read_parquet(TRAIN, columns=[DATE_COL, a.target], filters=[(DATE_COL, "in", list(train_dates))])
n = int(keys[a.target].notna().sum())
X, y, row = np.empty((n, len(features)), np.float32), np.empty(n, np.float32), 0
for i in range(0, len(train_dates), 20):
    chunk = pd.read_parquet(TRAIN, columns=[a.target, *features],
                            filters=[(DATE_COL, "in", list(train_dates.iloc[i:i + 20]))]).dropna(subset=[a.target])
    X[row:row + len(chunk)] = chunk[features].to_numpy(np.float32)
    y[row:row + len(chunk)] = chunk[a.target].to_numpy(np.float32)
    row += len(chunk)
    del chunk
    gc.collect()
del keys
print(f"train: {len(y):,} rows, {len(train_dates)} weeks, {len(features)} features", flush=True)

t = time.time()
params = {"objective": "regression", "learning_rate": a.lr, "max_depth": 5, "num_leaves": a.leaves,
          "colsample_bytree": 0.1, "verbose": -1}
# features take only 5 values, so 5 bins and a small binning sample suffice (the default sample costs ~2 GB here)
data = lgb.Dataset(X, y, params={"max_bin": 5, "bin_construct_sample_cnt": 20000, "verbose": -1}, free_raw_data=True).construct()
del X
gc.collect()
model = lgb.train(params, data, num_boost_round=a.trees)
del data
gc.collect()
fit_seconds = round(time.time() - t)
print(f"fit: {fit_seconds}s", flush=True)

# --- predict validation a few weeks at a time; keep features only for the weeks used in feature exposure
valid_dates = np.sort(valid_meta[DATE_COL].unique())
exposure_dates = set(valid_dates[np.linspace(0, len(valid_dates) - 1, 50).astype(int)])
preds, exposure_rows = [], []
for i in range(0, len(valid_dates), 40):
    chunk = pd.read_parquet(VALID, columns=["numerai_ticker", DATE_COL, *features],
                            filters=[(DATE_COL, "in", list(valid_dates[i:i + 40]))])
    chunk["pred"] = model.predict(chunk[features].to_numpy(np.float32))
    preds.append(chunk[["numerai_ticker", DATE_COL, "pred"]])
    exposure_rows.append(chunk[chunk[DATE_COL].isin(exposure_dates)])
    del chunk
    gc.collect()

valid = valid_meta.merge(pd.concat(preds), on=["numerai_ticker", DATE_COL])
valid[DATE_COL] = pd.to_datetime(valid[DATE_COL])
valid = add_benchmark(valid).dropna(subset=["pred_benchmark"])
summary, _ = evaluate(valid, ["pred"])
expo = pd.concat(exposure_rows)
expo[DATE_COL] = pd.to_datetime(expo[DATE_COL])
summary["feature_exposure"] = feature_exposure(expo, "pred", features)
print(summary.round(4).to_string())

row = summary.iloc[0].to_dict() | {"name": name, "features": a.features, "n_features": len(features),
                                   "train_target": a.target, "every": a.every, "trees": a.trees, "lr": a.lr,
                                   "leaves": a.leaves, "fit_seconds": fit_seconds,
                                   "corr_with_benchmark": valid["pred"].corr(valid["pred_benchmark"], method="spearman")}
os.makedirs("results/preds", exist_ok=True)
pd.DataFrame([row]).to_csv("results/experiments.csv", mode="a", index=False,
                           header=not os.path.exists("results/experiments.csv"))
valid[["numerai_ticker", DATE_COL, "pred"]].astype({"pred": "float32"}).to_parquet(f"results/preds/{name}.parquet")
print(f"corr_mean {row['corr_mean']:.4f}  sharpe {row['sharpe']:.3f}  corr_with_benchmark {row['corr_with_benchmark']:.3f}")
