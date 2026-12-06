""" Train the best configuration and submit live predictions to Numerai.

Best configuration: LightGBM with Numerai's example settings, all features, trained on the official target using every 8th week, then 50% neutralized against the 50 riskiest features (chosen from training data, same recipe as ensemble.py).

    export NUMERAI_PUBLIC_ID=..   NUMERAI_SECRET_KEY=...
    python submit.py -- dry-run    # build predictions.csv only
    python submit.py               # build and upload to dsci_comp
    python submit.py --with-validation   # also train on validation weeks (newer data)
"""    

import argparse
import gc
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from numerapi import NumerAPI
from numerai_tools.scoring import neutralize

from evaluate import DATE_COL, GAP_DAYS, TARGET, VERSION, _download

N_RISKY, PROPORTION = 50, 0.5

p = argparse.ArgumentParser()
p.add_argument("--model", default="dsci_comp")
p.add_argument("--every", type=int, default=8)
p.add_argument("--with-validation", action="store_true")
p.add_argument("--dry-run", action="store_true")
a = p.parse_args()

napi = NumerAPI(os.environ["NUMERAI_PUBLIC_ID"], os.environ["NUMERAI_SECRET_KEY"])
TRAIN, VALID = _download("train.parquet"), _download("validation.parquet")
with open(_download("features.json")) as f:
    features = [c for c in json.load(f)["feature_sets"]["all"] if c != "feature_country"]


def weeks(path):
    return pd.Series(pd.read_parquet(path, columns=[DATE_COL])[DATE_COL].unique()).sort_values()

train_weeks, valid_weeks = weeks(TRAIN), weeks(VALID)
cutoff = pd.to_datetime(valid_weeks).min() - pd.Timedelta(days=GAP_DAYS)
gapped_train_weeks = train_weeks[pd.to_datetime(train_weeks) < cutoff]

if a.with_validation:
    parts = [(TRAIN, train_weeks.iloc[::a.every]), (VALID, valid_weeks.iloc[::a.every])]
else:
    parts = [(TRAIN, gapped_train_weeks.iloc[::a.every])]

n = sum(int(pd.read_parquet(path, columns=[TARGET], filters=[(DATE_COL, "in", list(d))])[TARGET].notna().sum()) for path, d in parts)

X, y, row = np.empty((n, len(features)), np.float32), np.empty(n, np.float32), 0
for path, dates in parts:
    for i in range(0, len(dates), 20):
        chunk = pd.read_parquet(path, columns=[TARGET, *features], filters=[(DATE_COL, "in", list(dates.iloc[i:i + 20]))]).dropna(subset=[TARGET])
        X[row:row + len(chunk)] = chunk[features].to_numpy(np.float32)
        y[row:row + len(chunk)] = chunk[TARGET].to_numpy(np.float32)
        row += len(chunk)
        del chunk
        gc.collect()
print(f"train: {n:,} rows, {sum(len(d) for _, d in parts)} weeks, {len(features)} features", flush=True)

params = {"objective": "regression", "learning_rate": 0.01, "max_depth": 5, "num_leaves": 31,
          "colsample_bytree": 0.1, "verbose": -1}
data = lgb.Dataset(X, y, params={"max_bin": 5, "bin_construct_sample_cnt": 20000, "verbose": -1}, free_raw_data=True).construct()

del X
gc.collect()
model = lgb.train(params, data, num_boost_round=2000)
del data
gc.collect()

def riskiest_features():
    dates = gapped_train_weeks.iloc[::4]
    weekly = []
    for i in range(0, len(dates), 20):
        chunk = pd.read_parquet(TRAIN, columns=[DATE_COL, TARGET, *features], 
                                filters=[(DATE_COL, "in", list(dates.iloc[i:i + 20]))]).dropna(subset=[TARGET])
        weekly.append(chunk.groupby(DATE_COL).apply(lambda d: d[features].corrwith(d[TARGET])))
        del chunk
    fc = pd.concat(weekly).sort_index()
    half = len(fc) // 2
    shift = (fc.iloc[:half].mean() - fc.iloc[half:].mean()).abs()
    return shift.sort_values(ascending=False).index[:N_RISKY].tolist()

risky = riskiest_features()

live_path = f"{VERSION}/live.parquet"
if os.path.exists(live_path):
    os.remove(live_path)
napi.download_dataset(live_path)
live = pd.read_parquet(live_path, columns=["numerai_ticker", * features]).set_index("numerai_ticker")

raw = pd.Series(model.predict(live[features].to_numpy(np.float32)), index=live.index).rank(pct=True)
neutral = neutralize(raw.to_frame("prediction"), live[risky].fillna(2).astype("float32"), PROPORTION)
sub = neutral["prediction"].rank(pct=True).to_frame("prediction")

assert len(sub) == len(live), "missing predictions"
assert sub.index.is_unique, "duplicate tickers"
assert sub["prediction"].notna().all(), "NaN predictions"
assert sub["prediction"].between(0, 1).all(), "predictions outside [0, 1]"
sub.to_csv("predictions.csv")

if a.dry_run:
    print("dry run: not uploading")
else:
    submission_id = napi.upload_predictions("predictions.csv", model_id=napi.get_models()[a.model])
    print(f"uploaded to {a.model}: submission {submission_id}")
