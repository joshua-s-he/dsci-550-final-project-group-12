"""Step 5: ensemble saved experiment predictions, then neutralize against the riskiest features.

    python ensemble.py

1. Riskiest features are chosen from TRAINING data only: per-week corr with the target in the first vs second half
   of training; the features whose mean corr moved most are the least stable (Numerai's standard recipe).
2. Ensembles are equal-weight averages of per-week ranked predictions from results/preds/.
3. Each ensemble is partially neutralized (proportion 0.5 and 1.0) against the riskiest features, week by week.
All variants are scored with evaluate.py on the same validation weeks.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from numerai_tools.scoring import neutralize

from evaluate import DATE_COL, GAP_DAYS, TARGET, _download, add_benchmark, evaluate

warnings.filterwarnings("ignore")
N_RISKY = 50
TRAIN, VALID = _download("train.parquet"), _download("validation.parquet")
with open(_download("features.json")) as f:
    features = [c for c in json.load(f)["feature_sets"]["all"] if c != "feature_country"]


# --- 1. riskiest features, from training weeks only (every 4th week, read a few weeks at a time)
def riskiest_features():
    valid_start = pd.to_datetime(pd.read_parquet(VALID, columns=[DATE_COL])[DATE_COL]).min()
    dates = pd.Series(pd.read_parquet(TRAIN, columns=[DATE_COL])[DATE_COL].unique()).sort_values()
    dates = dates[pd.to_datetime(dates) < valid_start - pd.Timedelta(days=GAP_DAYS)].iloc[::4]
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
print(f"{N_RISKY} riskiest features (from training data):", risky[:5], "...", flush=True)

# --- 2. load saved predictions, rank each one within each week
files = sorted(f for f in os.listdir("results/preds") if f.endswith(".parquet"))
valid = pd.read_parquet(VALID, columns=["numerai_ticker", DATE_COL, TARGET, *risky]).dropna(subset=[TARGET])
valid[DATE_COL] = pd.to_datetime(valid[DATE_COL])
for f in files:
    p = pd.read_parquet(f"results/preds/{f}").rename(columns={"pred": f[:-8]})
    p[DATE_COL] = pd.to_datetime(p[DATE_COL])
    valid = valid.merge(p, on=["numerai_ticker", DATE_COL], how="inner")
models = [f[:-8] for f in files]
for m in models:
    valid[m] = valid.groupby(DATE_COL)[m].rank(pct=True)
valid = add_benchmark(valid).dropna(subset=["pred_benchmark"])
print("models:", *models, sep="\n  ")

# --- ensembles: the best single model, all-features models across targets, and everything
all_feature_models = [m for m in models if m.startswith("lgbm_all_")]
ensembles = {
    # fixed in advance (all features, official target) - choosing the best by validation score would peek
    "best_single": [m for m in all_feature_models if "_target_every" in m],
    "ens_all_features_targets": all_feature_models,
    "ens_everything": models,
}
for name, members in ensembles.items():
    valid[name] = valid[members].mean(axis=1)
    print(f"{name}: {members}")


# --- 3. neutralize each ensemble against the riskiest features, week by week
def neutralized(col, proportion):
    out = valid.groupby(DATE_COL, group_keys=False).apply(
        lambda d: neutralize(d[[col]], d[risky].fillna(2).astype("float32"), proportion)[col])
    return out.reindex(valid.index)


cols = []
for name in ensembles:
    cols.append(name)
    for prop in (0.5, 1.0):
        valid[f"{name}_neutral{prop}"] = neutralized(name, prop)
        cols.append(f"{name}_neutral{prop}")
cols.append("pred_benchmark")

summary, corr = evaluate(valid, cols, risky)
summary = summary.rename(columns={"feature_exposure": "risky_feature_exposure"})
summary.to_csv("results/summary_ensembles.csv")
corr.to_csv("results/per_date_corr_ensembles.csv")
print(summary.round(4).to_string())
