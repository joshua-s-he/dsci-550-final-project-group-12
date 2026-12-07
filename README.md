# dsci-550-final-project-group-12

DSCI 550 Project 2: an end-to-end study on the [Numerai Tournament](https://numer.ai/tournament), predicting the relative future returns of stocks from obfuscated features.

## Group Members
Daniel Vasquez, Joshua He, William Khuu, Krish Kalawadia

## The problem
- **Data:** Numerai dataset v6.0. Each row is one stock in one week, with up to 1,040 anonymized integer features (0-4). Feature sets: small (100), medium (351), all (1,040).
- **Target:** `target` (identical to `target_jupiter_60`) ranks each stock's return over the next 60 business days into five bins (0, 0.25, 0.5, 0.75, 1 at 5/20/50/20/5%).
- **History:** 1,235 weeks, 2003 to 2026. Training data runs to Nov 2018; validation covers Jan 2019 onward.
- **Metric:** Numerai's official CORR (rank-gaussianized correlation with the target), computed per week and then averaged. v6.0 has no meta model file, so MMC can't be computed offline.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
On macOS, LightGBM may also need `brew install libomp`.

Data downloads automatically to `v6.0/` (about 3.6 GB, git-ignored) the first time a script runs.

Uploading live predictions (`submit.py`) needs a Numerai API key with "upload submissions" and "view user info" permissions. Set it as environment variables; never commit it:
```bash
export NUMERAI_PUBLIC_ID="..."
export NUMERAI_SECRET_KEY="..."
```

## Pipeline
Run from the repository root, in this order:

| Script | What it does | Output |
| --- | --- | --- |
| `evaluate.py` | Shared harness: time-ordered train/validation split with a 90-day gap (so 60-day targets can't leak), per-week CORR, Sharpe, max drawdown, feature exposure. Run directly for an XGBoost smoke test. | `results/summary_xgb.csv` |
| `baselines.py [small\|medium\|all]` | Best single feature, ridge, XGBoost, Numerai's example LightGBM, and Numerai's benchmark model, all scored the same way. | `results/summary_baselines_<set>.csv` |
| `eda.py` | Target distribution, stocks per week, feature stability across eras, feature drift, baseline cumulative CORR. | `figures/*.png`, `figures/eda_summary.txt` |
| `experiments.py --features <set> --target <t> --every <n>` | One LightGBM experiment per call (feature set, training target, training-week subsample). Saves validation predictions for ensembling. | `results/experiments.csv`, `results/preds/` |
| `ensemble.py` | Rank-averages saved predictions and neutralizes against the 50 least stable features (picked from training data). | `results/summary_ensembles.csv` |
| `submit.py` | Trains the best configuration (all features, official target, every 8th week, 50% neutralized vs 50 riskiest features), predicts current rounds live data, uploads to NumerAI| `predictions.csv` (git-ignored) | 

Earlier starter scripts: `numerapi_setup.py` (data download) and `xgboost_model.py` (first XGBoost model, writes live predictions).

`results/` is git-ignored; the summary tables are reported below and in the final report.

## Results
Validation CORR on the official target, Jan 2019 to Aug 2026 (400 weeks). Training data ends 90 days before validation starts.

**Baselines** (small feature set, all training weeks)

| Model | Mean CORR | Sharpe | Max drawdown |
| --- | --- | --- | --- |
| Best single feature | 0.0037 | 0.23 | 0.915 |
| Ridge | 0.0099 | 0.67 | 0.316 |
| XGBoost (starter) | 0.0089 | 0.68 | 0.317 |
| LightGBM (Numerai example) | 0.0122 | 0.83 | 0.348 |
| Numerai benchmark (all features) | 0.0359 | 1.83 | 0.046 |

**Experiments** (LightGBM, Numerai example settings)

| Features | Train target | Training weeks | Mean CORR | Sharpe | Max drawdown |
| --- | --- | --- | --- | --- | --- |
| small (100) | target | every 4th | 0.0121 | 0.81 | 0.313 |
| medium (350) | target | every 4th | 0.0245 | 1.46 | 0.143 |
| medium (350) | target | every 8th | 0.0220 | 1.31 | 0.149 |
| all (1,039) | target | every 8th | 0.0294 | 1.65 | 0.098 |
| all (1,039) | jupiter_20 | every 8th | 0.0207 | 1.17 | 0.375 |
| all (1,039) | factor_neutral_60 | every 8th | 0.0181 | 1.35 | 0.112 |
| all (1,039) | camille_60 | every 8th | 0.0209 | 1.21 | 0.121 |

**Ensembles and neutralization** (against the 50 least stable features, chosen from training data)

| Model | Mean CORR | Sharpe | Max drawdown |
| --- | --- | --- | --- |
| All features, official target | 0.0294 | 1.65 | 0.098 |
| ... 50% neutralized | 0.0289 | **1.73** | **0.038** |
| ... 100% neutralized | 0.0265 | 1.70 | 0.026 |
| Average of 4 all-feature models (4 targets) | 0.0268 | 1.56 | 0.088 |
| Average of all 7 models | 0.0257 | 1.48 | 0.181 |

**Final model vs Numerai's benchmark**

Final model: all features, trained on the official target, 50% neutralized.

| Model | Mean CORR | Sharpe | Max drawdown |
| --- | --- | --- | --- |
| Final model (50% neutralized) | 0.0289 | 1.73 | **0.038** |
| Numerai benchmark (all features) | **0.0359** | **1.83** | 0.046 |
| Final model as % of benchmark | 80% | 95% | 83% (lower is better) |

The benchmark is still ahead on CORR, the competition metric. Our final model reaches 80% of its CORR and 95% of its Sharpe, with a smaller worst losing stretch (0.038 vs 0.046). Neutralization kept 98% of the raw model's CORR (0.0289 vs 0.0294).

**Best model:** all features, trained on the official target, 50% neutralized. It keeps 98% of the raw model's CORR, beats the benchmark's drawdown (0.038 vs 0.046), and reaches 95% of the benchmark's Sharpe.

## Live submission
Model **`dsci_comp`** on the Numerai Tournament. Submitted round **1414** on Dec 5, 2026 using `submit.py`. Live scores aren't available; until then, the comparison with Numerai's benchmark model above is our reference.

Rounds score on the next 60 business days of returns, so round 1414 resolves on **Mar 4, 2027**

## Timeline
- Code and presentation due: Dec 6, 2026
- Final presentations: Dec 7 and 9, 2026
- Final report due: Dec 14, 2026
