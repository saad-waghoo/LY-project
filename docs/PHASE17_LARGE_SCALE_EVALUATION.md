# Phase 17: Large-Scale Evaluation

Phase 17 replaces the 111-article Phase 16 test with two larger studies. Each had its design frozen and hashed before its test period was scored, and each test was scored once. Phase 16 stays as it was published.

## Result in short

- **Predicting which stocks will move sharply works.** On 19,906 unseen stock-days (April to December 2023, 151 stocks), the model ranks next-session abnormal moves of 2% or more with an **AUC of 0.762** (95% interval 0.745 to 0.780). The 10% of cases it rated most likely moved that much 27.8% of the time, against 8.0% overall, which is **3.5 times the base rate**.
- **It held up in a second, later study** with exact publication times: AUC **0.737** (0.726 to 0.749) on 13,365 observations from September to December 2026.
- **Predicting up or down does not work.** Direction AUC was 0.504 and 0.487. Neither study beat a simple baseline.
- **Most of the skill comes from price, volatility and volume, not news.** Adding news raised AUC by 0.012 (0.004 to 0.019) over the price features in the first study and by nothing in the second.

The big-move score says how likely a large move is. It does not say which way, and it is not evidence of a profitable strategy.

## Design

| | Study 1: scale | Study 2: exact timing |
|---|---|---|
| News | FNSPID, 509,013 articles | Alpaca news, 44,159 articles |
| Prices | Alpaca daily bars | Alpaca daily and 15-minute bars |
| Observations (one per stock and entry time) | 165,531 | 31,323 |
| Development | Jul 2016 to Mar 2023, 145,625 | 29 Apr to 31 Aug 2026, 17,750 |
| Locked test | Apr to Dec 2023, 19,906 | 1 Sep to 15 Dec 2026, 13,573 |
| Stocks in test | 151 | 204 |
| Entry price | Open of the first session after the article's date | Open of the first 15-minute bar starting at or after publication |

- **Target.** Return minus trailing 120-day beta times the sector ETF's return (SPY where there is none).
- **Big move.** Absolute abnormal return of at least 2% by the close of the entry session (Study 1) or the next session (Study 2). The two base rates therefore differ: 8.0% and 27.5%.
- **Features.** FinBERT sentiment, company-targeted sentiment, novelty against the stock's recent headlines, event types, headline embeddings, momentum, volatility and volume. All use only information available before entry.
- **Selection.** Walk-forward folds inside the development period chose the model and horizon. Training rows had to have finished before each fold began. Platt scaling was fitted on out-of-fold development predictions.
- **Intervals.** 95% bootstrap over calendar weeks: 39 weeks in Study 1 and 16 in Study 2.

## Locked test results

### Big moves

| Features | Study 1 AUC | Study 2 AUC |
|---|---|---|
| Full | **0.762** | 0.737 |
| News and momentum | 0.762 | 0.738 |
| Momentum, volatility and volume | 0.750 | 0.737 |
| Volatility only | 0.718 | 0.733 |
| News only | 0.605 | 0.661 |

| Gain of the full model in AUC | Study 1 | Study 2 |
|---|---|---|
| Over volatility only | +0.044 (0.028 to 0.060) | +0.004 (-0.005 to 0.012) |
| Over all price features | +0.012 (0.004 to 0.019) | 0.000 (-0.006 to 0.005) |

Do not quote Study 1's 92.0% accuracy as a success. Always answering "no big move" scores the same 92.0%, because big moves are rare. AUC and the top-10% hit rate are the meaningful measures.

Calibration error is 0.010 in Study 1 and 0.058 in Study 2.

### Direction

| | Study 1, 5 sessions | Study 2, 1 hour |
|---|---|---|
| AUC | 0.504 (0.494 to 0.514) | 0.487 (0.479 to 0.495) |
| Accuracy | 50.6% | 50.5% |
| Best constant answer | 50.5% | 51.1% |
| FinBERT sign alone | 49.9% | 50.0% |

### Does sentiment agree with the same-day move?

This is an association, not a forecast, because the move overlaps the news. Headlines that describe price moves and multi-stock roundups are left out.

In Study 1, FinBERT's sign matched the same-day abnormal move 54.8% of the time (53.2% to 56.2%, 4,857 cases), against 50.8% for a constant answer. On moves of 2% or more it matched 60.2% of the time (432 cases). In Study 2 it was 51.1%, no better than a constant answer.

This measure was added after the direction forecasts looked weak in development, and before either test was opened.

## Fixes made before the experiment

- **AAPL exclusion.** Three imports stored AAPL bars with different timestamps, and the price query ignored the dataset ID. The mixed series looked irregular, so all 40 AAPL articles were dropped as `UNSUPPORTED_GRANULARITY`. With prices filtered by dataset, 37 of the 40 are valid.
- **Dataset isolation.** Articles now store their dataset ID, cohorts filter articles and prices by it, and one dataset can no longer overwrite another's bars.
- **Daily bar times.** Yahoo daily bars were stamped at the open, which let same-day articles see that day's close. They are now stamped at the close. Phase 16's published numbers were produced before this fix.
- **Provenance.** Runs record the Git commit, uncommitted state, code and data hashes, model revision and package versions.
- **Signal V2.2.** Missing reliability inputs are skipped instead of filled with defaults, which had cut reliability by about 42%. V2.2 is the live default, and V2.0 can still be reproduced.
- **Dashboard wording.** The signal engines' "confidence" is now "Reliability score", because it is not a probability of being right. FinBERT's own score is labelled as sentiment confidence.

The Phase 17 model is research code. It does not drive the live dashboard signal.

## Limitations

- The stock list is today's FinSent universe, so companies that failed or were delisted are missing.
- FNSPID times are not reliable, so Study 1 treats them as dates and enters at the next session. This discards the fastest reaction.
- FNSPID coverage varies by stock. Fifteen of the 206 stocks have no Study 1 observations. Study 2 has none for GOOGL, because the news feed returned no GOOGL articles.
- Results cover only stocks and times that had news.
- Study 2 spans less than eight months in total.
- 50 AAPL articles from December 2023 had been looked at in Phase 11, inside Study 1's test period.
- Two tasks were tested in each study, and no correction was made for multiple comparisons.
- Costs, slippage and position sizing were not modelled.
- Both protocols were locked from uncommitted code. The lock files record each file's hash.
- FNSPID is licensed CC BY-NC 4.0, so this work is non-commercial.

## Reproduce

```bash
pip install -r requirements-research.txt
python -m finsent.scripts.acquire_phase17_data fnspid
python -m finsent.scripts.acquire_phase17_data alpaca
python -m finsent.scripts.run_phase17_research score
python -m finsent.scripts.run_phase17_research build
python -m finsent.scripts.run_phase17_research develop
```

`lock` and `evaluate` refuse to run again while the saved lock and result files exist. Do not delete them to try for a better score.

Locks, results and test predictions are in `output/research/phase17`. Raw data stays in `data/research_sources/phase17`, which Git ignores.
