# Can an LSTM beat a naive forecast of Microsoft's stock price?

**No, not in this test.** A stacked LSTM trained on daily returns matches "tomorrow's price equals today's" at one day ahead, and matches a simple drift forecast at 30 days. An LSTM trained directly on price levels fails badly.

## Results

Test period: 15 September 2020 to 2 August 2024 (977 trading days). RMSE is in US dollars; LSTM figures are the mean of three seeds.

| Model | 1-day RMSE | 1-day MAPE | 30-day RMSE | 30-day MAPE |
|---|---|---|---|---|
| Naive (last price) | 4.83 | 1.26% | 23.33 | 6.34% |
| Drift | 4.83 | 1.26% | 22.55 | 6.18% |
| LSTM on returns | 4.84 | 1.26% | 22.40 | 6.13% |
| LSTM on prices | 207.03 | 63.86% | 232.70 | 72.75% |

At 30 days, the returns LSTM ranges from 22.15 to 22.66 across seeds, on both sides of the drift baseline (22.55). I do not count that as an improvement.

![Forecasts against actual prices](results/forecasts.png)

**Why the price-level LSTM fails:** closing prices in the training period never exceed about $78, but reach about $468 in the test period. The network cannot extrapolate that far. Returns stay in a similar range over time.

## Method

- Daily closing prices, 14 March 2005 to 2 August 2024
- Chronological split: 65% train, 15% validation, 20% test
- 100-day input window; three LSTM layers of 50 units
- Scaling statistics come from the training period only
- Early stopping uses validation data; test data is used only for final scoring
- 30-day forecasts feed each prediction back in as the next input

## What changed from the first version

The first version was a single notebook with mistakes that made its results invalid:

1. RMSE compared predictions in dollars with actual values still scaled to 0–1. The reported test RMSE of 257 was meaningless.
2. The scaler was fitted on all the data, including the test period. This leak also hid the extrapolation failure above.
3. The test set was also the validation set.
4. There was no baseline, so there was no way to tell whether the model was useful.

The notebook remains in the git history.

## Run it

```bash
pip install -r requirements.txt
python -m pytest
python train.py --quick --out quick_results   # smoke test
python train.py                               # full run, about 25 minutes on 2 CPU cores
```

`forecast.py` holds the split, scaling, baselines and metrics. `train.py` trains the models and writes `results/`.

## Limits

One stock, one test period and one architecture, with no hyperparameter search. The 30-day test windows overlap, so they are not independent. This is a forecasting exercise, not a trading strategy.
