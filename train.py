"""Train both LSTMs, compare them with baselines, write results/.

    python train.py            # full run, 3 seeds
    python train.py --quick    # smoke test, 1 seed and 2 epochs
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

import forecast as f

ROOT = Path(__file__).parent
LOOKBACK = 100
HORIZONS = (1, 30)


def build_model():
    """Same architecture as the original notebook: three stacked LSTM layers."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input((LOOKBACK, 1)),
        tf.keras.layers.LSTM(50, return_sequences=True),
        tf.keras.layers.LSTM(50, return_sequences=True),
        tf.keras.layers.LSTM(50),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def fit(series, a, b, seed, epochs, first):
    """Train on targets before a. Early stopping sees validation only, never test."""
    tf.keras.utils.set_random_seed(seed)
    x, y = f.windows(series, np.arange(first, a), LOOKBACK)
    xv, yv = f.windows(series, np.arange(a, b), LOOKBACK)
    model = build_model()
    stop = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
    hist = model.fit(x, y, validation_data=(xv, yv), epochs=epochs,
                     batch_size=64, verbose=0, callbacks=[stop])
    return model, len(hist.history["loss"])


def roll_forward(model, series, targets, horizon):
    """Forecast `horizon` steps, feeding predictions back in.

    Only values up to target - horizon are used. Returns every step's prediction.
    """
    last_known = np.asarray(targets) - horizon
    window = np.stack([series[t - LOOKBACK + 1:t + 1] for t in last_known])
    steps = []
    for _ in range(horizon):
        p = model.predict(window[..., None], verbose=0, batch_size=512)[:, 0]
        steps.append(p)
        window = np.concatenate([window[:, 1:], p[:, None]], axis=1)
    return np.stack(steps, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    seeds, epochs = ([0], 2) if args.quick else ([0, 1, 2], 60)
    args.out.mkdir(parents=True, exist_ok=True)

    dates, close = f.load_close(ROOT / "data" / "MSFT.csv")
    a, b = f.split_points(len(close))
    # Prepend a zero so returns[t] is the log return from day t-1 to day t.
    returns = np.concatenate([[0.0], np.diff(np.log(close))])
    price_scaler = f.Scaler().fit(close[:a])
    return_scaler = f.Scaler().fit(returns[1:a])
    price_z = price_scaler.transform(close)
    return_z = return_scaler.transform(returns)

    preds = {h: {"LSTM on prices": [], "LSTM on returns": []} for h in HORIZONS}
    targets = {h: np.arange(b + h - 1, len(close)) for h in HORIZONS}
    epochs_run = {"LSTM on prices": [], "LSTM on returns": []}
    for seed in seeds:
        pm, n1 = fit(price_z, a, b, seed, epochs, LOOKBACK)
        rm, n2 = fit(return_z, a, b, seed, epochs, LOOKBACK + 1)
        epochs_run["LSTM on prices"].append(n1)
        epochs_run["LSTM on returns"].append(n2)
        for h in HORIZONS:
            t = targets[h]
            p = price_scaler.inverse(roll_forward(pm, price_z, t, h)[:, -1])
            r = return_scaler.inverse(roll_forward(rm, return_z, t, h)).sum(axis=1)
            preds[h]["LSTM on prices"].append(p)
            preds[h]["LSTM on returns"].append(close[t - h] * np.exp(r))
        print(f"seed {seed} done ({n1} and {n2} epochs)", flush=True)

    out = {"split": {"train_days": a, "validation_days": b - a,
                     "test_days": len(close) - b,
                     "test_start": str(dates[b])[:10], "test_end": str(dates[-1])[:10]},
           "seeds": seeds, "epochs_run": epochs_run, "results": {}}
    for h in HORIZONS:
        t = targets[h]
        rows = {"Naive (last price)": [f.naive(close, t, h)],
                "Drift": [f.drift(close, t, h, a)], **preds[h]}
        out["results"][f"{h}_day"] = {
            name: {"rmse": round(float(np.mean([f.rmse(close[t], p) for p in ps])), 2),
                   "rmse_by_seed": [round(f.rmse(close[t], p), 2) for p in ps],
                   "mape": round(float(np.mean([f.mape(close[t], p) for p in ps])), 2)}
            for name, ps in rows.items()}
    (args.out / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, layout="constrained")
    for ax, h in zip(axes, HORIZONS):
        t = targets[h]
        ax.plot(dates[t], close[t], color="black", lw=1.6, label="Actual")
        ax.plot(dates[t], f.naive(close, t, h), color="#999999", lw=1, label="Naive")
        ax.plot(dates[t], preds[h]["LSTM on returns"][0], color="#0072B2", lw=1, label="LSTM on returns")
        ax.plot(dates[t], preds[h]["LSTM on prices"][0], color="#D55E00", lw=1, label="LSTM on prices")
        ax.set_title(f"{h}-day-ahead forecasts, test period (seed {seeds[0]})")
        ax.set_ylabel("Close (USD)")
    axes[0].legend(frameon=False)
    fig.savefig(args.out / "forecasts.png", dpi=140)


if __name__ == "__main__":
    main()
