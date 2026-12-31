import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import forecast as f

DATA = Path(__file__).parents[1] / "data" / "MSFT.csv"


def test_split_is_chronological_and_covers_everything():
    a, b = f.split_points(1000)
    assert 0 < a < b < 1000


def test_window_never_contains_its_target_or_later():
    series = np.arange(50.0)
    x, y = f.windows(series, [10, 20], lookback=5)
    assert x[0, :, 0].tolist() == [5, 6, 7, 8, 9] and y[0] == 10
    assert x[1].max() < y[1]


def test_scaler_depends_only_on_training_data():
    _, close = f.load_close(DATA)
    a, _ = f.split_points(len(close))
    changed = close.copy()
    changed[a:] *= 100
    s1, s2 = f.Scaler().fit(close[:a]), f.Scaler().fit(changed[:a])
    assert (s1.mean, s1.std) == (s2.mean, s2.std)


def test_scaler_round_trip():
    x = np.array([1.0, 5.0, 9.0])
    s = f.Scaler().fit(x)
    assert np.allclose(s.inverse(s.transform(x)), x)


def test_rmse_known_value_and_shape_check():
    assert f.rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    with pytest.raises(ValueError):
        f.rmse(np.zeros(3), np.zeros((3, 1)))


def test_rmse_must_compare_same_units():
    """Regression test for the original bug: scaled actuals vs dollar predictions."""
    price = np.array([100.0, 200.0, 300.0])
    s = f.Scaler().fit(price)
    assert f.rmse(price, s.inverse(s.transform(price))) == pytest.approx(0)
    assert f.rmse(s.transform(price), price) > 100


def test_baselines_use_only_the_last_known_price():
    close = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    assert f.naive(close, [4], 2).tolist() == [4.0]
    assert f.drift(close, [4], 2, train_end=3)[0] == pytest.approx(16.0)
