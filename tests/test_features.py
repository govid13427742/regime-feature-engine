"""Tests for regime_feature_engine.features."""

import numpy as np
import pandas as pd
import pytest
from regime_feature_engine import build_features, standardize
from regime_feature_engine.features import (
    compute_log_returns, compute_rolling_volatility, compute_drawdown,
)


@pytest.fixture
def sample_prices():
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=200)
    close = 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, 200)))
    return pd.DataFrame({"Close": close}, index=dates)


def test_log_returns_shape(sample_prices):
    lr = compute_log_returns(sample_prices["Close"])
    assert len(lr) == len(sample_prices)
    assert lr.iloc[0] != lr.iloc[0]  # first is NaN


def test_rolling_vol_positive(sample_prices):
    lr = compute_log_returns(sample_prices["Close"])
    vol = compute_rolling_volatility(lr, window=20)
    valid = vol.dropna()
    assert (valid >= 0).all()


def test_drawdown_non_positive(sample_prices):
    dd = compute_drawdown(sample_prices["Close"])
    assert (dd <= 0).all()
    assert dd.iloc[0] == 0  # first value is at peak


def test_build_features_columns(sample_prices):
    features = build_features(sample_prices)
    expected = {"log_return", "vol_10d", "vol_20d", "vol_of_vol",
                "drawdown", "skewness_20d", "momentum_5d"}
    assert set(features.columns) == expected


def test_build_features_drops_nan(sample_prices):
    features = build_features(sample_prices)
    assert not features.isna().any().any()


def test_standardize_zero_mean(sample_prices):
    features = build_features(sample_prices)
    scaled, scaler = standardize(features)
    means = scaled.mean()
    assert all(abs(m) < 0.1 for m in means)


def test_build_features_raises_on_empty():
    with pytest.raises((ValueError, KeyError)):
        build_features(pd.DataFrame())
