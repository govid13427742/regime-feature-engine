"""
Feature engineering for regime detection.

Constructs financial features that capture return dynamics, volatility
structure, and drawdown behaviour — the primary signals for distinguishing
between calm, stressed, and crash market environments.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute continuously-compounded (log) returns."""
    return np.log(prices / prices.shift(1))


def compute_rolling_volatility(
    log_returns: pd.Series, window: int
) -> pd.Series:
    """Annualised rolling volatility (std of log returns * sqrt(252))."""
    return log_returns.rolling(window).std() * np.sqrt(252)


def compute_drawdown(prices: pd.Series) -> pd.Series:
    """
    Running drawdown from the cumulative maximum.

    Returns a non-positive series: 0 at peaks, negative during drawdowns.
    """
    cummax = prices.cummax()
    return (prices - cummax) / cummax


def compute_volatility_of_volatility(
    rolling_vol: pd.Series, window: int = 20
) -> pd.Series:
    """
    Rolling standard deviation of realised volatility — a proxy for
    volatility clustering intensity.
    """
    return rolling_vol.rolling(window).std()


def compute_volume_change(volume: pd.Series) -> pd.Series:
    """Percentage change in daily volume."""
    return volume.pct_change()


def compute_rolling_skewness(
    log_returns: pd.Series, window: int = 20
) -> pd.Series:
    """Rolling skewness of returns — negative skew indicates crash asymmetry."""
    return log_returns.rolling(window).skew()


def compute_rolling_kurtosis(
    log_returns: pd.Series, window: int = 20
) -> pd.Series:
    """Rolling excess kurtosis — heavy tails signal extreme-move regimes."""
    return log_returns.rolling(window).kurt()


def compute_momentum(
    log_returns: pd.Series, window: int = 5
) -> pd.Series:
    """Short-term directional momentum (rolling mean of log returns)."""
    return log_returns.rolling(window).mean()


def compute_parkinson_volatility(
    high: pd.Series, low: pd.Series, window: int = 20
) -> pd.Series:
    """
    Parkinson (1980) range-based volatility estimator.

    More efficient than close-to-close volatility because it incorporates
    intraday price range information.
    """
    log_hl = np.log(high / low)
    return np.sqrt((log_hl ** 2).rolling(window).mean() / (4 * np.log(2))) * np.sqrt(252)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature matrix from raw OHLCV data.

    Features
    --------
    log_return        : daily log return
    vol_10d           : 10-day annualised rolling volatility
    vol_20d           : 20-day annualised rolling volatility
    vol_of_vol        : rolling std of 20-day volatility (clustering proxy)
    drawdown          : running drawdown from cumulative high
    skewness_20d      : rolling 20-day return skewness (crash asymmetry)
    kurtosis_20d      : rolling 20-day excess kurtosis (tail heaviness)
    momentum_5d       : 5-day directional momentum
    parkinson_vol     : Parkinson range-based volatility (if High/Low available)
    volume_change     : daily volume percent change (if Volume available)

    Returns
    -------
    pd.DataFrame
        Feature matrix aligned with the input index (NaN rows dropped).
    """
    close = df["Close"]
    features = pd.DataFrame(index=df.index)

    features["log_return"] = compute_log_returns(close)
    features["vol_10d"] = compute_rolling_volatility(features["log_return"], 10)
    features["vol_20d"] = compute_rolling_volatility(features["log_return"], 20)
    features["vol_of_vol"] = compute_volatility_of_volatility(features["vol_20d"])
    features["drawdown"] = compute_drawdown(close)
    features["skewness_20d"] = compute_rolling_skewness(features["log_return"])
    features["kurtosis_20d"] = compute_rolling_kurtosis(features["log_return"])
    features["momentum_5d"] = compute_momentum(features["log_return"])

    # Parkinson volatility requires High and Low columns
    if "High" in df.columns and "Low" in df.columns:
        features["parkinson_vol"] = compute_parkinson_volatility(
            df["High"], df["Low"]
        )

    # Volume may be zero or absent for some instruments (e.g. index proxies)
    if "Volume" in df.columns and df["Volume"].sum() > 0:
        features["volume_change"] = compute_volume_change(df["Volume"])

    # Drop incomplete rows produced by rolling windows, and replace
    # any infinities (e.g. pct_change from zero volume) with NaN first
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.dropna(inplace=True)

    return features


def standardize(features: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Z-score standardise all feature columns.

    Returns the transformed DataFrame and the fitted scaler (for inverse
    transforms or applying to out-of-sample data).
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features.values)
    return (
        pd.DataFrame(scaled, index=features.index, columns=features.columns),
        scaler,
    )
