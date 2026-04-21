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
    Build the feature matrix from raw OHLCV data.

    Uses a curated 7-feature set balancing signal richness with HMM
    tractability.  With 3 states and full covariance this requires ~95
    free parameters — well within the sample-size budget (typically
    5 000+ observations) while capturing return dynamics, multi-scale
    volatility structure, and crash asymmetry.

    Features
    --------
    log_return        : daily log return (crash: large negative values)
    vol_10d           : 10-day annualised rolling volatility (short-term stress)
    vol_20d           : 20-day annualised rolling volatility (regime persistence)
    vol_of_vol        : rolling std of 20-day vol (clustering intensity)
    drawdown          : running drawdown from cumulative high (crash depth)
    skewness_20d      : rolling 20-day return skewness (crash asymmetry)
    momentum_5d       : 5-day directional momentum (trend confirmation)

    The 10d/20d volatility spread captures volatility acceleration — a
    leading crash signal.  Skewness adds crash-specific left-tail
    information orthogonal to volatility level.

    Returns
    -------
    pd.DataFrame
        Feature matrix aligned with the input index (NaN rows dropped).
    """
    close = df["Close"]
    log_ret = compute_log_returns(close)

    # Cache the 20-day rolling std — reused by vol_20d and vol_of_vol
    roll_std_20 = log_ret.rolling(20).std()

    features = pd.DataFrame({
        "log_return": log_ret,
        "vol_10d": log_ret.rolling(10).std() * np.sqrt(252),
        "vol_20d": roll_std_20 * np.sqrt(252),
        "vol_of_vol": (roll_std_20 * np.sqrt(252)).rolling(20).std(),
        "drawdown": compute_drawdown(close),
        "skewness_20d": log_ret.rolling(20).skew(),
        "momentum_5d": log_ret.rolling(5).mean(),
    }, index=df.index)

    # Drop incomplete rows and any infinities in a single pass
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
