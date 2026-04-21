# regime-feature-engine

Feature engineering domain service for market regime detection.

## Bounded Context

Transforms raw OHLCV market data into a 10-dimensional feature matrix capturing return dynamics, volatility structure, and drawdown behaviour.

## Installation

```bash
pip install git+https://github.com/govid13427742/regime-feature-engine.git@main
```

## API

| Function | Description |
|----------|-------------|
| `build_features(df)` | Build full feature matrix from raw OHLCV data |
| `standardize(features)` | Z-score standardize all feature columns |

## Features Produced

`log_return`, `vol_10d`, `vol_20d`, `vol_of_vol`, `drawdown`, `skewness_20d`, `kurtosis_20d`, `momentum_5d`, `parkinson_vol` (optional), `volume_change` (optional)

## Output Contract

`build_features()` returns a `pd.DataFrame`:
- **Index**: `pd.DatetimeIndex`
- **Guarantees**: No NaN, no inf, sorted by date

`standardize()` returns `(pd.DataFrame, StandardScaler)`:
- Z-score normalized features with mean ~0 and std ~1

## Dependencies

- numpy, pandas, scikit-learn
