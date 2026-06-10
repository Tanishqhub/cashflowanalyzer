# src/feature_engineering.py
def create_time_features(df):
    """Create temporal features"""
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    df['quarter'] = df['Date'].dt.quarter
    df['day_of_week'] = df['Date'].dt.dayofweek

    return df


def create_lag_features(df, columns, lags=[1, 3, 6, 12]):
    """Create lagged features for time series"""
    for col in columns:
        for lag in lags:
            df[f'{col}_lag_{lag}'] = df.groupby('ticker')[col].shift(lag)

    return df


def create_rolling_features(df, columns, windows=[3, 6, 12]):
    """Create rolling statistics"""
    for col in columns:
        for window in windows:
            df[f'{col}_rolling_mean_{window}'] = df.groupby('ticker')[col].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            df[f'{col}_rolling_std_{window}'] = df.groupby('ticker')[col].transform(
                lambda x: x.rolling(window, min_periods=1).std()
            )

    return df