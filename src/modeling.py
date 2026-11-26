"""Reproducible demonstrations on fictional data only."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor


def features(df):
    d = df['day_of_season'].to_numpy(dtype=float)
    year = df['year'].to_numpy(dtype=float)
    dt = pd.to_datetime(df['date'])
    X = pd.DataFrame(index=df.index)
    X['trend'] = (year - 2015) / 10
    X['day'] = d / 84
    for order in [1, 2, 3]:
        X[f'sin_{order}'] = np.sin(2 * np.pi * order * d / 84)
        X[f'cos_{order}'] = np.cos(2 * np.pi * order * d / 84)
    X['weekend'] = (dt.dt.weekday >= 5).astype(float)
    X['fictional_disruption_2020'] = (year == 2020).astype(float)
    X['fictional_disruption_2021'] = (year == 2021).astype(float)
    return X


def predict(train, test, method):
    X_train, X_test = features(train), features(test)
    y = train['applications'].to_numpy(dtype=float)
    if method == 'Fourier + Ridge':
        model = Ridge(alpha=3.0)
        model.fit(X_train, np.log1p(y))
        pred = np.expm1(model.predict(X_test))
    elif method == 'Random Forest':
        model = RandomForestRegressor(n_estimators=120, min_samples_leaf=3, max_features=0.8, random_state=42, n_jobs=1)
        model.fit(X_train, y)
        pred = model.predict(X_test)
    elif method == 'Negative Binomial':
        # Demonstration GLM with fixed, explicitly chosen dispersion.
        # The alpha=0.1 here is illustrative, not estimated from university data.
        model = sm.GLM(y, sm.add_constant(X_train, has_constant='add'), family=sm.families.NegativeBinomial(alpha=0.1))
        result = model.fit(maxiter=200)
        pred = result.predict(sm.add_constant(X_test, has_constant='add'))
    elif method == 'CatBoost':
        model = CatBoostRegressor(iterations=160, depth=4, learning_rate=0.07, loss_function='RMSE', random_seed=42, verbose=False, thread_count=1)
        model.fit(X_train, y)
        pred = model.predict(X_test)
    else:
        raise ValueError(f'Unknown method: {method}')
    return np.maximum(np.asarray(pred, dtype=float), 0.0)


def rmsle(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((np.log1p(np.maximum(y_true, 0)) - np.log1p(np.maximum(y_pred, 0))) ** 2)))

METHODS = ['Fourier + Ridge', 'Random Forest', 'Negative Binomial', 'CatBoost']

def validate(df, years=(2021, 2022, 2023)):
    records = []
    for target in years:
        train = df[df['year'] < target].copy()
        test = df[df['year'] == target].copy()
        for method in METHODS:
            pred = predict(train, test, method)
            records.append({'test_year': target, 'model': method, 'RMSLE': rmsle(test['applications'], pred)})
    return pd.DataFrame(records)
