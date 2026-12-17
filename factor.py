"""指数加权移动平均波动率 · higher scores rank first."""

import numpy as np


def baseline(data):
    returns = data["close"] / data["prev"] - 1
    market = returns.where(data["member"]).mean(axis=1)
    shock = returns.sub(market, axis=0).pow(2)
    variance = shock.ewm(alpha=0.1, adjust=False, min_periods=60, ignore_na=True).mean()
    return -np.sqrt(variance).where(shock.notna())
