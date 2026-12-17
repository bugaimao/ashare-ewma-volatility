"""指数加权移动平均波动率 · higher scores rank first."""

import numpy as np


def baseline(data):
    returns = data["close"] / data["prev"] - 1
    market = returns.where(data["member"]).mean(axis=1)
    shock = returns.sub(market, axis=0).pow(2)
    variance = shock.ewm(alpha=0.1, adjust=False, min_periods=60, ignore_na=True).mean()
    return -np.sqrt(variance).where(shock.notna())


GRID = [0.85, 0.90, 0.95]


def modified(data, decay):
    # Give an equal-sized downside surprise twice the variance weight.
    ret = data["close"] / data["prev"] - 1
    dev = ret.sub(ret.where(data["member"]).mean(axis=1), axis=0)
    shock = dev.pow(2) * np.where(dev < 0, 2.0, 1.0)
    variance = shock.ewm(
        alpha=1 - decay, adjust=False, min_periods=60, ignore_na=True
    ).mean()
    return -np.sqrt(variance).where(dev.notna())
