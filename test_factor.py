import numpy as np
import pandas as pd
from evaluation import daily
from factor import GRID, baseline, modified


def fixture():
    j = np.arange(280, dtype=float)[:, None]
    k = np.arange(12, dtype=float)[None, :]

    def frame(a):
        return pd.DataFrame(a, index=pd.bdate_range("2020-01-01", periods=280))

    c = frame(10 + j * (1 + k / 10) + k)
    o = c.shift() * (1 + frame(np.sin(j + k) / 20))
    return dict(
        close=c,
        open=o,
        prev=c.shift(),
        turnover=frame((j + 3 * k) % 17 + 1),
        member=c.notna(),
    )


def test_definition():
    d = fixture()
    c = d["close"]
    s = baseline(d)
    r = c / c.shift() - 1
    z = (r.to_numpy() - r.mean(axis=1).to_numpy()[:, None]) ** 2
    v = z[1, 0]
    for value in z[2:, 0]:
        v = 0.9 * v + 0.1 * value
    assert s.iloc[:60].isna().all().all()
    np.testing.assert_allclose(s.iloc[-1, 0], -np.sqrt(v), atol=1e-12)


def test_forward_label_and_boundary():
    d = fixture()
    score = d["close"]
    days = score.index
    z = daily(score, d, days[10], days[19])
    assert z.gross.iloc[-2:].isna().all()
    expected = d["open"].iloc[12, -1] / d["open"].iloc[11, -1] - 1
    np.testing.assert_allclose(z.gross.iloc[0], expected)
    np.testing.assert_allclose(z.net.iloc[0], expected - 0.0025)
    assert z.turnover.iloc[1] == 0


def test_modified():
    d = fixture()
    m = modified(d, 0.9)
    assert (m.iloc[-1] <= baseline(d).iloc[-1] + 1e-10).all()


def test_prefix_invariance():
    d = fixture()
    small = {k: v.iloc[:-6] for k, v in d.items()}
    for fn in [baseline] + [lambda data, w=w: modified(data, w) for w in GRID]:
        pd.testing.assert_frame_equal(fn(d).iloc[:-6], fn(small), atol=1e-10)


def test_constant_score_no_long():
    d = fixture()
    s = d["member"].astype(float)
    z = daily(s, d, s.index[10], s.index[19])
    assert z["rank_ic"].isna().all() and z.gross.isna().all()
