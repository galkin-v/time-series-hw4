"""Вероятностный сезонный наивный прогноз с недельной сезонностью."""
import numpy as np
import pandas as pd


def seasonal_naive_quantiles(panel, is_open, origins, horizon, season=7, window=56, quantiles=(0.1, 0.9)):
    """P50 - продажи в тот же день недели неделю назад (для шагов 8-14 - две недели назад).

    P10 и P90 - P50 плюс эмпирические квантили ошибок такого же прогноза за последние
    window дней перед точкой прогноза (отдельно для прогноза на одну и на две недели вперёд).
    Отрицательные границы обрезаются нулём, в закрытые дни прогноз равен нулю.
    """
    Y = panel.values
    op = is_open.reindex(panel.index).values
    days = panel.index
    out = []
    for o in origins:
        i = days.get_loc(o)
        steps = np.arange(1, horizon + 1)
        k = np.ceil(steps / season).astype(int)
        p50 = Y[i + steps - 1 - season * k]
        lo, hi = np.empty_like(p50), np.empty_like(p50)
        for kk in np.unique(k):
            lag = season * kk
            t = np.arange(i - window, i)
            t = t[op[t]]
            err = Y[t] - Y[t - lag]
            q_lo, q_hi = np.quantile(err, quantiles, axis=0)
            lo[k == kk] = q_lo
            hi[k == kk] = q_hi
        p10 = np.clip(p50 + lo, 0, None)
        p90 = np.maximum(p50 + hi, 0)
        p10, p90 = np.minimum(p10, p50), np.maximum(p90, p50)
        closed = ~op[i:i + horizon]
        for a in (p10, p50, p90):
            a[closed] = 0.0
        dates = days[i:i + horizon]
        n = Y.shape[1]
        out.append(pd.DataFrame({
            "stock_code": np.tile(panel.columns.values, horizon),
            "origin": o,
            "date": np.repeat(dates, n),
            "step": np.repeat(steps, n),
            "p10": p10.ravel(), "p50": p50.ravel(), "p90": p90.ravel(),
        }))
    return pd.concat(out, ignore_index=True)
