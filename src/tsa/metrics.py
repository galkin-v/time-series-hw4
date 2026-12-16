"""Метрики квантильного прогноза."""
import numpy as np
import pandas as pd


def pinball(y, q, tau):
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def quantile_metrics(df):
    """MAE для P50, pinball для трёх квантилей, покрытие и средняя ширина интервала P10-P90."""
    y = df["y"].values
    rec = {
        "MAE (P50)": float(np.mean(np.abs(y - df["p50"].values))),
        "pinball P10": pinball(y, df["p10"], 0.1),
        "pinball P50": pinball(y, df["p50"], 0.5),
        "pinball P90": pinball(y, df["p90"], 0.9),
    }
    rec["pinball среднее"] = np.mean([rec["pinball P10"], rec["pinball P50"], rec["pinball P90"]])
    rec["покрытие P10-P90"] = float(np.mean((y >= df["p10"].values) & (y <= df["p90"].values)))
    rec["ширина P10-P90"] = float(np.mean(df["p90"].values - df["p10"].values))
    return pd.Series(rec)


def metrics_table(fc, by=("model",)):
    """Метрики по группам строк таблицы прогнозов."""
    return fc.groupby(list(by), observed=True, sort=False).apply(quantile_metrics, include_groups=False)


def comparison_table(fc, group_col="group", model_order=None):
    """Единая таблица: метрики для всех товаров и для каждой группы, нейросеть и baseline рядом."""
    overall = metrics_table(fc).assign(**{group_col: "все товары"}).set_index(group_col, append=True)
    by_group = metrics_table(fc, ("model", group_col))
    tab = pd.concat([overall, by_group]).unstack("model")
    if model_order:
        tab = tab.reindex(columns=model_order, level="model")
    order = ["все товары"] + [g for g in fc[group_col].cat.categories if g in tab.index]
    return tab.reindex(order)
