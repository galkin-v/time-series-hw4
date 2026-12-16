"""Функции для графиков."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#2a6fdb", "#e4572e", "#29a36a", "#8e44ad", "#f2a541", "#555555", "#17becf"]


def setup_style():
    plt.rcParams.update(
        {
            "figure.figsize": (13, 4.2),
            "figure.dpi": 100,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "legend.frameon": False,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
        }
    )


def plot_quantile_forecast(history, actual, fc, title, ax=None, color=PALETTE[0], label="прогноз"):
    """История, факт на горизонте, P50 и интервал P10-P90."""
    ax = ax or plt.subplots()[1]
    ax.plot(history.index, history.values, color="black", lw=0.9, label="история")
    ax.plot(actual.index, actual.values, color="black", lw=1.4, ls="--", marker="o", ms=3, label="факт")
    ax.fill_between(fc["date"], fc["p10"], fc["p90"], color=color, alpha=0.25, label=f"{label}: P10-P90")
    ax.plot(fc["date"], fc["p50"], color=color, lw=1.8, label=f"{label}: P50")
    ax.axvline(fc["date"].iloc[0] - pd.Timedelta(hours=12), color="grey", lw=0.8, ls=":")
    ax.set_title(title)
    ax.set_ylabel("Продажи, шт.")
    ax.legend(loc="upper left", fontsize=8)
    return ax


def plot_examples(panel, codes, titles, title, n_days=None):
    """Несколько рядов панели друг под другом."""
    fig, axes = plt.subplots(len(codes), 1, figsize=(13, 2.3 * len(codes)), sharex=True)
    for ax, c, t in zip(np.atleast_1d(axes), codes, titles):
        s = panel[c] if n_days is None else panel[c].iloc[-n_days:]
        ax.bar(s.index, s.values, width=1.0, color=PALETTE[0])
        ax.set_title(t, fontsize=10, loc="left")
        ax.set_ylabel("шт.")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig
