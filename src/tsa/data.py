"""Загрузка Online Retail, очистка транзакций и панель дневных рядов по товарам."""
import io
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def load_raw(data_dir=DEFAULT_DATA_DIR):
    """Читает датасет, при необходимости скачивает его с UCI. Кэш хранится в parquet."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "online_retail.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    xlsx = data_dir / "Online Retail.xlsx"
    if not xlsx.exists():
        with urllib.request.urlopen(DATA_URL) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            zf.extract("Online Retail.xlsx", data_dir)
    df = pd.read_excel(
        xlsx,
        dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str},
    )
    df.to_parquet(cache)
    return df


@dataclass
class CleaningReport:
    steps: dict = field(default_factory=dict)
    cancelled: pd.DataFrame = None  # пары "покупка - её отмена"

    def as_frame(self):
        return pd.DataFrame([{"шаг": k, "удалено строк": v} for k, v in self.steps.items()])


def cancelled_purchases(purchases, raw):
    """Покупки, которые потом отменили: индекс покупки, её дата и дата отмены.

    Каждой отмене (счёт C...) ставится в пару последняя покупка до неё
    с тем же покупателем, товаром и количеством.
    """
    canc = raw[raw["InvoiceNo"].str.startswith("C") & raw["CustomerID"].notna()]
    canc = canc.assign(Quantity=-canc["Quantity"])[["CustomerID", "StockCode", "Quantity", "InvoiceDate"]]
    p = purchases[purchases["CustomerID"].notna()].reset_index()
    p = p[["index", "CustomerID", "StockCode", "Quantity", "InvoiceDate"]].rename(columns={"InvoiceDate": "pdate"})
    m = pd.merge_asof(canc.sort_values("InvoiceDate"), p.sort_values("pdate"), left_on="InvoiceDate",
                      right_on="pdate", by=["CustomerID", "StockCode", "Quantity"], direction="backward")
    m = m.dropna(subset=["index"]).drop_duplicates("index")
    m["index"] = m["index"].astype(int)
    return m.rename(columns={"InvoiceDate": "cancel_date", "pdate": "purchase_date"})


def clean_transactions(raw):
    """Убирает отмены, возвраты, нулевые цены, дубликаты, служебные коды и отменённые покупки."""
    rep = CleaningReport()
    out = raw.copy()
    n = len(out)
    out = out[~out["InvoiceNo"].str.startswith("C")]
    rep.steps["счета-отмены (C...)"] = n - len(out)
    n = len(out)
    out = out[out["Quantity"] > 0]
    rep.steps["Quantity <= 0"] = n - len(out)
    n = len(out)
    out = out[out["UnitPrice"] > 0]
    rep.steps["UnitPrice <= 0"] = n - len(out)
    n = len(out)
    out = out.drop_duplicates()
    rep.steps["полные дубликаты"] = n - len(out)
    n = len(out)
    # у товаров код из пяти цифр (иногда с буквой), остальное - почтовые сборы, комиссии, сертификаты и т.п.
    out = out[out["StockCode"].str.match(r"^\d{5}")]
    rep.steps["служебные коды (POST, DOT, M, ...)"] = n - len(out)
    n = len(out)
    rep.cancelled = cancelled_purchases(out, raw)
    out = out.drop(index=rep.cancelled["index"])
    rep.steps["покупки, которые потом отменили"] = n - len(out)
    out = out.assign(Date=out["InvoiceDate"].dt.normalize())
    return out.reset_index(drop=True), rep


@dataclass
class StoreCalendar:
    """Календарь работы магазина: день рабочий, если в нём есть хотя бы один счёт."""

    days: pd.DataFrame  # колонки: is_open, n_invoices

    @classmethod
    def from_transactions(cls, raw, drop_last_partial_day=True):
        dates = raw["InvoiceDate"].dt.normalize()
        n_inv = raw.groupby(dates)["InvoiceNo"].nunique()
        idx = pd.date_range(dates.min(), dates.max(), freq="D")
        # последний день выгружен не полностью
        if drop_last_partial_day:
            idx = idx[:-1]
        cal = pd.DataFrame(index=idx)
        cal.index.name = "date"
        cal["n_invoices"] = n_inv.reindex(idx).fillna(0).astype(int)
        cal["is_open"] = cal["n_invoices"] > 0
        return cls(cal)

    @property
    def index(self):
        return self.days.index

    @property
    def is_open(self):
        return self.days["is_open"]


def build_panel(clean, calendar, value="Quantity"):
    """Панель дневных продаж: строки - календарные дни, столбцы - товары (StockCode)."""
    panel = clean.pivot_table(index="Date", columns="StockCode", values=value, aggfunc="sum")
    panel = panel.reindex(calendar.index).fillna(0.0).astype(np.float32)
    panel.index.name = "date"
    panel.columns.name = "stock_code"
    return panel


def descriptions(clean):
    """Самое частое описание для каждого товара."""
    return clean.groupby("StockCode")["Description"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "")
