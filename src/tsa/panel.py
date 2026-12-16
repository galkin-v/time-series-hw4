"""Временное разбиение, отбор товаров и группы по регулярности спроса."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)


@dataclass
class Split:
    """Разбиение по времени.

    Точка прогноза (origin) - первый прогнозируемый день, модель видит историю до него.
    """

    horizon: int
    train_end: pd.Timestamp
    val_origins: list
    test_origins: list

    @property
    def val_start(self):
        return self.val_origins[0]

    @property
    def test_start(self):
        return self.test_origins[0]

    @property
    def end(self):
        return self.test_origins[-1] + (self.horizon - 1) * DAY

    def table(self, start):
        h = (self.horizon - 1) * DAY
        rows = [
            ("train", start, self.train_end, "-"),
            ("validation", self.val_start, self.test_start - DAY, len(self.val_origins)),
            ("test", self.test_start, self.end, len(self.test_origins)),
        ]
        out = pd.DataFrame(rows, columns=["часть", "начало", "конец", "точек прогноза"])
        out["дней"] = (out["конец"] - out["начало"]).dt.days + 1
        out["начало"] = out["начало"].dt.date
        out["конец"] = out["конец"].dt.date
        out.attrs["origins"] = {"validation": [(o.date(), (o + h).date()) for o in self.val_origins],
                                "test": [(o.date(), (o + h).date()) for o in self.test_origins]}
        return out


def make_split(days, horizon=14, n_val=3, n_test=7, step=7):
    """Последние n_test точек прогноза с шагом step - test, перед ним n_val точек - validation.

    Прогнозы последней точки каждой части заканчиваются ровно на её границе,
    поэтому validation не залезает в test, а train - в validation.
    """
    end = days[-1]
    last_test = end - (horizon - 1) * DAY
    test = [last_test - k * step * DAY for k in reversed(range(n_test))]
    last_val = test[0] - horizon * DAY
    val = [last_val - k * step * DAY for k in reversed(range(n_val))]
    return Split(horizon, val[0] - DAY, val, test)


def product_stats(panel, is_open, until):
    """Статистики товаров по данным до даты until включительно (рабочие дни с первой продажи)."""
    hist = panel.loc[:until]
    op = is_open.loc[:until].values
    first = (hist > 0).idxmax().where((hist > 0).any())
    rows = []
    for code in hist.columns:
        if pd.isna(first[code]):
            rows.append({"stock_code": code, "first_sale": pd.NaT, "sale_days": 0})
            continue
        s = hist[code].values[(hist.index >= first[code]) & op]
        nz = s[s > 0]
        rows.append({
            "stock_code": code,
            "first_sale": first[code],
            "days_on_sale": len(s),
            "sale_days": len(nz),
            "share_sale_days": len(nz) / len(s),
            "mean_daily": s.mean(),
            "total": s.sum(),
            "cv2_nonzero": (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else np.nan,
        })
    return pd.DataFrame(rows).set_index("stock_code")


def select_products(panel, is_open, split, min_age_days=90, min_sale_days=10, recent_days=28):
    """Правила включения товара в панель (считаются только по train).

    Товар продаётся не меньше min_age_days дней до конца train, в train у него
    не меньше min_sale_days дней с продажами и хотя бы одна продажа за последние recent_days дней.
    """
    st = product_stats(panel, is_open, split.train_end)
    recent = (panel.loc[split.train_end - (recent_days - 1) * DAY:split.train_end] > 0).sum()
    st["recent_sale_days"] = recent.reindex(st.index)
    rules = {
        f"продаётся >= {min_age_days} дней до конца train":
            st["first_sale"] <= split.train_end - min_age_days * DAY,
        f">= {min_sale_days} дней с продажами в train": st["sale_days"] >= min_sale_days,
        f"есть продажи за последние {recent_days} дней train": st["recent_sale_days"] > 0,
    }
    ok = pd.Series(True, index=st.index)
    funnel = [("все товары", len(st))]
    for name, cond in rules.items():
        ok &= cond.fillna(False)
        funnel.append((name, int(ok.sum())))
    st["included"] = ok
    return st, pd.DataFrame(funnel, columns=["правило", "товаров осталось"])


GROUP_ORDER = ["частые", "средние", "редкие"]


def demand_groups(share_sale_days, bounds=(0.2, 0.4)):
    """Группы по доле рабочих дней с продажами: редкие < 0.2 <= средние < 0.4 <= частые."""
    lo, hi = bounds
    g = np.where(share_sale_days >= hi, "частые", np.where(share_sale_days >= lo, "средние", "редкие"))
    return pd.Series(pd.Categorical(g, categories=GROUP_ORDER), index=share_sale_days.index, name="group")
