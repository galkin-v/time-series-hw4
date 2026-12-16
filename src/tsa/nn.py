"""Глобальная нейросеть для квантильного прогноза: GRU-энкодер истории и MLP, выдающий P10, P50 и P90."""
import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn


@dataclass
class ModelConfig:
    context: int = 56
    hidden: int = 64
    mlp: int = 128
    dropout: float = 0.1
    lr: float = 1e-3
    batch_size: int = 256
    windows_per_epoch: int = 40000
    max_epochs: int = 30
    patience: int = 4
    min_history: int = 28
    quantiles: tuple = (0.1, 0.5, 0.9)
    seed: int = 42
    threads: int = 4

    def as_dict(self):
        return asdict(self)


class PanelWindows:
    """Нарезка окон из панели.

    Окно задаётся товаром p и точкой прогноза t: контекст - дни t-L..t-1, цель - t..t+H-1.
    Все значения окна делятся на масштаб s = 1 + среднее продаж в контексте.
    """

    def __init__(self, panel, is_open, context, horizon):
        self.Y = panel.values.astype(np.float32)
        self.days = panel.index
        self.codes = panel.columns
        self.open = is_open.reindex(panel.index).values.astype(np.float32)
        self.dow = np.eye(7, dtype=np.float32)[panel.index.dayofweek]
        self.L, self.H = context, horizon
        nz = self.Y > 0
        self.first = np.where(nz.any(0), nz.argmax(0), len(self.Y))

    def pos(self, date):
        return self.days.get_loc(date)

    def train_windows(self, last_target, min_history):
        """Все окна, у которых цель заканчивается не позже last_target, а до t есть min_history дней продаж."""
        t_max = self.pos(last_target) - self.H + 1
        ps, ts = [], []
        for p in range(self.Y.shape[1]):
            t0 = max(self.L, self.first[p] + min_history)
            t = np.arange(t0, t_max + 1)
            ps.append(np.full(len(t), p))
            ts.append(t)
        return np.concatenate(ps), np.concatenate(ts)

    def origin_windows(self, origins):
        n = self.Y.shape[1]
        ps = np.tile(np.arange(n), len(origins))
        ts = np.repeat([self.pos(o) for o in origins], n)
        return ps, ts

    def batch(self, p, t):
        ctx_pos = t[:, None] + np.arange(-self.L, 0)
        fut_pos = t[:, None] + np.arange(self.H)
        ctx = self.Y[ctx_pos, p[:, None]]
        s = 1.0 + ctx.mean(1)
        x = np.concatenate([(ctx / s[:, None])[..., None], self.open[ctx_pos][..., None], self.dow[ctx_pos]], -1)
        fut_pos_c = np.minimum(fut_pos, len(self.Y) - 1)
        fut = np.concatenate([self.dow[fut_pos_c], self.open[fut_pos_c][..., None]], -1)
        y = self.Y[fut_pos_c, p[:, None]] / s[:, None]
        mask = self.open[fut_pos_c] * (fut_pos < len(self.Y))
        t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        return t_(x), t_(fut), t_(np.log(s)[:, None]), t_(y), t_(mask), s


class QuantileGRU(nn.Module):
    """GRU читает контекст, MLP по скрытому состоянию, календарю будущих дней и log-масштабу
    выдаёт три квантиля на каждый шаг. P10 и P90 строятся как P50 минус и плюс
    неотрицательные отступы, поэтому квантили не пересекаются.
    """

    def __init__(self, horizon, hidden=64, mlp=128, dropout=0.1, n_in=9, n_fut=8):
        super().__init__()
        self.H = horizon
        self.enc = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + horizon * n_fut + 1, mlp), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp, mlp), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp, horizon * 3),
        )

    def forward(self, x, fut, logs):
        _, h = self.enc(x)
        z = torch.cat([h[-1], fut.flatten(1), logs], 1)
        o = self.head(z).view(-1, self.H, 3)
        mid = o[..., 1]
        lo = mid - nn.functional.softplus(o[..., 0])
        hi = mid + nn.functional.softplus(o[..., 2])
        return torch.stack([lo, mid, hi], -1)


def pinball_loss(pred, y, mask, quantiles):
    """Средний pinball loss по квантилям и рабочим дням."""
    q = torch.tensor(quantiles, dtype=pred.dtype)
    diff = y[..., None] - pred
    loss = torch.maximum(q * diff, (q - 1) * diff).mean(-1)
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def _eval_loss(model, data, windows, cfg):
    model.eval()
    p, t = windows
    tot, cnt = 0.0, 0.0
    with torch.no_grad():
        for b in range(0, len(p), 4096):
            x, fut, logs, y, mask, _ = data.batch(p[b:b + 4096], t[b:b + 4096])
            n = mask.sum().item()
            tot += pinball_loss(model(x, fut, logs), y, mask, cfg.quantiles).item() * n
            cnt += n
    return tot / cnt


def train(cfg, data, train_windows, val_windows=None, n_epochs=None, verbose=True):
    """Обучение с ранней остановкой по validation (если val_windows заданы) или фиксированное число эпох."""
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = QuantileGRU(data.H, cfg.hidden, cfg.mlp, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    p_all, t_all = train_windows
    epochs = n_epochs or cfg.max_epochs
    hist, best, best_state, bad = [], np.inf, None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        idx = rng.choice(len(p_all), size=min(cfg.windows_per_epoch, len(p_all)), replace=False)
        losses = []
        for b in range(0, len(idx), cfg.batch_size):
            j = idx[b:b + cfg.batch_size]
            x, fut, logs, y, mask, _ = data.batch(p_all[j], t_all[j])
            loss = pinball_loss(model(x, fut, logs), y, mask, cfg.quantiles)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        row = {"epoch": ep, "train_loss": float(np.mean(losses))}
        if val_windows is not None:
            row["val_loss"] = _eval_loss(model, data, val_windows, cfg)
            if row["val_loss"] < best - 1e-5:
                best, best_state, bad = row["val_loss"], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
        hist.append(row)
        if verbose:
            print(f"  эпоха {ep:2d}  train {row['train_loss']:.4f}  val {row.get('val_loss', float('nan')):.4f}"
                  f"  ({time.time() - t0:.1f} c)")
        if val_windows is not None and bad >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def predict(model, data, origins):
    """Квантили для всех товаров панели из каждой точки прогноза (в штуках)."""
    model.eval()
    p, t = data.origin_windows(origins)
    out = []
    with torch.no_grad():
        for b in range(0, len(p), 4096):
            x, fut, logs, _, _, s = data.batch(p[b:b + 4096], t[b:b + 4096])
            q = model(x, fut, logs).numpy() * s[:, None, None]
            out.append(q)
    q = np.clip(np.concatenate(out), 0, None)
    H = data.H
    steps = np.tile(np.arange(1, H + 1), len(p))
    pos = np.repeat(t, H) + steps - 1
    q = q.reshape(-1, 3)
    q[data.open[pos] == 0] = 0.0
    return pd.DataFrame({
        "stock_code": np.repeat(data.codes.values[p], H),
        "origin": data.days[np.repeat(t, H)],
        "date": data.days[pos],
        "step": steps,
        "p10": q[:, 0], "p50": q[:, 1], "p90": q[:, 2],
    })
