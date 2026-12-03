"""Investigación dic-2026 (13ª parte): NO DEVOLVER BENEFICIO y GESTIÓN SEGÚN EL TIPO DE MERCADO (ideas de Oier, 3-dic).

Oier: "potencialmente estás ganando mucho dinero en algunos momentos, pero si se gira el mercado acabas no ganando"
y "depende de si la tendencia es grande o no: una estrategia en la que se tomen beneficios menos a menudo y otra
más a menudo". Hoy la gestión es siempre la misma (ancha): parciales a 1.5 / 3 ATR, stop a la entrada tras la parcial 1
y stop que persigue a 3 ATR desde la parcial 1. Entre la entrada y la parcial 1 no hay protección.

Variantes (fijadas ANTES de ver resultados). Señal, tamaño (75 %), cartera y costes = producción v6.
  A   actual (ANCHA siempre).
  T   AJUSTADA siempre: parciales a 1.0 / 2.0 ATR, stop a la entrada a +1 ATR, persigue 2 ATR desde la parcial 1.
  P1  ancha + stop a la entrada en cuanto va +1 ATR a favor (protección antes de la parcial 1).
  P2  ancha + no devolver más de la mitad: desde +1 ATR de ganancia máxima, el stop asegura el 50 % de esa ganancia.
  P3  P1 + P2.
  Según el tipo de mercado AL ENTRAR (dato del cierre anterior): tendencia fuerte -> ANCHA; si no -> AJUSTADA.
  G1  fuerte si ADX(14) >= 30.
  G2  fuerte si la "eficiencia" de 30 días (avance neto / recorrido total) >= 0.30.
  G3  fuerte si el precio está a >= 15 % de su media de 200 días (macro de la propia moneda).
  G4  como G3 pero mirando solo BTC para las tres monedas (macro del mercado).
  G5  G1 + P2 (régimen por ADX y, además, no devolver más de la mitad).
Criterio (el de siempre): ganar a A en ambas mitades y en >= 2 de 3 tercios, sin más caída ni más meses en rojo.
Para las G, además: ganar también a T (si no, el régimen no aporta: bastaría con ajustar siempre).
Salida: results/research_2026_11m.txt y .csv
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_11g as m11g  # noqa: E402
import research_2026_11k as m11k  # noqa: E402
from bot.indicators import adx, atr, sma  # noqa: E402
from bot.strategies import trend_ema  # noqa: E402

COST, APR, WEIGHTS = m11k.COST, m11k.APR, m11k.WEIGHTS
STOP_ATR, MIN_TRADE, PB_ATR, RESTOP_K = m11k.STOP_ATR, m11k.MIN_TRADE, m11k.PB_ATR, m11k.RESTOP_K
FAST, SLOW, N, ADX_MIN = m11k.FAST, m11k.SLOW, m11k.N, m11k.ADX_MIN
F = m11k.BASE_F

WIDE = dict(pt=(1.5, 3.0), trail=3.0, be=None)
TIGHT = dict(pt=(1.0, 2.0), trail=2.0, be=1.0)


@dataclass(frozen=True)
class Var:
    name: str
    mode: str = "wide"      # "wide" | "tight" | "regime"
    regime: str | None = None   # "adx" | "er" | "d200" | "btc200"
    be: float | None = None     # stop a la entrada al ir +be ATR (en modo ancho)
    lock: bool = False          # asegurar el 50 % de la ganancia máxima desde +1 ATR


VARIANTS = [
    Var("A actual (ancha siempre)"),
    Var("T ajustada siempre", "tight"),
    Var("P1 ancha + stop a entrada a +1 ATR", be=1.0),
    Var("P2 ancha + asegura 50 % del máximo", lock=True),
    Var("P3 P1 + P2", be=1.0, lock=True),
    Var("G1 régimen ADX>=30", "regime", "adx"),
    Var("G2 régimen eficiencia 30d>=0.30", "regime", "er"),
    Var("G3 régimen 200d propia >=15 %", "regime", "d200"),
    Var("G4 régimen 200d de BTC >=15 %", "regime", "btc200"),
    Var("G5 G1 + asegura 50 %", "regime", "adx", lock=True),
]


def regime_table(d: pd.DataFrame, d_btc: pd.DataFrame) -> pd.DataFrame:
    """True = tendencia fuerte, por día (con el cierre del día anterior)."""
    c = d.close
    er = (c - c.shift(30)).abs() / c.diff().abs().rolling(30).sum()
    cb = d_btc.close.reindex(d.index).ffill()
    out = pd.DataFrame({
        "adx": adx(d, N) >= 30,
        "er": er >= 0.30,
        "d200": (c / sma(c, 200) - 1).abs() >= 0.15,
        "btc200": (cb / sma(cb, 200) - 1).abs() >= 0.15,
    }, index=d.index)
    return out.shift(1).fillna(False)


def simulate(h, d, v: Var, capital, cost_pct, apr, reg: pd.DataFrame | None):
    sig_d = trend_ema.signals(d, fast=FAST, slow=SLOW, adx_n=N, adx_min=ADX_MIN, allow_short=True).shift(1)
    day_atr = atr(d, N).shift(1)
    s = base.Sleeve(cash=capital)
    s.ref, s.pb = 0.0, 0.0
    g = {"p": WIDE, "strong": 0, "weak": 0}
    eq = np.empty(len(h))
    closes, opens = h["close"].values, h["open"].values
    last_day, cur_sig = None, 0
    hourly_rate = apr / (365 * 24)

    def swap_cost(usd, short):
        return abs(usd) * (cost_pct + (base.SHORT_EXTRA_PCT if short else 0.0)) + base.GAS_USD

    def mtm(px):
        return s.cash + s.side * s.qty * px if s.side else s.cash

    def close_part(px, frac_, kind, t):
        q = s.qty * frac_
        c = swap_cost(q * px, s.side == -1)
        s.cash += (q * px - c) if s.side == 1 else (-(q * px) - c)
        s.realized_trade += s.side * q * (px - s.entry) - c
        s.qty -= q
        s.fees += c
        if s.qty <= 1e-12 or frac_ >= 0.999:
            s.trades.append((t, kind, s.realized_trade))
            s.side, s.qty, s.full_qty, s.pt_done, s.realized_trade = 0, 0.0, 0.0, 0, 0.0

    def params(day):
        if v.mode == "wide":
            return dict(WIDE, be=v.be)
        if v.mode == "tight":
            return TIGHT
        strong = bool(reg.loc[day, v.regime]) if reg is not None and day in reg.index else True
        g["strong" if strong else "weak"] += 1
        return WIDE if strong else TIGHT

    def open_pos(px, side, a, t, day):
        usd = mtm(px) * F
        if usd < MIN_TRADE or np.isnan(a):
            return
        c = swap_cost(usd, side == -1)
        q = usd / px
        s.cash += (-usd if side == 1 else usd) - c
        s.side, s.qty, s.full_qty, s.entry = side, q, q, px
        s.atr_e, s.extreme, s.pt_done, s.realized_trade = a, px, 0, -c
        s.stop = px - side * STOP_ATR * a
        s.ref, s.pb = px, 0.0
        s.fees += c
        g["p"] = params(day)

    def rebuy(px, a):
        q = s.full_qty - s.qty
        if q * px < MIN_TRADE:
            return
        c = swap_cost(q * px, s.side == -1)
        s.cash += (-(q * px) if s.side == 1 else q * px) - c
        s.entry = (s.entry * s.qty + px * q) / (s.qty + q)
        s.qty += q
        s.fees += c
        s.realized_trade -= c
        s.pt_done, s.ref, s.pb = 0, px, 0.0
        if not np.isnan(a):
            s.atr_e = a
            ns = px - s.side * RESTOP_K * a
            s.stop = max(s.stop, ns) if s.side == 1 else min(s.stop, ns)

    for i, t in enumerate(h.index):
        day = t.normalize()
        px = closes[i]
        a_day = day_atr.get(day, np.nan)
        if day != last_day:
            last_day = day
            sig = sig_d.get(day, np.nan)
            if not np.isnan(sig):
                cur_sig = int(sig)
                o = opens[i]
                if s.side and cur_sig != s.side:
                    close_part(o, 1.0, "señal", t)
                if cur_sig != 0 and s.side == 0 and s.stopped_day != day:
                    open_pos(o, cur_sig, a_day, t, day)
        if s.side == -1:
            c = s.qty * px * hourly_rate
            s.cash -= c
            s.fees += c
        if s.side:
            p = g["p"]
            side = s.side
            new_high = side * (px - s.extreme) > 0
            partial_out = s.qty < s.full_qty * 0.99
            if partial_out and not new_high and s.atr_e:
                s.pb = max(s.pb, side * (s.extreme - px) / s.atr_e)
            s.extreme = max(s.extreme, px) if side == 1 else min(s.extreme, px)
            fav = side * (px - s.ref) / s.atr_e if s.atr_e else 0.0
            be_px = s.entry * (1 + side * 2 * cost_pct)
            pt = p["pt"]
            if s.pt_done < len(pt) and fav >= pt[s.pt_done]:
                close_part(px, (1 / 3) / (s.qty / s.full_qty), f"parcial{s.pt_done + 1}", t)
                if s.side:
                    s.pt_done += 1
                    s.pb = 0.0
                    s.stop = max(s.stop, be_px) if side == 1 else min(s.stop, be_px)
            if s.side and p["be"] is not None and s.pt_done == 0 and fav >= p["be"]:
                s.stop = max(s.stop, be_px) if side == 1 else min(s.stop, be_px)
            if s.side and v.lock and s.atr_e:
                best = side * (s.extreme - s.entry)
                if best >= 1.0 * s.atr_e:
                    lk = s.entry + side * 0.5 * best
                    s.stop = max(s.stop, lk) if side == 1 else min(s.stop, lk)
            if s.side and s.pt_done >= 1 and s.atr_e:
                tr = s.extreme - side * p["trail"] * s.atr_e
                s.stop = max(s.stop, tr) if side == 1 else min(s.stop, tr)
            if s.side and ((side == 1 and px <= s.stop) or (side == -1 and px >= s.stop)):
                close_part(px, 1.0, "stop", t)
                s.stopped_day = day
            elif s.side and partial_out and new_high and s.pb >= PB_ATR and cur_sig == side:
                rebuy(px, a_day)
        eq[i] = mtm(px)
    s.g = g
    return pd.Series(eq, index=h.index), s


def portfolio(data, regs, v, start, end):
    eqs, trades, fees, strong, weak = [], [], 0.0, 0, 0
    for sym, w in WEIGHTS.items():
        h, d = data[sym]
        hh = h[(h.index >= start) & (h.index < end)]
        e, s = simulate(hh, d, v, base.CAPITAL * w, COST[sym], APR[sym], regs[sym])
        eqs.append(e)
        trades += s.trades
        fees += s.fees
        strong += s.g["strong"]
        weak += s.g["weak"]
    eq = pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1)
    r = base.metrics(eq, trades, fees)
    r["fuertes"], r["flojas"] = strong, weak
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    data = {}
    for sym in WEIGHTS:
        h = base.load_hourly(sym if not a.synthetic else ("BTC" if sym == "BTC" else "ETH"), a.synthetic)
        if a.synthetic and sym == "ARB":
            rng = np.random.default_rng(7)
            h = h * (1 + rng.normal(0, 0.0005, len(h))[:, None]).clip(0.99, 1.01)
        data[sym] = (h, base.daily_from_hourly(h))
    regs = {sym: regime_table(data[sym][1], data["BTC"][1]) for sym in WEIGHTS}
    t0 = max(data[s][0].index[0] for s in data)
    t1 = min(data[s][0].index[-1] for s in data)
    start = t0 + pd.Timedelta(days=200)      # la media de 200 días necesita historia
    end = t1 + pd.Timedelta(hours=1)
    mid = start + (t1 - start) / 2
    th = [start + (t1 - start) * k / 3 for k in range(4)]
    th[-1] = end
    periods = [("PERIODO COMPLETO", start, end), ("1ª MITAD", start, mid), ("2ª MITAD", mid, end),
               ("TERCIO 1", th[0], th[1]), ("TERCIO 2 (lateral)", th[1], th[2]), ("TERCIO 3", th[2], th[3])]

    lines = ["# Investigación dic-2026 (13ª parte) — no devolver beneficio y gestión según el tipo de mercado (ideas de Oier)",
             f"Datos: Coinbase 1h {'SINTÉTICOS (prueba)' if a.synthetic else 'reales'}, evaluación {start.date()} -> {t1.date()}. "
             "Base = producción v6 (señal, tamaño, cartera y costes reales)."]
    h0, d0 = data["ETH"]
    hh = h0[(h0.index >= start) & (h0.index < end)]
    e1, _ = m11g.sim(hh, d0, m11g.Var("prod", k=3.0, after=1), 50.0, 0.001, 0.04)
    e2, _ = simulate(hh, d0, VARIANTS[0], 50.0, 0.001, 0.04, None)
    lines.append(f"Comprobación del simulador: diferencia máxima con producción {float((e1 - e2).abs().max()):.6f} $ (debe ser 0).")
    lines.append("Columnas extra (solo variantes G): entradas clasificadas como tendencia fuerte (gestión ancha) / floja (ajustada).")
    lines.append("")
    rows = []
    for lab, s0, s1 in periods:
        lines += [f"## {lab} ({s0.date()} -> {min(s1, t1).date()})", base.HEADER + f" {'fuert':>6} {'floja':>6}"]
        for v in VARIANTS:
            r = portfolio(data, regs, v, s0, s1)
            r["variant"] = v.name
            lines.append(base.fmt(r) + f" {r['fuertes']:>6} {r['flojas']:>6}")
            rows.append(r | {"period": lab})
        lines.append("")
    df = pd.DataFrame(rows)
    full = df[df.period == "PERIODO COMPLETO"].set_index("variant")
    b = full.iloc[0]
    tname = VARIANTS[1].name
    sub = df[df.period.str.startswith("TERCIO")].pivot_table(index="variant", columns="period", values="ret")
    halves = df[df.period.isin(["1ª MITAD", "2ª MITAD"])].pivot_table(index="variant", columns="period", values="ret")
    full["gana_tercios"] = [int((sub.loc[n] > sub.loc[b.name]).sum()) for n in full.index]
    full["gana_ambas_mitades"] = [bool((halves.loc[n] > halves.loc[b.name]).all()) for n in full.index]
    full["gana_a_T"] = [bool((halves.loc[n] > halves.loc[tname]).all()) for n in full.index]
    lines += ["## RESUMEN (periodo completo)",
              full[["ret", "max_dd", "neg_months", "worst_month", "sharpe", "trades", "win_rate", "gana_tercios",
                    "gana_ambas_mitades", "gana_a_T"]].round(3).to_string(), ""]
    ok = full[(full.index != b.name) & full.gana_ambas_mitades & (full.gana_tercios >= 2) & (full.max_dd >= b.max_dd)
              & (full.neg_months <= b.neg_months)]
    ok = ok[[not n.startswith("G") or bool(full.loc[n, "gana_a_T"]) for n in ok.index]]
    if len(ok):
        lines.append("PASAN el criterio: " + "; ".join(
            f"{n}: {r.ret:+.1%}, caída {r.max_dd:+.1%}, meses en rojo {int(r.neg_months)}" for n, r in ok.iterrows())
            + f"  (actual: {b.ret:+.1%}, {b.max_dd:+.1%}, {int(b.neg_months)})")
    else:
        lines.append("Ninguna variante pasa el criterio: se mantiene la gestión actual.")
    txt = "\n".join(lines)
    suffix = "_synthetic" if a.synthetic else ""
    (base.RESULTS / f"research_2026_11m{suffix}.txt").write_text(txt)
    df.to_csv(base.RESULTS / f"research_2026_11m{suffix}.csv", index=False)
    print(txt)


if __name__ == "__main__":
    main()
