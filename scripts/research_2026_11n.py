"""Investigación dic-2026 (14ª parte): STOPS DE MÁS CALIDAD — suelos y techos, Fibonacci y RSI (ideas de Oier, 3-dic).

Oier: "que mientras las posiciones están en caída libre la calidad de los stops sea mejor", "un estudio de los suelos
y techos de los movimientos", "¿puede ser que uno de los parámetros sea el RSI?" y la proporción áurea (Fibonacci).
Hoy, desde la parcial 1, el stop persigue al mejor precio a una distancia FIJA de 3 ATR.

Variantes (fijadas ANTES de ver resultados; todo lo demás = producción v6; los stops solo se aprietan, nunca se aflojan):
  A    actual: persigue 3 ATR desde la parcial 1.
  Suelos y techos (estructura del precio, máximo/mínimo de los últimos N días con datos hasta ayer):
  E10  desde la parcial 1, el stop también se coloca justo detrás del techo (corto) / suelo (largo) de 10 días
       + 0.25 ATR de colchón.
  E20  igual con 20 días.
  E10e igual que E10 pero desde la entrada (también antes de la parcial 1).
  Fibonacci (proporción áurea):
  F62  desde la parcial 1, el stop no deja retroceder más del 61.8 % del recorrido desde la entrada (asegura el 38.2 %).
  F38  igual pero el 38.2 % (asegura el 61.8 %; más apretado).
  FP   parciales en niveles áureos: 1.618 y 2.618 ATR en vez de 1.5 y 3.
  RSI (sobreventa en cortos / sobrecompra en largos, RSI 14 diario de ayer):
  R1   con RSI < 30 en un corto (> 70 en largo) el stop que persigue se aprieta de 3 a 2 ATR.
  R2   con RSI < 25 en un corto (> 75 en largo) y al menos +0.75 ATR a favor, se cobra la parcial 1 sin esperar.
  Combinada:
  C1   E10 + R1.
Criterio (el de siempre): ganar a A en ambas mitades y en >= 2 de 3 tercios, sin más caída ni más meses en rojo.
Salida: results/research_2026_11n.txt y .csv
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
from bot.indicators import atr, rsi  # noqa: E402
from bot.strategies import trend_ema  # noqa: E402

COST, APR, WEIGHTS = m11k.COST, m11k.APR, m11k.WEIGHTS
STOP_ATR, MIN_TRADE, PB_ATR, RESTOP_K = m11k.STOP_ATR, m11k.MIN_TRADE, m11k.PB_ATR, m11k.RESTOP_K
FAST, SLOW, N, ADX_MIN = m11k.FAST, m11k.SLOW, m11k.N, m11k.ADX_MIN
F = m11k.BASE_F


@dataclass(frozen=True)
class Var:
    name: str
    struct: int = 0              # días del techo/suelo (0 = no)
    struct_from_entry: bool = False
    fib: float = 0.0             # retroceso máximo permitido (0.618 / 0.382; 0 = no)
    pt: tuple = (1.5, 3.0)
    rsi_trail: bool = False      # R1
    rsi_partial: bool = False    # R2


VARIANTS = [
    Var("A actual (persigue 3 ATR)"),
    Var("E10 techo/suelo 10 días tras parcial 1", struct=10),
    Var("E20 techo/suelo 20 días tras parcial 1", struct=20),
    Var("E10e techo/suelo 10 días desde la entrada", struct=10, struct_from_entry=True),
    Var("F62 Fibonacci: retrocede como mucho 61.8 %", fib=0.618),
    Var("F38 Fibonacci: retrocede como mucho 38.2 %", fib=0.382),
    Var("FP parciales áureas 1.618 / 2.618 ATR", pt=(1.618, 2.618)),
    Var("R1 RSI extremo: persigue a 2 ATR", rsi_trail=True),
    Var("R2 RSI extremo: cobra la parcial 1 antes", rsi_partial=True),
    Var("C1 E10 + R1", struct=10, rsi_trail=True),
]


def simulate(h, d, v: Var, capital, cost_pct, apr):
    sig_d = trend_ema.signals(d, fast=FAST, slow=SLOW, adx_n=N, adx_min=ADX_MIN, allow_short=True).shift(1)
    day_atr = atr(d, N).shift(1)
    k = v.struct or 10
    hi_n = d.high.rolling(k).max().shift(1)
    lo_n = d.low.rolling(k).min().shift(1)
    rsi_d = rsi(d.close, 14).shift(1)
    s = base.Sleeve(cash=capital)
    s.ref, s.pb = 0.0, 0.0
    eq = np.empty(len(h))
    closes, opens = h["close"].values, h["open"].values
    last_day, cur_sig = None, 0
    hourly_rate = apr / (365 * 24)
    pt = v.pt
    cnt = {"estructura": 0, "fib": 0, "rsi": 0}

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

    def open_pos(px, side, a, t):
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

    def tighten(side, cand, key):
        new = max(s.stop, cand) if side == 1 else min(s.stop, cand)
        if new != s.stop:
            cnt[key] += 1
        s.stop = new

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
                    open_pos(o, cur_sig, a_day, t)
        if s.side == -1:
            c = s.qty * px * hourly_rate
            s.cash -= c
            s.fees += c
        if s.side:
            side = s.side
            new_high = side * (px - s.extreme) > 0
            partial_out = s.qty < s.full_qty * 0.99
            if partial_out and not new_high and s.atr_e:
                s.pb = max(s.pb, side * (s.extreme - px) / s.atr_e)
            s.extreme = max(s.extreme, px) if side == 1 else min(s.extreme, px)
            fav = side * (px - s.ref) / s.atr_e if s.atr_e else 0.0
            be_px = s.entry * (1 + side * 2 * cost_pct)
            r = rsi_d.get(day, np.nan)
            extreme_rsi = (not np.isnan(r)) and ((side == -1 and r < 30) or (side == 1 and r > 70))
            very_rsi = (not np.isnan(r)) and ((side == -1 and r < 25) or (side == 1 and r > 75))
            hit = s.pt_done < len(pt) and fav >= pt[s.pt_done]
            if v.rsi_partial and s.pt_done == 0 and very_rsi and fav >= 0.75:
                hit = True
                cnt["rsi"] += 1
            if hit:
                close_part(px, (1 / 3) / (s.qty / s.full_qty), f"parcial{s.pt_done + 1}", t)
                if s.side:
                    s.pt_done += 1
                    s.pb = 0.0
                    s.stop = max(s.stop, be_px) if side == 1 else min(s.stop, be_px)
            if s.side and s.atr_e:
                if s.pt_done >= 1:
                    k_tr = 2.0 if (v.rsi_trail and extreme_rsi) else 3.0
                    tr = s.extreme - side * k_tr * s.atr_e
                    if k_tr == 2.0:
                        tighten(side, tr, "rsi")
                    else:
                        s.stop = max(s.stop, tr) if side == 1 else min(s.stop, tr)
                if v.struct and (s.pt_done >= 1 or v.struct_from_entry):
                    lvl = (lo_n.get(day, np.nan) - 0.25 * s.atr_e) if side == 1 else (hi_n.get(day, np.nan) + 0.25 * s.atr_e)
                    # solo si ya protege algo (no se pone un stop "estructural" por debajo/encima del inicial)
                    if not np.isnan(lvl) and side * (px - lvl) > 0:
                        tighten(side, lvl, "estructura")
                if v.fib and s.pt_done >= 1:
                    lvl = s.extreme + (s.entry - s.extreme) * v.fib
                    tighten(side, lvl, "fib")
            if s.side and ((side == 1 and px <= s.stop) or (side == -1 and px >= s.stop)):
                close_part(px, 1.0, "stop", t)
                s.stopped_day = day
            elif s.side and partial_out and new_high and s.pb >= PB_ATR and cur_sig == side:
                rebuy(px, a_day)
        eq[i] = mtm(px)
    s.cnt = cnt
    return pd.Series(eq, index=h.index), s


def portfolio(data, v, start, end):
    eqs, trades, fees, act = [], [], 0.0, 0
    for sym, w in WEIGHTS.items():
        h, d = data[sym]
        hh = h[(h.index >= start) & (h.index < end)]
        e, s = simulate(hh, d, v, base.CAPITAL * w, COST[sym], APR[sym])
        eqs.append(e)
        trades += s.trades
        fees += s.fees
        act += sum(s.cnt.values())
    eq = pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1)
    r = base.metrics(eq, trades, fees)
    r["actua"] = act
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
    t0 = max(data[s][0].index[0] for s in data)
    t1 = min(data[s][0].index[-1] for s in data)
    start = t0 + pd.Timedelta(days=90)
    end = t1 + pd.Timedelta(hours=1)
    mid = start + (t1 - start) / 2
    th = [start + (t1 - start) * k / 3 for k in range(4)]
    th[-1] = end
    periods = [("PERIODO COMPLETO", start, end), ("1ª MITAD", start, mid), ("2ª MITAD", mid, end),
               ("TERCIO 1", th[0], th[1]), ("TERCIO 2 (lateral)", th[1], th[2]), ("TERCIO 3", th[2], th[3])]
    lines = ["# Investigación dic-2026 (14ª parte) — stops de más calidad: suelos y techos, Fibonacci y RSI (ideas de Oier)",
             f"Datos: Coinbase 1h {'SINTÉTICOS (prueba)' if a.synthetic else 'reales'}, evaluación {start.date()} -> {t1.date()}. "
             "Base = producción v6 (señal, tamaño, cartera y costes reales)."]
    h0, d0 = data["ETH"]
    hh = h0[(h0.index >= start) & (h0.index < end)]
    e1, _ = m11g.sim(hh, d0, m11g.Var("prod", k=3.0, after=1), 50.0, 0.001, 0.04)
    e2, _ = simulate(hh, d0, VARIANTS[0], 50.0, 0.001, 0.04)
    lines.append(f"Comprobación del simulador: diferencia máxima con producción {float((e1 - e2).abs().max()):.6f} $ (debe ser 0).")
    lines.append("Columna extra: actua = veces que la regla nueva movió el stop o cobró antes.")
    lines.append("")
    rows = []
    for lab, s0, s1 in periods:
        lines += [f"## {lab} ({s0.date()} -> {min(s1, t1).date()})", base.HEADER + f" {'actua':>6}"]
        for v in VARIANTS:
            r = portfolio(data, v, s0, s1)
            r["variant"] = v.name
            lines.append(base.fmt(r) + f" {r['actua']:>6}")
            rows.append(r | {"period": lab})
        lines.append("")
    df = pd.DataFrame(rows)
    full = df[df.period == "PERIODO COMPLETO"].set_index("variant")
    b = full.iloc[0]
    sub = df[df.period.str.startswith("TERCIO")].pivot_table(index="variant", columns="period", values="ret")
    halves = df[df.period.isin(["1ª MITAD", "2ª MITAD"])].pivot_table(index="variant", columns="period", values="ret")
    full["gana_tercios"] = [int((sub.loc[n] > sub.loc[b.name]).sum()) for n in full.index]
    full["gana_ambas_mitades"] = [bool((halves.loc[n] > halves.loc[b.name]).all()) for n in full.index]
    lines += ["## RESUMEN (periodo completo)",
              full[["ret", "max_dd", "neg_months", "worst_month", "sharpe", "trades", "win_rate", "actua", "gana_tercios",
                    "gana_ambas_mitades"]].round(3).to_string(), ""]
    ok = full[(full.index != b.name) & full.gana_ambas_mitades & (full.gana_tercios >= 2) & (full.max_dd >= b.max_dd)
              & (full.neg_months <= b.neg_months)]
    if len(ok):
        lines.append("PASAN el criterio: " + "; ".join(
            f"{n}: {r.ret:+.1%}, caída {r.max_dd:+.1%}, meses en rojo {int(r.neg_months)}" for n, r in ok.iterrows())
            + f"  (actual: {b.ret:+.1%}, {b.max_dd:+.1%}, {int(b.neg_months)})")
    else:
        lines.append("Ninguna variante pasa el criterio: se mantiene el stop actual.")
    txt = "\n".join(lines)
    suffix = "_synthetic" if a.synthetic else ""
    (base.RESULTS / f"research_2026_11n{suffix}.txt").write_text(txt)
    df.to_csv(base.RESULTS / f"research_2026_11n{suffix}.csv", index=False)
    print(txt)


if __name__ == "__main__":
    main()
