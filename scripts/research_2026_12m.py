"""Investigación dic-2026 (13ª parte): GANAR MÁS VECES CON MENOS RIESGO, aunque se gane algo menos.

Oier (2026-12-27): "la cosa no es ir a arriesgar más, sino ir ganando más veces aunque sea un pelín menos [...] ¿hemos
comprobado más monedas? [...] ¿no seguimos ganando en la volatilidad y en los cambios?". El criterio cambia: antes, retorno.
CRITERIO (fijado ANTES de ver resultados), BTC/ETH jul-2018 -> hoy, frente al sistema actual, sin frenos:
  más % de meses en verde en el total y no menos en ninguna mitad; caída máxima menor en el total y en ambas mitades;
  y conservar >= 60 % del CAGR en el total. Se enseña también cada variante con los frenos de hoy (12i, 7 días).
Variantes: I impulso 1.5 ATR · T tamaño 50 % (hoy 75 %) · C cobrar antes (todo a 1 ATR, todo a 1.5 ATR, mitad a 1 ATR; si la
  señal sigue, vuelve a entrar al día siguiente) · H el mismo sistema en velas de 12 h y 4 h (más cambios) · R rango:
  Bollinger 4 h (compra abajo, vende arriba, sale en la media, stop 2 ATR) · mezclas de capital sin reequilibrar.
MONEDAS: 14, cada una al 15 % junto a BTC/ETH en toda su historia. Sirve si sube el Sharpe Y los meses en verde sin más
  caída. Con 14 monedas, 1 o 2 pasarían por azar.
VOLATILIDAD: resultado mensual por tercio de volatilidad y por tendencia/lateral (descriptivo).
Salida: results/research_2026_12m.txt
"""
from __future__ import annotations

import inspect
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_11k as k11  # noqa: E402
import research_2026_12i as i12  # noqa: E402
import research_2026_12j as j  # noqa: E402

_src = inspect.getsource(j.build)
_a = "    ns = dict(vars(k11))\n"
_ns = dict(vars(j))
exec(_src.replace(_a, "    rep('close_part(px, (1 / 3) / (s.qty / s.full_qty)', 'close_part(px, FR / (s.qty / s.full_qty)')\n" + _a  # noqa: S102
                  + "    ns['FR'] = 1 / 3\n"), _ns)
SIM = _ns["build"]()
G = SIM.__globals__
IMP, F75, F50 = ("imp", 1.5, False), k11.REFS[2], k11.REFS[0]
PT0 = k11.PT
COINS = ("LTC", "BCH", "LINK", "SOL", "ADA", "AVAX", "XRP", "DOGE", "DOT", "UNI", "AAVE", "XLM", "ETC", "ATOM")
OUT: list[str] = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def load(sym, syn, start):
    if syn:
        h = base.load_hourly("BTC" if sym == "BTC" else "ETH", True)
    else:
        from bot.data import fetch_coinbase
        df = fetch_coinbase(sym, "1h", (pd.Timestamp.now(tz="UTC") - start).days + 100, verbose=False)
        h = df.set_index(pd.to_datetime(df["timestamp"], unit="ms", utc=True))[["open", "high", "low", "close", "volume"]]
    return h[~h.index.duplicated()].sort_index()


def squeeze(h, n):
    """Velas de n horas como si fueran 'días': el mismo sistema, n veces más rápido. Devuelve también el índice real."""
    blk = h.index.floor(f"{n}h")
    k = pd.factorize(blk)[0]
    pos = pd.Series(1, index=range(len(h))).groupby(k).cumsum().to_numpy() - 1
    f = h.copy()
    f.index = pd.Timestamp("1971-01-01", tz="UTC") + pd.to_timedelta(k, unit="D") + pd.to_timedelta(pos, unit="h")
    return f


def bot(h, a, b, cap, sym, rule=None, size=F75, pt=PT0, fr=1 / 3, hrs=24):
    G["PT"], G["FR"] = pt, fr
    c, apr = k11.COST.get(sym, k11.COST["ARB"]), k11.APR.get(sym, k11.APR["ARB"])
    if hrs == 24:
        x, d = h[(h.index >= a) & (h.index < b)], base.daily_from_hourly(h)
        e, s = SIM(x, d, size, cap, c, apr, rule)
    else:
        m = (h.index >= a) & (h.index < b)
        f = squeeze(h, hrs)
        e, s = SIM(f[m], base.daily_from_hourly(f), size, cap, c, apr, rule)
        e.index = h.index[m]
    return e, [t[2] for t in s.trades], s.fees


def rango(h, a, b, cap, sym):
    """Bollinger 20/2 en 4 h: contra el extremo, sale en la media o con stop a 2 ATR."""
    q = h.resample("4h").agg(dict(open="first", high="max", low="min", close="last")).dropna()
    mid, sd = q.close.rolling(20).mean(), q.close.rolling(20).std()
    tr = pd.concat([q.high - q.low, (q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs()], axis=1).max(axis=1)
    at = tr.rolling(14).mean()
    m = (q.index >= a) & (q.index < b)
    C, M, S, A = (z[m].to_numpy() for z in (q.close, mid, sd, at))
    cost, apr = k11.COST.get(sym, .001), k11.APR.get(sym, .05)
    cash, side, qty, ent, stop, fees, tr_, eq, op = cap, 0, 0.0, 0.0, 0.0, 0.0, [], np.empty(len(C)), 0.0
    for i, p in enumerate(C):
        if side == -1:
            f = qty * p * apr / 365 / 6
            cash -= f
            op -= f
        if side and (side * (p - M[i]) >= 0 or side * (p - stop) <= 0):
            f = qty * p * (cost + (base.SHORT_EXTRA_PCT if side < 0 else 0)) + base.GAS_USD
            cash += side * qty * p - f
            tr_.append(op + side * qty * (p - ent) - f)
            fees += f
            side, qty = 0, 0.0
        elif not side and not np.isnan(S[i]) and not np.isnan(A[i]) and abs(p - M[i]) > 2 * S[i]:
            usd = cash * .75
            if usd >= k11.MIN_TRADE:
                side, qty, ent = (1 if p < M[i] else -1), usd / p, p
                f = usd * (cost + (base.SHORT_EXTRA_PCT if side < 0 else 0)) + base.GAS_USD
                cash -= side * usd + f
                op, stop = -f, p - side * 2 * A[i]
                fees += f
        eq[i] = cash + side * qty * p
    return pd.Series(eq, index=q.index[m]), tr_, fees


def mk(**k):
    return lambda h, a, b, c, s: bot(h, a, b, c, s, **k)


ALL1, ALL15, HALF = dict(pt=(1.0,), fr=1.0), dict(pt=(1.5,), fr=1.0), dict(pt=(1.0,), fr=.5)
VARS = {"A actual": [(1, mk())], "I impulso": [(1, mk(rule=IMP))],
        "T actual, tamaño 50 %": [(1, mk(size=F50))], "IT impulso, tamaño 50 %": [(1, mk(rule=IMP, size=F50))],
        "C1 cobra todo a 1 ATR": [(1, mk(**ALL1))], "C2 cobra todo a 1.5 ATR": [(1, mk(**ALL15))],
        "C3 cobra mitad a 1 ATR": [(1, mk(**HALF))], "IC impulso + mitad a 1 ATR": [(1, mk(rule=IMP, **HALF))],
        "H12 sistema en 12 h": [(1, mk(hrs=12))], "H4 sistema en 4 h": [(1, mk(hrs=4))], "R rango 4 h": [(1, rango)],
        "M1 50 diario + 50 12 h": [(.5, mk()), (.5, mk(hrs=12))], "M2 75 diario + 25 rango": [(.75, mk()), (.25, rango)],
        "M3 50 impulso + 50 12 h": [(.5, mk(rule=IMP)), (.5, mk(hrs=12))]}


def port(H, var, a, b, w=None, cap=base.CAPITAL):
    w = w or {"BTC": .5, "ETH": .5}
    eqs, tr, fees = [], [], 0.0
    for s, ws in w.items():
        for x, fn in var:
            e, t, f = fn(H[s], a, b, cap * ws * x, s)
            eqs.append(e)
            tr += t
            fees += f
    eq = pd.concat(eqs, axis=1).sort_index().ffill().bfill().sum(axis=1)
    r = base.metrics(eq, [(0, "", p) for p in tr], fees)
    r["verde"] = 1 - r["neg_months"] / max(r["months"], 1)
    return r, eq


P3 = ("COMPLETO", "1ª MITAD", "2ª MITAD")


def main():
    syn = "--synthetic" in sys.argv
    t0 = j.START
    with ThreadPoolExecutor(3) as ex:
        fut = {s: ex.submit(load, s, syn, t0 if s in ("BTC", "ETH") else pd.Timestamp("2020-01-01", tz="UTC")) for s in ("BTC", "ETH") + (COINS if not syn else COINS[:2])}
        H = {}
        for s, f in fut.items():
            try:
                H[s] = f.result()
            except Exception as e:  # noqa: BLE001 - una moneda sin datos no invalida el resto
                say(f"{s}: sin datos ({e})")
    a = max([H[s].index[0] + pd.Timedelta(days=90) for s in ("BTC", "ETH")] + ([] if syn else [t0]))
    b = min(H[s].index[-1] for s in ("BTC", "ETH")) + pd.Timedelta(hours=1)
    mid = a + (b - a) / 2
    say(f"# Ganar más veces con menos riesgo — {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}")
    say("Comprobación con 12j: " + f"{float((port(H, VARS['A actual'], a, b)[1] - j.run({s: (H[s], base.daily_from_hourly(H[s])) for s in ('BTC', 'ETH')}, None, a, b)[1]).abs().max()):.6f} $ (debe ser 0)")
    R, E = {}, {}
    per = list(zip(P3, ((a, b), (a, mid), (mid, b)))) + ([] if syn else [("DESDE MAR-2024", (pd.Timestamp("2024-03-27", tz="UTC"), b))])
    for lab, (s0, s1) in per:
        say(f"\n## {lab} ({s0.date()} -> {s1.date()})")
        say(f"{'variante':27s} {'retorno':>8s} {'CAGR':>7s} {'caída':>7s} {'Sharpe':>6s} {'verdes':>7s} {'peor m':>7s} {'ops':>5s} {'acierto':>7s} | con frenos de hoy: retorno, caída, paradas")
        for n, v in VARS.items():
            r, eq = port(H, v, s0, s1)
            R[(n, lab)] = r
            if lab == "COMPLETO":
                E[n] = eq
            c, ev = i12.overlay(eq, i12.VARS["L7 hoy, vuelve a 7 d"])
            f = base.metrics(c, [], 0)
            say(f"{n:27s} {r['ret']:+8.1%} {r['cagr']:+7.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['verde']:7.0%} {r['worst_month']:+7.1%} "
                f"{r['trades']:5d} {r['win_rate']:7.0%} | {f['ret']:+8.1%} {f['max_dd']:+7.1%} {len(ev):3d}")

    say("\n## ¿Ganamos con la volatilidad? Media mensual según el mes (BTC/ETH)")
    er, vo = [], []
    for s in ("BTC", "ETH"):
        c = H[s].close[(H[s].index >= a) & (H[s].index < b)].resample("1D").last().dropna()
        g = c.groupby(c.index.strftime("%Y-%m"))
        er.append(g.apply(lambda z: abs(z.iloc[-1] - z.iloc[0]) / max(z.diff().abs().sum(), 1e-9)))
        vo.append(g.apply(lambda z: z.pct_change().std()))
    er, vo = pd.concat(er, axis=1).mean(axis=1), pd.concat(vo, axis=1).mean(axis=1)
    qv = pd.qcut(vo, 3, labels=["poca", "media", "mucha"])
    tend = er > er.median()
    say(f"{'volatilidad':12s} {'tipo':10s} {'meses':>5s} | " + " | ".join(f"{n.split()[0]:>14s}" for n in ("A actual", "I impulso", "H12 sistema en 12 h", "R rango 4 h")))
    for k in ("poca", "media", "mucha"):
        for tt, tn in ((False, "lateral"), (True, "tendencia")):
            ix = er.index[(qv == k) & (tend == tt)]
            cel = []
            for n in ("A actual", "I impulso", "H12 sistema en 12 h", "R rango 4 h"):
                m = E[n].groupby(E[n].index.strftime("%Y-%m")).agg(lambda z: z.iloc[-1] / z.iloc[0] - 1).reindex(ix)
                cel.append(f"{m.mean():+6.1%} {(m > 0).mean():4.0%} v")
            say(f"{k:12s} {tn:10s} {len(ix):5d} | " + " | ".join(f"{c:>14s}" for c in cel))

    say("\n## Más monedas: cada una al 15 % junto a BTC/ETH (coste de ARB, sistema actual)")
    say(f"{'moneda':6s} {'desde':10s} | sola: retorno, caída | BTC/ETH: ret, caída, Sharpe, verdes | con ella: ret, caída, Sharpe, verdes")
    good = tot = 0
    for s in COINS:
        if s not in H:
            continue
        s0 = max(a, H[s].index[0] + pd.Timedelta(days=90))
        if (b - s0).days < 700:
            say(f"{s:6s} historia corta")
            continue
        big = base.CAPITAL * 10          # para que el mínimo por operación no distorsione
        z = port(H, VARS["A actual"], s0, b, {s: 1}, big)[0]
        x = port(H, VARS["A actual"], s0, b, None, big)[0]
        y = port(H, VARS["A actual"], s0, b, {"BTC": .425, "ETH": .425, s: .15}, big)[0]
        ok = y["sharpe"] > x["sharpe"] and y["verde"] > x["verde"] and y["max_dd"] >= x["max_dd"]
        tot, good = tot + 1, good + ok
        say(f"{s:6s} {s0.date()} | {z['ret']:+8.0%} {z['max_dd']:+5.0%} | {x['ret']:+7.0%} {x['max_dd']:+6.1%} {x['sharpe']:5.2f} {x['verde']:4.0%} | "
            f"{y['ret']:+7.0%} {y['max_dd']:+6.1%} {y['sharpe']:5.2f} {y['verde']:4.0%} {'<- sirve' if ok else ''}")
    say(f"Sirven {good} de {tot}")

    say("\n## VEREDICTO (ganar más veces con menos riesgo)")
    A = "A actual"
    for n in list(VARS)[1:]:
        g = lambda p, k: R[(n, p)][k] - R[(A, p)][k]  # noqa: B023, E731
        v = g(P3[0], "verde") > 0 and all(g(p, "verde") >= 0 for p in P3[1:])
        d = sum(g(p, "max_dd") > 0 for p in P3)
        q = R[(n, P3[0])]["cagr"] / R[(A, P3[0])]["cagr"]
        say(f"{n:27s} meses verdes {g(P3[0], 'verde') * 100:+5.1f} puntos {'ok' if v else 'no'} · menos caída {d}/3 · conserva {q:4.0%} del CAGR -> {'PASA' if v and d == 3 and q >= .6 else 'no pasa'}")
    if not syn:
        (base.RESULTS / "research_2026_12m.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
