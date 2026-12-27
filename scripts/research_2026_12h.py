"""Investigación dic-2026 (8ª parte): PRUEBA EN DATOS NUNCA USADOS (jul-2018 -> mar-2024), BTC y ETH.

Oier (2026-12-27): "quiero pulir el sistema [...] esta caída nos ha dado una lección". Todos los estudios anteriores usan los
mismos ~3 años; probar muchas ideas ahí acaba ajustando al pasado. Este periodo no se ha mirado nunca: incluye el
desplome de 2018, la subida de 2020-21, el desplome de 2022 y la recuperación de 2023.

Preguntas y criterio (fijados ANTES de ver resultados). BTC y ETH al 50/50 (ARB no existía), costes de hoy, gestión v6:
  P0 ¿El sistema actual gana dinero fuera de la muestra? (retorno > 0 en el total y en ambas mitades)
  P1 R3 (tras un stop, reentrar solo si el cierre diario está del lado de la señal respecto a la EMA20) como mejora de
     RIESGO: PASA si en el total y en ambas mitades tiene Sharpe mayor que la actual y caída máxima no peor, y sus
     vecinas EMA10 y EMA30 también mejoran el Sharpe en el total.
  P2 R2 (tras un stop, esperar un giro de 0.5 ATR): PASA si gana en retorno en ambas mitades y >= 2 de 3 tercios sin
     más caída.
  P3 Stop que persigue 2 ATR (lo que tuvimos del 17 al 26-dic) y 4 ATR frente a 3: mismo criterio que P2.
Avisos: costes y préstamos de DeFi de hoy no existían entonces (es una prueba de la señal y la gestión, no una
simulación de lo que se habría ganado). El tamaño es compuesto (75 % de cada parte).
Salida: results/research_2026_12h.txt y .csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_11k as k11  # noqa: E402
import research_2026_12g as g  # noqa: E402
from bot.indicators import ema  # noqa: E402

START, END = pd.Timestamp("2018-07-01", tz="UTC"), pd.Timestamp("2024-03-27", tz="UTC")
# nombre: (regla de reentrada, EMA de la regla, distancia del stop que persigue)
VARS = {"A actual (3 ATR)": (None, 20, 3.0), "R3 cierre EMA20": (("ema", 0, False), 20, 3.0),
        "R3 vecina EMA10": (("ema", 0, False), 10, 3.0), "R3 vecina EMA30": (("ema", 0, False), 30, 3.0),
        "R2 giro 0.5 ATR": (("giro", 0.5, False), 20, 3.0),
        "persigue 2 ATR": (None, 20, 2.0), "persigue 4 ATR": (None, 20, 4.0)}


def run(data, var, a, b):
    rule, span, trail = var
    G = g.SIM.__globals__
    G["ema"], G["TRAIL_K"] = (lambda s, _n: ema(s, span)), trail
    eqs, trades, fees = [], [], 0.0
    for sym, (h, d) in data.items():
        hh = h[(h.index >= a) & (h.index < b)]
        e, s = g.SIM(hh, d, k11.REFS[2], base.CAPITAL / 2, k11.COST[sym], k11.APR[sym], rule)
        eqs.append(e)
        trades += s.trades
        fees += s.fees
    eq = pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1)
    return base.metrics(eq, trades, fees), eq


def main():
    syn = "--synthetic" in sys.argv
    a, b = START, END
    data = {}
    if not syn:
        base.DAYS = (pd.Timestamp.now(tz="UTC") - START).days + 100
    for sym in ("BTC", "ETH"):
        h = base.load_hourly(sym, syn)
        h = h[~h.index.duplicated()].sort_index()
        if not syn:
            h = h[h.index < END]
        data[sym] = (h, base.daily_from_hourly(h))
    if syn:
        a, b = data["BTC"][0].index[0] + pd.Timedelta(days=90), data["BTC"][0].index[-1]
    a = max([a] + [x[0].index[0] + pd.Timedelta(days=90) for x in data.values()])
    mid = a + (b - a) / 2
    th = [a + (b - a) * k / 3 for k in range(3)] + [b]
    per = [("COMPLETO", a, b), ("1ª MITAD", a, mid), ("2ª MITAD", mid, b), ("TERCIO 1", th[0], th[1]),
           ("TERCIO 2", th[1], th[2]), ("TERCIO 3", th[2], th[3])]
    out = [f"# Prueba en datos nunca usados — BTC/ETH Coinbase 1h {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}"]
    for sym, (h, _) in data.items():
        hh = h[h.index >= a]
        out.append(f"{sym}: {len(hh)} horas, faltan {int((b - a) / pd.Timedelta(hours=1)) - len(hh)}; comprar y mantener {hh.close.iloc[-1] / hh.close.iloc[0] - 1:+.0%}")
    R, rows, curves = {}, [], {}
    for lab, s0, s1 in per:
        out += ["", f"## {lab} ({s0.date()} -> {s1.date()})",
                f"{'variante':20s} {'retorno':>8s} {'CAGR':>7s} {'caída':>7s} {'Sharpe':>6s} {'meses-':>7s} {'peor m':>7s} {'ops':>4s} {'acierto':>7s} {'costes$':>8s}"]
        for n, v in VARS.items():
            r, eq = run(data, v, s0, s1)
            R[(n, lab)] = r
            if lab == "COMPLETO":
                curves[n] = eq
            rows.append(dict(variante=n, periodo=lab, **r))
            out.append(f"{n:20s} {r['ret']:+8.1%} {r['cagr']:+7.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['neg_months']:3d}/{r['months']:<3d} "
                       f"{r['worst_month']:+7.1%} {r['trades']:4d} {r['win_rate']:7.0%} {r['fees_usd']:8.2f}")
    out += ["", "## Por años (curva del periodo completo)"]
    yr = pd.DataFrame({n: e.groupby(e.index.year).agg(lambda x: x.iloc[-1] / x.iloc[0] - 1) for n, e in curves.items()})
    out.append(f"{'año':6s}" + "".join(f"{n[:16]:>18s}" for n in yr))
    out += [f"{y:<6d}" + "".join(f"{x:+18.1%}" for x in r) for y, r in zip(yr.index, yr.values)]
    A = "A actual (3 ATR)"
    x = lambda n, p, k: R[(n, p)][k]  # noqa: E731
    H, T = ("1ª MITAD", "2ª MITAD"), ("TERCIO 1", "TERCIO 2", "TERCIO 3")
    out += ["", "## VEREDICTO"]
    p0 = all(x(A, p, "ret") > 0 for p in ("COMPLETO",) + H)
    out.append(f"P0 el sistema actual gana fuera de muestra: {'SÍ' if p0 else 'NO'}")
    r3 = "R3 cierre EMA20"
    sh = [x(r3, p, "sharpe") > x(A, p, "sharpe") for p in ("COMPLETO",) + H]
    dd = [x(r3, p, "max_dd") >= x(A, p, "max_dd") for p in ("COMPLETO",) + H]
    ne = [x(n, "COMPLETO", "sharpe") > x(A, "COMPLETO", "sharpe") for n in ("R3 vecina EMA10", "R3 vecina EMA30")]
    out.append(f"P1 R3: Sharpe mejor {sum(sh)}/3 · caída no peor {sum(dd)}/3 · vecinas {sum(ne)}/2 -> {'PASA' if all(sh + dd + ne) else 'no pasa'}")
    for q, n in (("P2", "R2 giro 0.5 ATR"), ("P3", "persigue 2 ATR"), ("P3", "persigue 4 ATR")):
        m, t = (sum(x(n, p, "ret") > x(A, p, "ret") for p in P) for P in (H, T))
        ok = x(n, "COMPLETO", "max_dd") >= x(A, "COMPLETO", "max_dd")
        out.append(f"{q} {n}: mitades {m}/2 · tercios {t}/3 · caída {'ok' if ok else 'peor'} -> {'PASA' if m == 2 and t >= 2 and ok else 'no pasa'}")
    print("\n".join(out))
    if not syn:
        (base.RESULTS / "research_2026_12h.txt").write_text("\n".join(out) + "\n")
        pd.DataFrame(rows).to_csv(base.RESULTS / "research_2026_12h.csv", index=False)


if __name__ == "__main__":
    main()
