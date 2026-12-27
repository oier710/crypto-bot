"""Investigación dic-2026 (11ª parte): CONFIRMACIÓN DEL IMPULSO (I2 de 12j).

12j: estando plano, entrar cuando el precio se mueve >= 1.5 ATR desde el cierre de ayer: +787 % frente a +543 % (2018-2026),
gana ambas mitades y 2 de 3 tercios, misma caída, pero más meses en rojo. Era 1 de 7 variantes: puede ser suerte.
Pruebas y criterio (fijados ANTES de ver resultados):
  C1 vecinos: 1.25, 1.75 y 2 ATR mejoran el Sharpe del actual en el total, y al menos 2 de los 3 en ambas mitades
  C2 ejecución: entrando 1 hora más tarde (peor precio) sigue ganando en retorno y Sharpe en el total y en ambas mitades
  C3 monedas nunca usadas (LTC, BCH, LINK, SOL, ADA, AVAX; coste 0.30 %): mejora retorno en >= 4 de 6 y el Sharpe medio
CONFIRMADO solo si pasa C1, C2 y C3. Aun así no va directo a dinero real: primero, en sombra.
Salida: results/research_2026_12k.txt y .csv
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_11k as k11  # noqa: E402
import research_2026_12j as j  # noqa: E402

_src = inspect.getsource(j.build)
_old = "open_pos(px, dr, a_day, t, day)"
assert _src.count(_old) == 1
_ns = dict(vars(j))
exec(_src.replace(_old, "open_pos(closes[min(i + 1, len(closes) - 1)] if len(rule) > 3 else px, dr, a_day, t, day)"), _ns)  # noqa: S102
j.SIM = _ns["build"]()

A = "A actual"
VARS = {A: None, "I 1.25 ATR": ("imp", 1.25, False), "I 1.5 ATR": ("imp", 1.5, False), "I 1.75 ATR": ("imp", 1.75, False),
        "I 2 ATR": ("imp", 2.0, False), "I 1.5 ATR, 1 h tarde": ("imp", 1.5, False, "tarde")}
NEW = ("LTC", "BCH", "LINK", "SOL", "ADA", "AVAX")


def load(sym, syn, start):
    if not syn:
        base.DAYS = (pd.Timestamp.now(tz="UTC") - start).days + 100
    h = base.load_hourly(sym, syn)
    h = h[~h.index.duplicated()].sort_index()
    return h, base.daily_from_hourly(h)


def main():
    syn = "--synthetic" in sys.argv
    data = {s: load(s, syn, j.START) for s in ("BTC", "ETH")}
    a = max([x[0].index[0] + pd.Timedelta(days=90) for x in data.values()] + ([] if syn else [j.START]))
    b = min(x[0].index[-1] for x in data.values()) + pd.Timedelta(hours=1)
    mid = a + (b - a) / 2
    H = ("1ª MITAD", "2ª MITAD")
    per = [("COMPLETO", a, b), (H[0], a, mid), (H[1], mid, b), ("DESDE MAR-2024", pd.Timestamp("2024-03-27", tz="UTC"), b)]
    out = [f"# Confirmación del impulso — {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}"]
    R, rows = {}, []
    for lab, s0, s1 in per:
        out += ["", f"## BTC/ETH {lab} ({s0.date()} -> {s1.date()})",
                f"{'variante':22s} {'retorno':>8s} {'CAGR':>7s} {'caída':>7s} {'Sharpe':>6s} {'meses-':>7s} {'peor m':>7s} {'ops':>4s} | impulsos: nº, acierto, $"]
        for n, v in VARS.items():
            r, _, _ = j.run(data, v, s0, s1)
            R[(n, lab)] = r
            rows.append(dict(moneda="BTC/ETH", variante=n, periodo=lab, **r))
            out.append(f"{n:22s} {r['ret']:+8.1%} {r['cagr']:+7.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['neg_months']:3d}/{r['months']:<3d} "
                       f"{r['worst_month']:+7.1%} {r['trades']:4d} | {r['g_n']:3d} {r['g_ok'] / max(r['g_n'], 1):5.0%} {r['g_pnl']:+8.2f}")
    out += ["", "## Monedas nunca usadas (cada una sola, coste 0.30 %)",
            f"{'moneda':7s} {'desde':10s} | {'actual ret':>10s} {'caída':>7s} {'Sharpe':>6s} | {'impulso ret':>11s} {'caída':>7s} {'Sharpe':>6s} | nº, acierto"]
    N = {}
    for sym in NEW:
        try:
            h, d = load(sym, syn, pd.Timestamp("2020-01-01", tz="UTC"))
        except Exception as e:  # noqa: BLE001 - una moneda sin datos no invalida el resto
            out.append(f"{sym:7s} sin datos ({e})")
            continue
        s0 = h.index[0] + pd.Timedelta(days=90)
        k11.COST[sym], k11.APR[sym] = 0.003, k11.APR["ETH"]
        res = [j.run({sym: (h, d)}, VARS[n], s0, h.index[-1] + pd.Timedelta(hours=1))[0] for n in (A, "I 1.5 ATR")]
        N[sym] = res
        for n, r in zip((A, "I 1.5 ATR"), res):
            rows.append(dict(moneda=sym, variante=n, periodo="COMPLETO", **r))
        x, y = res
        out.append(f"{sym:7s} {s0.date()} | {x['ret']:+10.1%} {x['max_dd']:+7.1%} {x['sharpe']:6.2f} | {y['ret']:+11.1%} {y['max_dd']:+7.1%} {y['sharpe']:6.2f} | "
                   f"{y['g_n']} {y['g_ok'] / max(y['g_n'], 1):.0%}")
    up = lambda n, p, k: R[(n, p)][k] > R[(A, p)][k]  # noqa: E731
    nb = ("I 1.25 ATR", "I 1.75 ATR", "I 2 ATR")
    c1t, c1h = sum(up(n, "COMPLETO", "sharpe") for n in nb), sum(all(up(n, p, "sharpe") for p in H) for n in nb)
    late = "I 1.5 ATR, 1 h tarde"
    c2 = sum(up(late, p, k) for p in ("COMPLETO",) + H for k in ("ret", "sharpe"))
    c3 = sum(y["ret"] > x["ret"] for x, y in N.values())
    ds = float(np.mean([y["sharpe"] - x["sharpe"] for x, y in N.values()])) if N else 0.0
    ok = (c1t == 3 and c1h >= 2, c2 == 6, len(N) >= 5 and c3 >= 4 and ds > 0)
    out += ["", "## VEREDICTO", f"C1 vecinos: Sharpe mejor en el total {c1t}/3, en ambas mitades {c1h}/3 -> {'PASA' if ok[0] else 'no pasa'}",
            f"C2 1 hora tarde: {c2}/6 -> {'PASA' if ok[1] else 'no pasa'}",
            f"C3 monedas nuevas: gana en {c3}/{len(N)}, Sharpe medio {ds:+.2f} -> {'PASA' if ok[2] else 'no pasa'}",
            f"=> {'CONFIRMADO' if all(ok) else 'NO CONFIRMADO'}"]
    print("\n".join(out))
    if not syn:
        (base.RESULTS / "research_2026_12k.txt").write_text("\n".join(out) + "\n")
        pd.DataFrame(rows).to_csv(base.RESULTS / "research_2026_12k.csv", index=False)


if __name__ == "__main__":
    main()
