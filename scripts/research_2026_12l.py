"""Investigación dic-2026 (12ª parte): REPLANTEAR EL MONTAJE (monedas, lados, frenos e impulso juntos).

Oier (2026-12-27): "a ver si podríamos estudiar bien todo lo que me propones [...] ¿no ves cómo en algunas monedas y
estrategias la cosa no estaba bien montada?". Preguntas y criterios (fijados ANTES de ver resultados):
  D1 ARB: se quita si la cartera sin ARB no es peor en Sharpe en al menos una mitad de su historia Y meter otra altcoin al
     15 % en su lugar (LTC, BCH, LINK, SOL, ADA, AVAX, mismo coste que ARB) baja el Sharpe en >= 4 de 6. Es decir: ARB
     se queda solo si gana en ambas mitades, o si las altcoins en general suman.
  D2 Impulso (1.5 ATR, solo BTC/ETH) CON los frenos de hoy: PASA si mejora retorno y Sharpe en el total y ambas mitades.
  D3 Frenos con impulso: una alternativa pasa si mejora retorno y Sharpe en total y ambas mitades frente a los de hoy
     (reactivando a los 7 días) y la caída no empeora más de 2 puntos. Se incluye "solo -25 %", la preferida por Oier.
  D4 Lados: solo largos o solo cortos pasa si mejora Sharpe en total y ambas mitades sin más caída.
  D5 Reparto BTC/ETH: solo descriptivo (elegirlo con estos datos sería ajustar al pasado).
Frenos: aproximación de 12i. Salida: results/research_2026_12l.txt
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
import research_2026_12i as i12  # noqa: E402
import research_2026_12j as j  # noqa: E402

_src = inspect.getsource(j.build)
_a = "    ns = dict(vars(k11))\n"
assert _src.count(_a) == 1
_ns = dict(vars(j))
exec(_src.replace(_a, "    rep('                cur_sig = int(sig)\\n', '                cur_sig = int(sig) if SIDE in (0, int(sig)) else 0\\n')\n"  # noqa: S102
                  "    rep('s.trades.append((t, kind, s.realized_trade))', 's.trades.append((t, kind, s.realized_trade, s.side))')\n"
                  + _a + "    ns['SIDE'] = 0\n"), _ns)
SIM = _ns["build"]()
IMP = ("imp", 1.5, False)
ALTS = ("LTC", "BCH", "LINK", "SOL", "ADA", "AVAX")
OUT: list[str] = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def load(sym, syn, start):
    if not syn:
        base.DAYS = (pd.Timestamp.now(tz="UTC") - start).days + 100
    h = base.load_hourly(sym if not syn or sym in ("BTC", "ETH") else "ETH", syn)
    h = h[~h.index.duplicated()].sort_index()
    return h, base.daily_from_hourly(h)


def run(data, w, a, b, imp=False, side=0, cost=None):
    """Cartera con pesos w; el impulso solo en BTC/ETH."""
    SIM.__globals__["SIDE"] = side
    eqs, tr, fees = [], {}, 0.0
    for s, ws in w.items():
        if ws <= 0:
            continue
        h, d = data[s]
        e, x = SIM(h[(h.index >= a) & (h.index < b)], d, k11.REFS[2], base.CAPITAL * ws, cost or k11.COST.get(s, k11.COST["ARB"]),
                   k11.APR.get(s, k11.APR["ARB"]), IMP if imp and s in ("BTC", "ETH") else None)
        eqs.append(e)
        tr[s] = x.trades
        fees += x.fees
    eq = pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1)
    return base.metrics(eq, [t[:3] for v in tr.values() for t in v], fees), eq, tr


def line(n, r, extra=""):
    return (f"{n:30s} {r['ret']:+8.1%} {r['cagr']:+7.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['neg_months']:3d}/{r['months']:<3d} "
            f"{r['worst_month']:+7.1%} {extra}")


HEAD = f"{'variante':30s} {'retorno':>8s} {'CAGR':>7s} {'caída':>7s} {'Sharpe':>6s} {'meses-':>7s} {'peor m':>7s}"
P3 = ("COMPLETO", "1ª MITAD", "2ª MITAD")


def periods(a, b):
    m = a + (b - a) / 2
    return dict(zip(P3, ((a, b), (a, m), (m, b))))


def main():
    syn = "--synthetic" in sys.argv
    data = {s: load(s, syn, j.START) for s in ("BTC", "ETH")}
    a = max([x[0].index[0] + pd.Timedelta(days=90) for x in data.values()] + ([] if syn else [j.START]))
    b = min(x[0].index[-1] for x in data.values()) + pd.Timedelta(hours=1)
    BE = {"BTC": .5, "ETH": .5}
    say(f"# Replantear el montaje — {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}")
    x = SIM(data["ETH"][0][data["ETH"][0].index >= a], data["ETH"][1], k11.REFS[2], 50.0, .001, .04, None)[0]
    y = k11.simulate(data["ETH"][0][data["ETH"][0].index >= a], data["ETH"][1], k11.REFS[2], 50.0, .001, .04)[0]
    say(f"Comprobación con producción: diferencia máxima {float((x - y).abs().max()):.6f} $ (debe ser 0)")

    # --- D4 / D5: cada moneda y cada lado
    R = {}
    for lab, (s0, s1) in periods(a, b).items():
        say(f"\n## Monedas y lados, BTC/ETH — {lab} ({s0.date()} -> {s1.date()})\n{HEAD}")
        for n, w, sd in (("50/50 largos y cortos", BE, 0), ("50/50 solo largos", BE, 1), ("50/50 solo cortos", BE, -1),
                         ("BTC sola", {"BTC": 1}, 0), ("ETH sola", {"ETH": 1}, 0),
                         ("30 BTC / 70 ETH", {"BTC": .3, "ETH": .7}, 0), ("70 BTC / 30 ETH", {"BTC": .7, "ETH": .3}, 0)):
            r, _, tr = run(data, w, s0, s1, side=sd)
            R[(n, lab)] = r
            ex = ""
            if n in ("BTC sola", "ETH sola"):
                t = next(iter(tr.values()))
                L, S = [p for *_, p, z in t if z == 1], [p for *_, p, z in t if z == -1]
                ex = f"| largos {len(L)} {np.mean(np.array(L) > 0):.0%} {sum(L):+.0f}$ · cortos {len(S)} {np.mean(np.array(S) > 0):.0%} {sum(S):+.0f}$"
            say(line(n, r, ex))

    # --- D2 / D3: impulso x frenos
    F = {"frenos de hoy (7 d)": "L7 hoy, vuelve a 7 d", "solo -25 %": "M solo max -25 %", "solo -40 %": "M40 solo max -40 %", "sin frenos": "N sin frenos"}
    per = periods(a, b)
    if not syn:
        per["DESDE MAR-2024"] = (pd.Timestamp("2024-03-27", tz="UTC"), b)
    for lab, (s0, s1) in per.items():
        say(f"\n## Impulso y frenos, BTC/ETH 50/50 — {lab} ({s0.date()} -> {s1.date()})\n{HEAD}")
        for im in (False, True):
            _, eq, _ = run(data, BE, s0, s1, imp=im)
            for n, k in F.items():
                c, ev = i12.overlay(eq, i12.VARS[k])
                r = base.metrics(c, [], 0)
                R[(im, n, lab)] = r
                say(line(("impulso + " if im else "actual + ") + n, r, f"| paradas {len(ev)}"))

    # --- D1: ARB y sustitutas
    data["ARB"] = load("ARB", syn, pd.Timestamp("2023-03-01", tz="UTC"))
    a0 = data["ARB"][0].index[0] + pd.Timedelta(days=90)
    for lab, (s0, s1) in periods(a0, b).items():
        say(f"\n## Peso de ARB — {lab} ({s0.date()} -> {s1.date()})\n{HEAD}")
        for wa in (0, .075, .15, .25):
            w = {"BTC": (1 - wa) / 2, "ETH": (1 - wa) / 2, "ARB": wa}
            for im in (False, True):
                r, _, tr = run(data, w, s0, s1, imp=im)
                R[("arb", wa, im, lab)] = r
                t = tr.get("ARB", [])
                say(line(f"ARB {wa:.1%}{' + impulso' if im else ''}", r, f"| ARB {len(t)} ops {sum(p for *_, p, _ in t):+.1f}$"
                         f" (largos {sum(p for *_, p, z in t if z == 1):+.1f}, cortos {sum(p for *_, p, z in t if z == -1):+.1f})" if t else ""))
    say("\n## Otra altcoin al 15 % en el sitio de ARB (coste de ARB; toda su historia desde 2020)")
    say(f"{'moneda':7s} {'desde':10s} | {'BTC/ETH solo':>13s} {'caída':>7s} {'Sharpe':>6s} | {'con ella 15 %':>13s} {'caída':>7s} {'Sharpe':>6s}")
    worse = n_alt = 0
    for s in ALTS:
        try:
            data[s] = load(s, syn, pd.Timestamp("2020-01-01", tz="UTC"))
        except Exception as e:  # noqa: BLE001 - una moneda sin datos no invalida el resto
            say(f"{s:7s} sin datos ({e})")
            continue
        s0 = max(a, data[s][0].index[0] + pd.Timedelta(days=90))
        r0 = run(data, BE, s0, b)[0]
        r1 = run(data, {"BTC": .425, "ETH": .425, s: .15}, s0, b)[0]
        n_alt += 1
        worse += r1["sharpe"] < r0["sharpe"]
        say(f"{s:7s} {s0.date()} | {r0['ret']:+13.1%} {r0['max_dd']:+7.1%} {r0['sharpe']:6.2f} | {r1['ret']:+13.1%} {r1['max_dd']:+7.1%} {r1['sharpe']:6.2f}")

    say("\n## VEREDICTO")
    both = all(R[("arb", .15, False, p)]["sharpe"] > R[("arb", 0, False, p)]["sharpe"] for p in P3[1:])
    say(f"D1 ARB: gana en ambas mitades {'sí' if both else 'no'}; otras altcoins bajan el Sharpe en {worse}/{n_alt} -> {'QUITAR' if not both and worse >= 4 else 'se queda'}")
    h = "frenos de hoy (7 d)"
    c = sum(R[(True, h, p)][k] > R[(False, h, p)][k] for p in P3 for k in ("ret", "sharpe"))
    say(f"D2 impulso con los frenos de hoy: {c}/6 -> {'PASA' if c == 6 else 'no pasa'}")
    for n in list(F)[1:]:
        c = sum(R[(True, n, p)][k] > R[(True, h, p)][k] for p in P3 for k in ("ret", "sharpe"))
        dd = R[(True, n, P3[0])]["max_dd"] - R[(True, h, P3[0])]["max_dd"]
        say(f"D3 {n} (con impulso): {c}/6, caída {dd * 100:+.1f} puntos -> {'PASA' if c == 6 and dd >= -.02 else 'no pasa'}")
    for n in ("50/50 solo largos", "50/50 solo cortos"):
        c = sum(R[(n, p)]["sharpe"] > R[("50/50 largos y cortos", p)]["sharpe"] for p in P3)
        ok = R[(n, P3[0])]["max_dd"] >= R[("50/50 largos y cortos", P3[0])]["max_dd"]
        say(f"D4 {n}: Sharpe {c}/3, caída {'ok' if ok else 'peor'} -> {'PASA' if c == 3 and ok else 'no pasa'}")
    if not syn:
        (base.RESULTS / "research_2026_12l.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
