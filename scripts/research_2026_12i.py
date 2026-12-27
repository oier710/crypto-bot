"""Investigación dic-2026 (9ª parte): LOS FRENOS DEL BOT (−5 % en el día / −25 % desde máximo), jul-2018 -> hoy.

Motivo: en 12h (datos nunca usados) el sistema cayó un 39 %. El bot real cierra todo y se PARA (hasta que alguien borre
`halted` a mano) si pierde un 5 % en el día o un 25 % desde máximo; ningún estudio lo había simulado.

Método: curva horaria de la cartera BTC/ETH 50/50 con la gestión v6 (12h) y, encima, la regla de freno (0 = fuera, 0.5 =
mitad, 1 = normal). Aproximaciones: al volver se retoman las posiciones que tendría el sistema; coste 0.30 % de la
cartera por cada cierre o reapertura completos; se mira cada hora (el bot, cada 15 min). Al reanudar, el máximo se
pone a cero (si no, volvería a pararse al instante).

Variantes (fijadas ANTES de ver resultados):
  L1/L7/L30 frenos de hoy, reanudando a mano a los 1 / 7 / 30 días. Referencia: L7
  N   sin frenos (lo que suponían todos los estudios)
  D8  día −8 %, máximo −25 %, 7 días
  M   sin límite diario, solo máximo −25 %, 7 días
  M40 sin límite diario, solo máximo −40 % (catástrofe), 7 días
  G   gradual: media posición con caída > 15 % hasta recuperar a −10 %; parada solo a −40 %
Criterio: PASA si frente a L7 tiene más retorno y más Sharpe en el total y en ambas mitades, y la caída máxima del total
no empeora más de 2 puntos. Si algo gana en retorno con más caída, es una decisión de riesgo de Oier, no una mejora.
Salida: results/research_2026_12i.txt y .csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_12h as h12  # noqa: E402

COST = 0.003
# nombre: (límite día, límite máximo, días parado, gradual)
VARS = {"L7 hoy, vuelve a 7 d": (.05, .25, 7, False), "L1 hoy, vuelve a 1 d": (.05, .25, 1, False),
        "L30 hoy, vuelve a 30 d": (.05, .25, 30, False), "N sin frenos": (9, 9, 0, False),
        "D8 día -8 %": (.08, .25, 7, False), "M solo max -25 %": (9, .25, 7, False),
        "M40 solo max -40 %": (9, .40, 7, False), "G gradual": (9, .40, 7, True)}


def overlay(eq, var):
    dl, ml, wait, grad = var
    r = eq.pct_change().fillna(0).values
    days = eq.index.floor("D").asi8
    idx = eq.index
    out = np.empty(len(r))
    e = peak = dstart = 1.0
    m, last, resume, ev = 1.0, None, None, []
    for i in range(len(r)):
        e *= 1 + m * r[i]
        if days[i] != last:
            last, dstart = days[i], e
        if m == 0 and idx[i] >= resume:
            m, peak, dstart = 1.0, e, e
            e *= 1 - COST
        if m > 0:
            peak = max(peak, e)
            dd, day = e / peak - 1, e / dstart - 1
            if dd < -ml or day < -dl:
                ev.append((idx[i], "máximo" if dd < -ml else "día", dd, day))
                e *= 1 - COST * m
                m, resume = 0.0, idx[i].floor("D") + pd.Timedelta(days=wait, minutes=5)
            elif grad:
                new = 0.5 if m == 1 and dd < -.15 else 1.0 if m == .5 and dd > -.10 else m
                if new != m:
                    e *= 1 - COST * abs(new - m)
                    m = new
        out[i] = e
    return pd.Series(out, index=idx), ev


def main():
    syn = "--synthetic" in sys.argv
    if not syn:
        base.DAYS = (pd.Timestamp.now(tz="UTC") - h12.START).days + 100
    data = {}
    for sym in ("BTC", "ETH"):
        h = base.load_hourly(sym, syn)
        h = h[~h.index.duplicated()].sort_index()
        data[sym] = (h, base.daily_from_hourly(h))
    a = max([x[0].index[0] + pd.Timedelta(days=90) for x in data.values()] + ([] if syn else [h12.START]))
    b = min(x[0].index[-1] for x in data.values())
    _, eq = h12.run(data, h12.VARS["A actual (3 ATR)"], a, b)
    mid = a + (b - a) / 2
    old = pd.Timestamp("2024-03-27", tz="UTC")
    per = [("COMPLETO", a, b), ("1ª MITAD", a, mid), ("2ª MITAD", mid, b), ("DESDE MAR-2024", old, b)]
    out = [f"# Frenos del bot — BTC/ETH 1h {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}"]
    chk, _ = overlay(eq, VARS["N sin frenos"])
    out.append(f"Comprobación: sin frenos = curva original, diferencia {float((chk / (eq / eq.iloc[0]) - 1).abs().max()):.1e}")
    R, rows = {}, []
    for lab, s0, s1 in per:
        seg = eq[(eq.index >= s0) & (eq.index <= s1)]
        if len(seg) < 1000:
            continue
        out += ["", f"## {lab} ({seg.index[0].date()} -> {seg.index[-1].date()})",
                f"{'variante':24s} {'retorno':>8s} {'CAGR':>7s} {'caída':>7s} {'Sharpe':>6s} {'meses-':>7s} {'peor m':>7s} {'paradas día/máx':>16s}"]
        for n, v in VARS.items():
            c, ev = overlay(seg, v)
            r = base.metrics(c, [], 0)
            nd = sum(x[1] == "día" for x in ev)
            R[(n, lab)] = r
            rows.append(dict(variante=n, periodo=lab, paradas_dia=nd, paradas_max=len(ev) - nd, **r))
            out.append(f"{n:24s} {r['ret']:+8.1%} {r['cagr']:+7.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['neg_months']:3d}/{r['months']:<3d} "
                       f"{r['worst_month']:+7.1%} {nd:9d}/{len(ev) - nd}")
    _, ev = overlay(eq, VARS["L7 hoy, vuelve a 7 d"])
    out += ["", "## Cuándo habrían saltado los frenos de hoy (L7) y qué hizo el sistema sin frenos los 7 días siguientes"]
    aft = []
    for t, k, dd, day in ev:
        w = eq[(eq.index >= t) & (eq.index <= t + pd.Timedelta(days=7))]
        aft.append(w.iloc[-1] / w.iloc[0] - 1)
        out.append(f"{t:%Y-%m-%d %H}h  {k:7s} desde máx {dd:+.1%}  día {day:+.1%}  -> 7 días después {aft[-1]:+.1%}")
    if aft:
        out.append(f"Total {len(aft)}; media a 7 días {np.mean(aft):+.2%}; positivas {np.mean(np.array(aft) > 0):.0%}")
    ref = "L7 hoy, vuelve a 7 d"
    out += ["", "## VEREDICTO (frente a L7)"]
    P = ("COMPLETO", "1ª MITAD", "2ª MITAD")
    for n in VARS:
        if n == ref:
            continue
        w = [sum(R[(n, p)][k] > R[(ref, p)][k] for p in P) for k in ("ret", "sharpe")]
        d = R[(n, "COMPLETO")]["max_dd"] - R[(ref, "COMPLETO")]["max_dd"]
        out.append(f"{n:24s} retorno {w[0]}/3 · Sharpe {w[1]}/3 · caída {d * 100:+.1f} puntos -> {'PASA' if w == [3, 3] and d >= -.02 else 'no pasa'}")
    print("\n".join(out))
    if not syn:
        (base.RESULTS / "research_2026_12i.txt").write_text("\n".join(out) + "\n")
        pd.DataFrame(rows).to_csv(base.RESULTS / "research_2026_12i.csv", index=False)


if __name__ == "__main__":
    main()
