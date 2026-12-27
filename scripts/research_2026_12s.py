"""ORO con LOS MISMOS PARÁMETROS que BTC y ETH (Oier, 2026-12-27: "la que más gane, con los mismos parámetros [...] con la
propuesta más compleja y la más sencilla"). EMA 20/60 + ADX 20, stop 2 ATR, 25 % de la equity por activo, como BTC y ETH.

 compleja: parciales 1.5/3 ATR, stop que persigue 3 ATR y recompras (el bot de hoy) · sencilla: señal + stop
 cada una solo largo y largo+corto (el corto de PAXG exigiría un préstamo que hoy no tenemos: solo informativo)
 mantener el 25 % con banda de 5 puntos (compra y venta automáticas solo para volver al 25 %)
Coste 0.15 % por lado (swap + puente + margen) y 0.15 $ de gas por operación, sobre 125 $. Lo comprado deja de cobrar el 4 %.
CRITERIO (fijado ANTES): gana la variante realizable con más retorno anual en el conjunto, siempre que lo haga en ambas
mitades (o quede a < 0.5 puntos en una) y no tenga más caída que BTC/ETH sin oro.
Salida: results/research_2026_12s.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_12a as a12  # noqa: E402
import research_2026_12j as j  # noqa: E402
import research_2026_12m as m12  # noqa: E402
import research_2026_12n as n12  # noqa: E402
import research_2026_12p as p12  # noqa: E402

W, OUT = .25, []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def system(d, pt, short):
    a12.PT, a12.F, a12.FAST, a12.SLOW = pt, 1.0, 20, 60
    e, tr = a12.simulate(d, .0015, 0.0, short)
    r = e.pct_change().fillna(0)
    return r - (r != 0) * p12.IDLE / 252, tr


def main():
    syn = "--synthetic" in sys.argv
    a12.START = "2005-01-01"
    H = {s: m12.load(s, syn, j.START) for s in ("BTC", "ETH")}
    a = max([H[s].index[0] + pd.Timedelta(days=90) for s in H] + ([] if syn else [j.START]))
    b = min(H[s].index[-1] for s in H) + pd.Timedelta(hours=1)
    d = m12.load("ETH", True, j.START).resample("1D").last().tz_localize(None) if syn else a12.load("GC=F")
    hold = d.close.pct_change().fillna(0) - p12.IDLE / 252
    C, S = (1.5, 3.0), ()
    G = {"compleja, solo largo": system(d, C, False), "sencilla, solo largo": system(d, S, False),
         "compleja, largo+corto (*)": system(d, C, True), "sencilla, largo+corto (*)": system(d, S, True), "mantener": (hold, [])}
    say(f"# Oro con los parámetros de BTC y ETH — {'SINTÉTICOS' if syn else 'reales'}\n(*) no realizable hoy: haría falta pedir PAXG prestado")
    say("\n## Oro solo, 100 % del capital, por encima de lo que da el USDC en espera")
    say(f"{'':28s} {'desde 2005':>32s} | {'desde jul-2018':>32s} | operaciones al año, acierto")
    for n, (r, tr) in G.items():
        x, y = p12.stats(r), p12.stats(r[r.index >= "2018-07-01"])
        ops = f"{len(tr) / ((d.index[-1] - d.index[0]).days / 365.25):.1f}, {sum(t[2] > 0 for t in tr) / len(tr):.0%}" if tr else "-"
        say(f"{n:28s} {x['cagr']:+6.1%} al año, caída {x['dd']:+4.0%} S {x['sh']:5.2f} | {y['cagr']:+6.1%} al año, caída {y['dd']:+4.0%} S {y['sh']:5.2f} | {ops}")
    for c, kw in (("BTC/ETH con la gestión sencilla", dict(PT=())), ("BTC/ETH con la gestión compleja (bot de hoy)", {})):
        x = n12.sysm(H, a, b, **kw)[0].resample("1D").last().ffill().pct_change().fillna(0)
        x.index = x.index.tz_localize(None)
        h = x.index[len(x) // 2]
        f = lambda r: (p12.stats(r), p12.stats(r[r.index < h]), p12.stats(r[r.index >= h]))  # noqa: B023, E731
        say(f"\n## {c}, + oro al 25 %\n{'':28s} {'al año':>7s} {'caída':>6s} {'Sharpe':>6s} {'verdes':>6s} | al año en cada mitad")
        R = {"sin oro": f(x)}
        for n, (r, tr) in G.items():
            if n == "mantener":
                T, g, out = 1.0, 0.0, []
                rg = d.close.reindex(x.index, method="ffill").pct_change().fillna(0)
                for i, (rx, q) in enumerate(zip(x.values, rg.values)):
                    T0, dg = T, g * q
                    T += T0 * rx + dg - g * p12.IDLE / 365
                    g += dg
                    if i == 0 or abs(g / T - W) > .05:
                        T -= abs(W * T - g) * .0015 + .15 / p12.CAP
                        g = W * T
                    out.append(T)
                z = pd.Series(out, index=x.index).pct_change().fillna(0)
            else:
                k = pd.Series(0.0, index=d.index)
                for t, *_ in tr:
                    k[t] += .30 / p12.CAP
                z = x + (W * r - k).reindex(x.index).fillna(0)
            R[n] = f(z)
        for n, q in R.items():
            say(f"{n:28s} {q[0]['cagr']:+7.1%} {q[0]['dd']:+6.1%} {q[0]['sh']:6.2f} {q[0]['v']:6.0%} | {q[1]['cagr']:+.1%} / {q[2]['cagr']:+.1%}")
        real = [n for n in R if n != "sin oro" and "(*)" not in n]
        best = max(real, key=lambda n: R[n][0]["cagr"])
        ok = all(R[best][i]["cagr"] >= max(R[n][i]["cagr"] for n in real) - .005 for i in (1, 2)) and R[best][0]["dd"] >= R["sin oro"][0]["dd"]
        say(f"-> la que más gana: {best} · {'CUMPLE' if ok else 'no cumple'} el criterio")
    if not syn:
        (base.RESULTS / "research_2026_12s.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
