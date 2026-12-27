"""Investigación dic-2026: ORO con el coste medido (12p: PAXG en Ethereum, 0.10 % ida y vuelta + ~0.02 $ de gas).

En 12p el oro no pasó con 0.30 % por lado y 0.25 $ de gas; el coste real medido es muy inferior. Se repite con 0.10 % por
lado (el doble del medido) y 0.05 $ de gas, sobre la versión simple y el bot de hoy. Para no depender de 20/60 se mira la
mediana de 6 velocidades, y se compara con MANTENER oro sin sistema.
CRITERIO (fijado ANTES): el sistema en oro PASA si la mediana de las 6 velocidades (con peso 25 %) sube el Sharpe del
conjunto en el total y en ambas mitades sin más caída, Y supera a mantener la misma parte en oro. Si solo pasa mantener
oro, la conclusión es diversificar, no aplicar el sistema.
Salida: results/research_2026_12q.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_12a as a12  # noqa: E402
import research_2026_12j as j  # noqa: E402
import research_2026_12m as m12  # noqa: E402
import research_2026_12n as n12  # noqa: E402
import research_2026_12p as p12  # noqa: E402

SP = ((10, 30), (15, 45), (20, 60), (30, 90), (40, 120), (50, 200))
OUT: list[str] = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def gold(d, w, f, s):
    a12.PT, a12.F, a12.FAST, a12.SLOW = (), 1.0, f, s
    e, tr = a12.simulate(d, .001, 0.0, False)
    r = e.pct_change().fillna(0)
    g = pd.Series(0.0, index=d.index)
    for t, *_ in tr:
        g[t] += .10 / p12.CAP
    return w * (r - (r != 0) * p12.IDLE / 252) - g


def main():
    syn = "--synthetic" in sys.argv
    a12.START = "2005-01-01"
    H = {s: m12.load(s, syn, j.START) for s in ("BTC", "ETH")}
    a = max([H[s].index[0] + pd.Timedelta(days=90) for s in H] + ([] if syn else [j.START]))
    b = min(H[s].index[-1] for s in H) + pd.Timedelta(hours=1)
    d = m12.load("ETH", True, j.START).resample("1D").last().tz_localize(None) if syn else a12.load("GC=F")
    hold = lambda w: w * (d.close.pct_change().fillna(0) - p12.IDLE / 252)  # noqa: E731
    say(f"# Oro con el coste medido — {'SINTÉTICOS' if syn else 'reales'}\n\n## Oro solo desde {d.index[0].date()} (100 %, por encima de lo que da el USDC en espera)")
    for n, r in [("mantener", hold(1.0))] + [(f"sistema {f}/{s}", gold(d, 1.0, f, s)) for f, s in SP]:
        x = p12.stats(r)
        say(f"{n:16s} {x['cagr']:+6.1%} al año · caída {x['dd']:+.0%} · Sharpe {x['sh']:.2f}")
    for c, kw in (("versión simple", dict(PT=())), ("bot de hoy", {})):
        x = n12.sysm(H, a, b, **kw)[0].resample("1D").last().ffill().pct_change().fillna(0)
        x.index = x.index.tz_localize(None)
        h = x.index[len(x) // 2]
        f_ = lambda r: (p12.stats(r), p12.stats(r[r.index < h])["sh"], p12.stats(r[r.index >= h])["sh"])  # noqa: B023, E731
        pr = lambda n, q: say(f"{n:28s} {q[0]['cagr']:+7.1%} {q[0]['dd']:+6.0%} {q[0]['sh']:6.2f} {q[0]['v']:6.0%} {q[0]['r']:6.0%} | {q[1]:.2f} / {q[2]:.2f}")  # noqa: E731
        say(f"\n## {c} + oro sobre el dinero parado (desde {x.index[0].date()})\n{'':28s} {'al año':>7s} {'caída':>6s} {'Sharpe':>6s} {'verdes':>6s} {'rojos':>6s} | Sharpe mitades")
        ref = f_(x)
        pr("solo BTC/ETH", ref)
        for w in (.25, .5):
            ho = f_(hold(w).reindex(x.index).fillna(0) + x)
            pr(f"+ {w:.0%} oro mantenido", ho)
            Q = {}
            for f, s in SP:
                Q[f] = f_(gold(d, w, f, s).reindex(x.index).fillna(0) + x)
                pr(f"+ {w:.0%} oro sistema {f}/{s}", Q[f])
            m = [float(np.median(z)) for z in ([q[0]["sh"] for q in Q.values()], [q[1] for q in Q.values()], [q[2] for q in Q.values()], [q[0]["dd"] for q in Q.values()])]
            up = m[0] > ref[0]["sh"] and m[1] > ref[1] and m[2] > ref[2] and m[3] >= ref[0]["dd"]
            uh = ho[0]["sh"] > ref[0]["sh"] and ho[1] > ref[1] and ho[2] > ref[2] and ho[0]["dd"] >= ref[0]["dd"]
            say(f"-> peso {w:.0%}: mediana del sistema {m[0]:.2f} ({m[1]:.2f} / {m[2]:.2f}), caída {m[3]:+.0%}: mejora {'sí' if up else 'no'} · supera a mantener {'sí' if m[0] > ho[0]['sh'] else 'no'} · mantener mejora {'sí' if uh else 'no'}")
    if not syn:
        (base.RESULTS / "research_2026_12q.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
