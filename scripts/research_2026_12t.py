"""¿ORO APALANCADO? (Oier, 2026-12-27). Además de mantener un 25 % sin deuda (12s), se compara:
 - 2x y 3x sobre ese 25 % (exposición 50 % y 75 %) con deuda en USDC al 6 % anual
 - la misma exposición SIN deuda, con el dinero que está parado (50 % y 75 %)
Reajuste con banda del 20 % de la exposición objetivo. Liquidación si la garantía cae a 1.10 veces la deuda.
CRITERIO (fijado ANTES): el apalancado PASA solo si, a igual exposición, gana más que hacerlo sin deuda y no tiene más caída.
Salida: results/research_2026_12t.txt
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

OUT, DEBT = [], .06


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def mix(x, g, own, lev):
    """own = dinero propio en oro (parte de la cartera); lev = veces. Devuelve la curva y el nº de reajustes y liquidaciones."""
    T, G, D, n, liq, out = 1.0, 0.0, 0.0, 0, 0, []
    tgt = own * lev
    for i, (rx, rg) in enumerate(zip(x.values, g.values)):
        T0 = T
        d = G * rg
        intr = D * DEBT / 365 + max(G - D, 0) * p12.IDLE / 365
        G += d
        T += T0 * rx + d - intr
        if D > 0 and G < 1.10 * D:
            T -= G * .05                         # penalización de la liquidación
            G = D = 0.0
            liq += 1
        if i == 0 or abs(G / T - tgt) > .2 * tgt:
            T -= abs(tgt * T - G) * .0015 + .15 / p12.CAP
            G, D, n = tgt * T, tgt * T * (1 - 1 / lev), n + 1
        out.append(T)
    return pd.Series(out, index=x.index).pct_change().fillna(0), n, liq


def main():
    syn = "--synthetic" in sys.argv
    a12.START = "2005-01-01"
    H = {s: m12.load(s, syn, j.START) for s in ("BTC", "ETH")}
    a = max([H[s].index[0] + pd.Timedelta(days=90) for s in H] + ([] if syn else [j.START]))
    b = min(H[s].index[-1] for s in H) + pd.Timedelta(hours=1)
    d = m12.load("ETH", True, j.START).resample("1D").last().tz_localize(None) if syn else a12.load("GC=F")
    say("# ¿Oro apalancado? Deuda al 6 % anual")
    zero = pd.Series(0.0, index=pd.date_range(d.index[0], d.index[-1]))
    g0 = d.close.reindex(zero.index, method="ffill").pct_change().fillna(0)
    say(f"\n## Oro solo desde {d.index[0].date()}, con todo el dinero en oro")
    for lev in (1, 2, 3):
        r, n, liq = mix(zero, g0, 1.0, lev)
        s = p12.stats(r)
        say(f"{lev}x: {s['cagr']:+6.1%} al año · caída {s['dd']:+.0%} · Sharpe {s['sh']:.2f} · liquidaciones {liq}")
    x = n12.sysm(H, a, b, PT=())[0].resample("1D").last().ffill().pct_change().fillna(0)
    x.index = x.index.tz_localize(None)
    g = d.close.reindex(x.index, method="ffill").pct_change().fillna(0)
    say(f"\n## Sobre BTC/ETH con la gestión sencilla (desde {x.index[0].date()})")
    s = p12.stats(x)
    say(f"{'sin oro':44s} {s['cagr']:+6.1%} al año · caída {s['dd']:+.1%} · Sharpe {s['sh']:.2f} · verdes {s['v']:.0%}")
    for lab, own, lev in (("25 % sin deuda", .25, 1), ("25 % a 2x (exposición 50 %)", .25, 2), ("50 % sin deuda (exposición 50 %)", .5, 1),
                          ("25 % a 3x (exposición 75 %)", .25, 3), ("75 % sin deuda (exposición 75 %) (*)", .75, 1)):
        r, n, liq = mix(x, g, own, lev)
        s = p12.stats(r)
        say(f"{lab:44s} {s['cagr']:+6.1%} al año · caída {s['dd']:+.1%} · Sharpe {s['sh']:.2f} · verdes {s['v']:.0%} · {n} reajustes, {liq} liquidaciones")
    say("(*) no cabe: BTC y ETH pueden usar a la vez hasta el 50 % del dinero")
    if not syn:
        (base.RESULTS / "research_2026_12t.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
