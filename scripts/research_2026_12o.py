"""AUDITORÍA, 2ª parte: confirmar lo que salió en 12n (jul-2018 -> hoy, BTC/ETH 50/50, tamaño 50 %).

En 12n: (a) 20/60 es un pico aislado (Sharpe 0.74; vecinas 0.19-0.38), (b) quitar parciales y stop que persigue mejora,
(c) el tamaño por volatilidad mejora, (d) una regla simple (largo solo sobre la media de 200) sale mejor que el bot.
Como 20/60 puede ser suerte, cada cambio se juzga con la MEDIANA de las 6 velocidades, no solo con 20/60.
CRITERIOS (fijados ANTES de ver resultados):
  C1 cambio de gestión o tamaño: la mediana del Sharpe de las 6 velocidades mejora en el total y en ambas mitades, 20/60 no
     empeora en ninguna mitad, y con los frenos de hoy 20/60 también mejora el Sharpe.
  C2 familia de media larga (100/150/200/250, solo largo): las 4 superan el Sharpe del bot en el total, >= 3 en ambas
     mitades, con caída no mayor que la del bot en la mediana.
  C3 mezcla mitad bot, mitad media larga: Sharpe mayor que el bot en el total y ambas mitades y caída menor.
"Verdes" = meses que ganan > 0.1 %; "planos" aparte (en 12n los meses a cero contaban como verdes).
Salida: results/research_2026_12o.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_12i as i12  # noqa: E402
import research_2026_12j as j  # noqa: E402
import research_2026_12m as m12  # noqa: E402
import research_2026_12n as n12  # noqa: E402

SP = ((10, 30), (15, 45), (20, 60), (30, 90), (40, 120), (50, 200))
MODS = {"BOT": {}, "sin reentrada": dict(PB_ATR=99.0), "señal + stop 2 ATR": dict(PT=()), "señal + stop 3 ATR": dict(PT=(), STOP_ATR=3.0),
        "solo señal": dict(PT=(), STOP_ATR=99.0), "BOT + volatilidad": dict(vol=True), "señal + stop 2 + volat.": dict(PT=(), vol=True)}
P3 = n12.P3
OUT: list[str] = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def met(eq):
    r = base.metrics(eq, [], 0)
    m = eq.resample("ME").last().pct_change().dropna()
    r["v"], r["r"] = float((m > .001).mean()), float((m < -.001).mean())
    return r


def row(n, r, ex=""):
    return f"{n:32s} {r['cagr']:+7.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['v']:6.0%} {r['r']:6.0%} {r['worst_month']:+7.1%} {ex}"


HEAD = f"{'':32s} {'al año':>7s} {'caída':>7s} {'Sharpe':>6s} {'verdes':>6s} {'rojos':>6s} {'peor m':>7s}"


def main():
    syn = "--synthetic" in sys.argv
    H = {s: m12.load(s, syn, j.START) for s in ("BTC", "ETH")}
    a = max([H[s].index[0] + pd.Timedelta(days=90) for s in H] + ([] if syn else [j.START]))
    b = min(H[s].index[-1] for s in H) + pd.Timedelta(hours=1)
    mid = a + (b - a) / 2
    per = dict(zip(P3, ((a, b), (a, mid), (mid, b))))
    say(f"# Auditoría, 2ª parte — {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}")
    L7 = i12.VARS["L7 hoy, vuelve a 7 d"]
    R, E, B = {}, {}, {}
    for n, kw in MODS.items():
        for f, s in SP:
            for lab, (s0, s1) in per.items():
                eq = n12.sysm(H, s0, s1, FAST=f, SLOW=s, **kw)[0]
                R[(n, f, lab)] = met(eq)
                if f == 20:
                    B[(n, lab)] = met(i12.overlay(eq, L7)[0])
                    if lab == P3[0]:
                        E[n] = eq
    say("\n## Sharpe por velocidad (total)\n" + f"{'':26s}" + "".join(f"{f}/{s}".rjust(9) for f, s in SP) + f"{'mediana':>9s} | mediana mitades | mediana caída")
    med = lambda n, lab, k="sharpe": float(np.median([R[(n, f, lab)][k] for f, _ in SP]))  # noqa: E731
    for n in MODS:
        say(f"{n:26s}" + "".join(f"{R[(n, f, P3[0])]['sharpe']:9.2f}" for f, _ in SP) + f"{med(n, P3[0]):9.2f} | {med(n, P3[1]):.2f} / {med(n, P3[2]):.2f} | {med(n, P3[0], 'max_dd'):+.0%}")
    say(f"\n## Con 20/60\n{HEAD} | Sharpe mitades | con los frenos de hoy: al año, caída, Sharpe")
    for n in MODS:
        c = B[(n, P3[0])]
        say(row(n, R[(n, 20, P3[0])], f"| {R[(n, 20, P3[1])]['sharpe']:.2f} / {R[(n, 20, P3[2])]['sharpe']:.2f} | {c['cagr']:+.1%} {c['max_dd']:+.0%} {c['sharpe']:.2f}"))
    fam = {f"media {k}, solo largo": (lambda c, k=k: (c > c.rolling(k).mean()) * .5) for k in (100, 150, 200, 250)}
    fam["4 medias juntas, solo largo"] = lambda c: sum((c > c.rolling(k).mean()) * .125 for k in (100, 150, 200, 250))
    fam["4 medias, largo+corto"] = lambda c: sum(np.sign(c - c.rolling(k).mean()).fillna(0) * .125 for k in (100, 150, 200, 250))
    say(f"\n## Media larga y mezclas (tamaño 50 %)\n{HEAD} | Sharpe mitades")
    for n, fn in fam.items():
        for lab, (s0, s1) in per.items():
            eq = n12.weights(H, s0, s1, fn)
            R[(n, lab)] = met(eq)
            if lab == P3[0]:
                E[n] = eq
        say(row(n, R[(n, P3[0])], f"| {R[(n, P3[1])]['sharpe']:.2f} / {R[(n, P3[2])]['sharpe']:.2f}"))
    d = lambda e: e.resample("1D").last().ffill().pct_change().fillna(0)  # noqa: E731
    M = "4 medias juntas, solo largo"
    mixes = {"mitad BOT + mitad 4 medias": ("BOT", M), "mitad señal+stop2 + 4 medias": ("señal + stop 2 ATR", M)}
    for n, (x, y) in mixes.items():
        r = pd.concat([d(E[x]), d(E[y])], axis=1).dropna().mean(axis=1)
        for lab, (s0, s1) in per.items():
            R[(n, lab)] = met((1 + r[(r.index >= s0) & (r.index < s1)]).cumprod())
        E[n] = (1 + r).cumprod()
        say(row(n, R[(n, P3[0])], f"| {R[(n, P3[1])]['sharpe']:.2f} / {R[(n, P3[2])]['sharpe']:.2f}"))
    say(f"Correlación diaria BOT / 4 medias: {pd.concat([d(E['BOT']), d(E[M])], axis=1).dropna().corr().iloc[0, 1]:.2f}")
    show = ["BOT", "señal + stop 2 ATR", "BOT + volatilidad", "señal + stop 2 + volat.", M, "mitad BOT + mitad 4 medias"]
    say("\n## Por años\n" + f"{'año':5s}" + "".join(f"{n[:23]:>25s}" for n in show))
    Y = pd.DataFrame({n: (lambda q: q.groupby(q.index.year).agg(lambda z: z.iloc[-1] / z.iloc[0] - 1))(E[n].resample("1D").last().ffill()) for n in show})
    for y, r in Y.iterrows():
        say(f"{y:<5d}" + "".join(f"{x:+25.1%}" for x in r))
    say("\n## VEREDICTO")
    for n in list(MODS)[1:]:
        m = sum(med(n, p) > med("BOT", p) for p in P3)
        h = all(R[(n, 20, p)]["sharpe"] >= R[("BOT", 20, p)]["sharpe"] for p in P3[1:])
        f = B[(n, P3[0])]["sharpe"] > B[("BOT", P3[0])]["sharpe"]
        say(f"C1 {n:26s} mediana {m}/3 · 20/60 en mitades {'ok' if h else 'no'} · con frenos {'ok' if f else 'no'} => {'PASA' if m == 3 and h and f else 'no pasa'}")
    bt = {p: R[("BOT", 20, p)]["sharpe"] for p in P3}
    ks = [f"media {k}, solo largo" for k in (100, 150, 200, 250)]
    t, hv = sum(R[(k, P3[0])]["sharpe"] > bt[P3[0]] for k in ks), sum(all(R[(k, p)]["sharpe"] > bt[p] for p in P3[1:]) for k in ks)
    dd = np.median([R[(k, P3[0])]["max_dd"] for k in ks])
    say(f"C2 media larga: total {t}/4 · ambas mitades {hv}/4 · caída mediana {dd:+.0%} (bot {R[('BOT', 20, P3[0])]['max_dd']:+.0%}) => {'PASA' if t == 4 and hv >= 3 and dd >= R[('BOT', 20, P3[0])]['max_dd'] else 'no pasa'}")
    for n in mixes:
        s = sum(R[(n, p)]["sharpe"] > bt[p] for p in P3)
        ok = s == 3 and R[(n, P3[0])]["max_dd"] > R[("BOT", 20, P3[0])]["max_dd"]
        say(f"C3 {n}: Sharpe {s}/3 · caída {R[(n, P3[0])]['max_dd']:+.0%} => {'PASA' if ok else 'no pasa'}")
    if not syn:
        (base.RESULTS / "research_2026_12o.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
