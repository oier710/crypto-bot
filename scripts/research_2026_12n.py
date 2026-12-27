"""AUDITORÍA dic-2026: ¿está bien la estrategia? (Oier, 2026-12-27: "visión de trader auditor [...] qué activos").

BTC/ETH 50/50, tamaño 50 % (producción desde hoy), sin frenos, jul-2018 -> hoy, salvo donde se diga.
 1 Rivales simples: comprar y mantener; largo solo sobre la media de 200; signo del retorno a 90 días; conjunto Donchian
   largo del estudio publicado de Zarattini, Pagani y Barbon (2025; volatilidad objetivo 25 %), que no hemos ajustado.
 2 Piezas: quitar una cada vez (ADX, parciales, reentrada, persigue, todo salvo la señal).
 3 Velocidad: 6 pares de medias por separado (¿depende de haber elegido 20/60?).
 4 Mejoras de manual: conjunto de 3 velocidades (10/30, 20/60, 40/120), tamaño por volatilidad y ambas.
 5 Suerte: bootstrap por bloques de 30 días, con la ventaja medida y con la mitad.
 6 Real frente a simulado desde el 26-sep-2026.
 7 Otros mercados (Yahoo, diario, 2005 -> hoy): mismo sistema en 20 mercados de futuros, divisas e índices; correlación y
   mezcla con BTC/ETH. Y liquidez actual de oro y plata en Arbitrum (DefiLlama).
CRITERIO para 4 y 7 (fijado ANTES): Sharpe mayor en el total y en ambas mitades, caída menor y meses en verde no menos.
Nada se despliega por este estudio: las candidatas van a la revisión del 16-ene.
Salida: results/research_2026_12n.txt
"""
from __future__ import annotations

import inspect
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_11k as k11  # noqa: E402
import research_2026_12a as a12  # noqa: E402
import research_2026_12j as j  # noqa: E402
import research_2026_12m as m12  # noqa: E402
from bot.indicators import atr  # noqa: E402

_src = inspect.getsource(j.build)
_o = "f = frac(v, None, side) * cn['size']"
assert _src.count(_o) == 1
_a = "    ns = dict(vars(k11))\n"
_ns = dict(vars(j))
exec(_src.replace(_o, _o + " * VM(day)").replace(_a, _a + "    ns['VM'] = lambda day: 1.0\n"), _ns)  # noqa: S102
SIM = _ns["build"]()
G = SIM.__globals__
DEF = {k: G[k] for k in ("FAST", "SLOW", "ADX_MIN", "PT", "PB_ATR", "STOP_ATR", "TRAIL_K")}
F50, F75 = k11.REFS[0], k11.REFS[2]
P3 = ("COMPLETO", "1ª MITAD", "2ª MITAD")
OUT: list[str] = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def vmult(d):
    """Tamaño inverso a la volatilidad: ATR% mediano hasta ayer / ATR% de ayer, entre 0.5 y 1.5."""
    p = (atr(d, 14) / d.close)
    x = (p.expanding(60).median() / p).clip(.5, 1.5).shift(1).fillna(1.0)
    return lambda day: float(x.get(day, 1.0))


def sysm(H, a, b, w=None, size=F50, cap=base.CAPITAL, vol=False, **kw):
    eqs, tr = [], []
    for s, ws in (w or {"BTC": .5, "ETH": .5}).items():
        G.update(DEF | kw)
        h, d = H[s], base.daily_from_hourly(H[s])
        G["VM"] = vmult(d) if vol else (lambda day: 1.0)
        e, x = SIM(h[(h.index >= a) & (h.index < b)], d, size, cap * ws, k11.COST[s], k11.APR[s], None)
        eqs.append(e)
        tr += [t[2] for t in x.trades]
    G.update(DEF)
    return pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1), tr


def ens(H, a, b, vol=False):
    r = [sysm(H, a, b, cap=base.CAPITAL / 3, vol=vol, FAST=f, SLOW=s) for f, s in ((10, 30), (20, 60), (40, 120))]
    return pd.concat([x[0] for x in r], axis=1).sum(axis=1), sum((x[1] for x in r), [])


def weights(H, a, b, fn, cost=.001):
    """Cartera diaria BTC/ETH con peso fn(cierres diarios); decide con el cierre de ayer."""
    out = []
    for s in ("BTC", "ETH"):
        c = base.daily_from_hourly(H[s]).close
        w = fn(c).shift(1).fillna(0)
        r = w * c.pct_change().fillna(0) - w.diff().abs().fillna(0) * cost
        out.append(r[(r.index >= a) & (r.index < b)])
    return (1 + pd.concat(out, axis=1).mean(axis=1)).cumprod() * base.CAPITAL


def donchian(c):
    v = (.25 / (c.pct_change().rolling(90).std() * np.sqrt(365))).clip(upper=2.0)
    sig = []
    for n in (5, 10, 20, 30, 60, 90, 150, 250, 360):
        up, lo = c.rolling(n).max(), c.rolling(n).min()
        mid, on, st, x = ((up + lo) / 2).to_numpy(), False, 0.0, np.zeros(len(c))
        C, U = c.to_numpy(), up.to_numpy()
        for i in range(len(C)):
            if np.isnan(U[i]):
                continue
            if not on and C[i] >= U[i]:
                on, st = True, mid[i]
            elif on:
                st = max(st, mid[i])
                on = C[i] > st
            x[i] = on
        sig.append(pd.Series(x, index=c.index))
    return pd.concat(sig, axis=1).mean(axis=1) * v.fillna(0)


def met(eq, tr=()):
    r = base.metrics(eq, [(0, "", p) for p in tr], 0)
    r["verde"] = 1 - r["neg_months"] / max(r["months"], 1)
    d = eq.resample("1D").last().ffill()
    under = (d < d.cummax()).astype(int)
    r["agua"] = int(under.groupby((under == 0).cumsum()).sum().max())
    return r


HEAD = f"{'':34s} {'al año':>7s} {'caída':>7s} {'Sharpe':>6s} {'ret/caída':>9s} {'verdes':>6s} {'peor m':>7s} {'días sin máx.':>13s} | Sharpe mitades"


def table(title, items, a, b):
    say(f"\n## {title}\n{HEAD}")
    mid, R = a + (b - a) / 2, {}
    for n, fn in items.items():
        for lab, (s0, s1) in zip(P3, ((a, b), (a, mid), (mid, b))):
            x = fn(s0, s1)
            R[(n, lab)] = met(*x) if isinstance(x, tuple) else met(x)
        r = R[(n, P3[0])]
        say(f"{n:34s} {r['cagr']:+7.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['cagr'] / -r['max_dd']:9.2f} {r['verde']:6.0%} {r['worst_month']:+7.1%} "
            f"{r['agua']:13d} | {R[(n, P3[1])]['sharpe']:.2f} / {R[(n, P3[2])]['sharpe']:.2f}")
    return R


def verdict(R, ref, names):
    for n in names:
        sh = sum(R[(n, p)]["sharpe"] > R[(ref, p)]["sharpe"] for p in P3)
        c, r = R[(n, P3[0])], R[(ref, P3[0])]
        ok = sh == 3 and c["max_dd"] > r["max_dd"] and c["verde"] >= r["verde"]
        say(f"-> {n}: Sharpe {sh}/3 · caída {'menor' if c['max_dd'] > r['max_dd'] else 'mayor'} · verdes {(c['verde'] - r['verde']) * 100:+.0f} puntos => {'PASA' if ok else 'no pasa'}")


def luck(eq):
    r = eq.resample("1D").last().ffill().pct_change().dropna().to_numpy()
    n, B, S = len(r), 30, 4000
    t = r.mean() / r.std() * np.sqrt(n)
    say(f"\n## Suerte: {n} días; estadístico t de la ventaja {t:.2f} (2 = convincente con UNA prueba; llevamos > 150)")
    rng = np.random.default_rng(1)
    for lab, adj in (("ventaja medida", 0.0), ("mitad de la ventaja", r.mean() / 2), ("sin ventaja", r.mean())):
        cells = []
        for y in (1, 2, 3, 5):
            L = 365 * y
            ix = (rng.integers(0, n, (S, L // B + 1))[:, :, None] + np.arange(B)).reshape(S, -1)[:, :L] % n
            c = np.cumprod(1 + r[ix] - adj, axis=1)
            dd = (c / np.maximum.accumulate(c, axis=1) - 1).min(axis=1)
            cells.append(f"{y}a: pierde {np.mean(c[:, -1] < 1):.0%}, mediana {np.median(c[:, -1]) - 1:+.0%}, malo(5 %) {np.quantile(c[:, -1], .05) - 1:+.0%}, caída típica {np.median(dd):.0%}")
        say(f"{lab:20s} | " + " | ".join(cells))


def live(H):
    t0 = pd.Timestamp("2026-09-26 22:00", tz="UTC")
    b = min(H[s].index[-1] for s in ("BTC", "ETH", "ARB")) + pd.Timedelta(hours=1)
    W = {"BTC": .425, "ETH": .425, "ARB": .15}
    e, tr = sysm(H, t0, b, W, F75)
    e2, _ = sysm(H, t0, b, W, F75, TRAIL_K=2.0)
    real = float((Path(__file__).resolve().parent.parent / "logs" / "equity.csv").read_text().strip().splitlines()[-1].split(",")[-3])
    hold = np.mean([H[s].close.iloc[-1] / H[s].close[H[s].index >= t0].iloc[0] - 1 for s in ("BTC", "ETH")])
    say(f"\n## Real frente a simulado, 26-sep -> {b.date()}")
    say(f"Real {real:.2f} $ ({real / base.CAPITAL - 1:+.1%}) · simulado {e.iloc[-1]:.2f} $ ({e.iloc[-1] / base.CAPITAL - 1:+.1%}, caída {met(e)['max_dd']:+.1%}, {len(tr)} cierres) · "
        f"simulado persiguiendo a 2 ATR {e2.iloc[-1]:.2f} $ · comprar y mantener BTC/ETH {hold:+.1%}")


MK = {"GC=F": "oro", "SI=F": "plata", "HG=F": "cobre", "PL=F": "platino", "CL=F": "petróleo", "NG=F": "gas natural", "ZC=F": "maíz", "ZW=F": "trigo", "ZS=F": "soja",
      "KC=F": "café", "SB=F": "azúcar", "CC=F": "cacao", "ZN=F": "bono 10 a", "ZB=F": "bono 30 a", "EURUSD=X": "euro", "JPY=X": "yen", "GBPUSD=X": "libra",
      "AUDUSD=X": "dólar austr.", "^GSPC": "S&P 500", "^N225": "Nikkei"}


def shp(r):
    return float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 100 and r.std() > 0 else np.nan


def markets(cr, syn):
    a12.START, a12.F = "2005-01-01", .5
    LS, LO = {}, {}
    say("\n## Otros mercados, mismo sistema (Sharpe; coste 0.05 % por lado, sin financiación)")
    say(f"{'mercado':14s} {'desde':10s} {'largo+corto':>11s} {'solo largo':>10s} {'mantener':>8s} {'corr. BTC/ETH':>13s} | desde 2018: largo+corto, solo largo")
    c5 = cr.resample("1D").last().ffill()
    c5 = c5[c5.index.dayofweek < 5].pct_change().dropna()
    c5.index = c5.index.tz_localize(None)
    for t, n in MK.items():
        try:
            d = m12.load("ETH", True, j.START).resample("1D").last().tz_localize(None) if syn else a12.load(t)
            d = d[(d > 0).all(axis=1)]
            x, y = (a12.simulate(d, .0005, 0.0, s)[0].pct_change().dropna() for s in (True, False))
        except Exception as e:  # noqa: BLE001 - un mercado sin datos no invalida el resto
            say(f"{n:14s} sin datos ({str(e)[:80]})")
            continue
        LS[n], LO[n] = x, y
        z = pd.concat([x, c5], axis=1).dropna()
        say(f"{n:14s} {d.index[0].date()} {shp(x):11.2f} {shp(y):10.2f} {shp(d.close.pct_change().dropna()):8.2f} {z.corr().iloc[0, 1]:13.2f} | {shp(x[x.index >= '2018-07-01']):.2f}, {shp(y[y.index >= '2018-07-01']):.2f}")
    norm = lambda r: (r * (.10 / np.sqrt(252) / r.rolling(90).std().shift(1)).clip(upper=5)).dropna()  # noqa: E731 - 10 % de volatilidad
    say(f"Mediana de Sharpe por mercado: largo+corto {np.median([shp(x) for x in LS.values()]):.2f}, solo largo {np.median([shp(x) for x in LO.values()]):.2f}")
    C = norm(c5)
    for lab, sel in (("20 mercados L+C", LS), ("20 mercados solo largo", LO), ("oro solo largo", {"oro": LO.get("oro")}), ("oro y plata solo largo", {k: LO.get(k) for k in ("oro", "plata")})):
        sel = {k: v for k, v in sel.items() if v is not None}
        if not sel:
            continue
        B = pd.concat([norm(v) for v in sel.values()], axis=1).mean(axis=1)
        say(f"Cesta {lab}: Sharpe {shp(B):.2f} desde 2005; {shp(B[B.index >= '2018-07-01']):.2f} desde 2018")
        z = pd.concat([C, B], axis=1).dropna()
        z.iloc[:, 1] *= z.iloc[:, 0].std() / z.iloc[:, 1].std()
        half = z.index[len(z) // 2]
        for w in (.3, .5):
            mix = z.iloc[:, 0] * (1 - w) + z.iloc[:, 1] * w
            f = lambda r: (shp(r), float(((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min()), float(((1 + r).resample("ME").prod() > 1).mean()))  # noqa: E731
            q, o = f(mix * z.iloc[:, 0].std() / mix.std()), f(z.iloc[:, 0])
            hs = [shp(mix[k]) > shp(z.iloc[:, 0][k]) for k in (z.index < half, z.index >= half)]
            ok = q[0] > o[0] and all(hs) and q[1] > o[1] and q[2] >= o[2]
            say(f"   {1 - w:.0%} BTC/ETH + {w:.0%} cesta, a igual riesgo: Sharpe {o[0]:.2f} -> {q[0]:.2f} · caída {o[1]:.0%} -> {q[1]:.0%} · verdes {o[2]:.0%} -> {q[2]:.0%} · mitades {sum(hs)}/2 => {'PASA' if ok else 'no pasa'}")


def liquidity():
    import requests
    p = requests.get("https://yields.llama.fi/pools", timeout=60).json()["data"]
    say("\n## Liquidez en Arbitrum hoy (DefiLlama): metales y divisas tokenizados")
    k = [x for x in p if x["chain"] == "Arbitrum" and any(s in x["symbol"].upper() for s in ("XAU", "PAXG", "GOLD", "XAG", "SILVER", "EUR", "JPY", "GBP"))]
    for x in sorted(k, key=lambda x: -(x["tvlUsd"] or 0))[:15]:
        say(f"{x['project']:22s} {x['symbol']:24s} {x['tvlUsd']:>14,.0f} $  volumen 24 h {x.get('volumeUsd1d') or 0:>12,.0f} $  apy {x.get('apy') or 0:.1f} %")


def main():
    syn = "--synthetic" in sys.argv
    H = {s: m12.load(s, syn, j.START if s != "ARB" else pd.Timestamp("2026-04-01", tz="UTC")) for s in ("BTC", "ETH", "ARB")}
    a = max([H[s].index[0] + pd.Timedelta(days=90) for s in ("BTC", "ETH")] + ([] if syn else [j.START]))
    b = min(H[s].index[-1] for s in ("BTC", "ETH")) + pd.Timedelta(hours=1)
    say(f"# Auditoría de la estrategia — {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}")
    A = "BOT (tamaño 50 %)"
    S = lambda **k: (lambda x, y: sysm(H, x, y, **k))  # noqa: E731
    W = lambda fn: (lambda x, y: weights(H, x, y, fn))  # noqa: E731
    table("1. Rivales simples", {A: S(), "BOT tamaño 75 % (hasta hoy)": S(size=F75), "mantener BTC/ETH al 100 %": W(lambda c: c * 0 + 1.0), "mantener BTC/ETH al 50 %": W(lambda c: c * 0 + .5),
                                 "media de 200, solo largo, 50 %": W(lambda c: (c > c.rolling(200).mean()) * .5), "signo a 90 días, solo largo, 50 %": W(lambda c: (c.pct_change(90) > 0) * .5),
                                 "signo a 90 días, largo+corto, 50 %": W(lambda c: np.sign(c.pct_change(90)).fillna(0) * .5), "Donchian publicado, solo largo": W(donchian)}, a, b)
    table("2. ¿Qué pieza aporta? (se quita una cada vez)", {A: S(), "sin filtro ADX": S(ADX_MIN=0), "sin parciales ni persecución": S(PT=()), "sin reentrada": S(PB_ATR=99.0),
                                                              "sin stop que persigue": S(TRAIL_K=99.0), "solo la señal (sin stops)": S(PT=(), STOP_ATR=99.0)}, a, b)
    table("3. ¿Depende de haber elegido 20/60?", {f"EMA {f}/{s}": S(FAST=f, SLOW=s) for f, s in ((10, 30), (15, 45), (20, 60), (30, 90), (40, 120), (50, 200))}, a, b)
    items = {A: S(), "conjunto 3 velocidades": lambda x, y: ens(H, x, y), "tamaño por volatilidad": S(vol=True), "conjunto + volatilidad": lambda x, y: ens(H, x, y, True)}
    R = table("4. Mejoras de manual", items, a, b)
    verdict(R, A, list(items)[1:])
    eq = sysm(H, a, b)[0]
    for f in ((lambda: luck(eq)), (lambda: live(H)), (lambda: markets(eq, syn)), liquidity):
        try:
            f()
        except Exception:  # noqa: BLE001 - un bloque que falla no invalida los demás
            say("BLOQUE FALLIDO: " + traceback.format_exc()[-600:])
    if not syn:
        (base.RESULTS / "research_2026_12n.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
