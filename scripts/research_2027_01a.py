"""Investigación ene-2027 (1ª parte): CAZADOR DE EXPLOSIONES, posible segundo bot.

Idea de Oier (2027-01-02): un bot aparte que estudie muchas monedas, entre cuando van a explotar (arriba o abajo) con un
stop ajustadísimo, aproveche solo la tendencia grande y, cuando se acabe, busque otra oportunidad.
REGLAS (fijadas ANTES de ver resultados). Velas de 1 h de Coinbase, ~28 monedas, 2018 -> hoy.
  Entrada: el cierre de 1 h rompe el máximo (largo) o mínimo (corto) de 20 días y el volumen de 24 h es >= 2 veces su media
    de 30 días. Se entra en la apertura siguiente. Solo monedas con > 2 M$/día de media en 30 días en ese momento.
  Cartera: 4 huecos del 25 % de la equity, sin apalancamiento. Si sobran señales, primero la de más volumen relativo.
  Stop inicial: 0.25, 0.5, 1 o 2 ATR diarios. Salida: (P) persigue a la misma distancia del stop; (G) persigue a 3 ATR, para
    dejar correr la tendencia grande. Principal: 0.5 ATR con salida G.
  Extra: solo tras calma (ATR en el 40 % más bajo de 90 días); canal de 10 y 40 días; solo largos; solo BTC/ETH.
COSTES: real = 0.10 %/lado BTC/ETH, 0.35 %/lado el resto, gas 0.03 $, cortos +0.10 %/lado y 10 %/año. También sin costes y
  baratos (0.10 % para todas). El stop se ejecuta a su precio o en la apertura si hay hueco: es favorable a la idea.
CRITERIO para seguir adelante, con costes reales: gana en el total y en ambas mitades; caída máxima menor del 40 %; >= 50 %
  de meses en verde; sigue ganando sin sus 5 mejores operaciones; y los vecinos (stop de al lado, canal 10 y 40) también ganan.
CONTROL: entradas al azar (misma moneda y frecuencia, lado al azar) con el mismo stop y salida, 20 veces.
AVISO: la lista son monedas que hoy siguen cotizando; faltan las que murieron. Eso favorece a los largos.
Salida: results/research_2027_01a.txt
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd

COINS = {"BTC": 2017, "ETH": 2017, "LTC": 2017, "BCH": 2018, "ETC": 2018, "XRP": 2019, "XLM": 2019, "LINK": 2019, "ATOM": 2020,
         "ALGO": 2019, "AAVE": 2020, "UNI": 2020, "CRV": 2021, "ADA": 2021, "DOGE": 2021, "DOT": 2021, "SOL": 2021, "AVAX": 2021,
         "FIL": 2020, "ICP": 2021, "SHIB": 2021, "NEAR": 2022, "INJ": 2022, "APT": 2022, "ARB": 2023, "OP": 2022, "SUI": 2023,
         "LDO": 2022}
CAP, SLOTS, GAS = 115.75, 4, 0.03
OUT: list[str] = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def load(sym, syn):
    if syn:
        rng = np.random.default_rng(sum(map(ord, sym)))
        ix = pd.date_range("2023-01-01", periods=24 * 700, freq="1h", tz="UTC")
        c = 100 * np.exp(np.cumsum(rng.standard_t(4, len(ix)) * .005))
        o = np.r_[100, c[:-1]]
        w = np.abs(rng.normal(0, .003, (2, len(ix))))
        return pd.DataFrame(dict(open=o, high=np.maximum(o, c) * (1 + w[0]), low=np.minimum(o, c) * (1 - w[1]), close=c,
                                 volume=1e6 * rng.lognormal(0, 1, len(ix)) / c), index=ix)
    from bot.data import fetch_coinbase
    st = pd.Timestamp(f"{COINS[sym]}-09-01" if COINS[sym] == 2017 else f"{COINS[sym]}-01-01", tz="UTC")
    for k in range(4):
        try:
            d = fetch_coinbase(sym, "1h", (pd.Timestamp.now(tz="UTC") - st).days, verbose=False)
            break
        except Exception:  # noqa: BLE001 - red puntual
            if k == 3:
                raise
            time.sleep(5)
    d.index = pd.to_datetime(d["timestamp"], unit="ms", utc=True)
    return d[~d.index.duplicated()].sort_index()[["open", "high", "low", "close", "volume"]]


def prep(raw):
    ix = pd.date_range(min(d.index[0] for d in raw.values()), max(d.index[-1] for d in raw.values()), freq="1h")
    D = {}
    for s, d in raw.items():
        first = ix.get_loc(d.index[0])
        x = d.reindex(ix)
        x["close"] = x.close.ffill()
        for k in ("open", "high", "low"):
            x[k] = x[k].fillna(x.close)
        x["volume"] = x.volume.fillna(0)
        dd = d.resample("1D").agg(dict(high="max", low="min", close="last")).dropna()
        pc = dd.close.shift()
        tr = pd.concat([dd.high - dd.low, (dd.high - pc).abs(), (dd.low - pc).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        calm = (atr / dd.close).rolling(90).rank(pct=True) <= .4
        day = ix.floor("1D")
        usd = (x.close * x.volume).rolling(24).sum()
        avg = usd.rolling(720).mean()
        r = dict(A=atr.shift(1).reindex(day).to_numpy(), calm=calm.shift(1, fill_value=False).reindex(day, fill_value=False).to_numpy(bool),
                 vr=(usd / avg).to_numpy(), liq=(avg > 2e6).to_numpy(), ok=np.arange(len(ix)) > first + 24 * 100)
        r["live"] = np.arange(len(ix)) <= ix.get_loc(d.index[-1])
        for k, n in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close")):
            r[k] = x[n].to_numpy()
        for n in (10, 20, 40):
            hi, lo = x.high.rolling(n * 24).max().shift(1).to_numpy(), x.low.rolling(n * 24).min().shift(1).to_numpy()
            up, dn = r["C"] > hi, r["C"] < lo
            r[f"s{n}"] = up.astype(int) - dn.astype(int)
        D[s] = r
    return ix, D


def signals(D, a, b, ch=20, calm=False, coins=None, longs=False):
    ev = []
    for s in coins or D:
        r = D[s]
        m = (r[f"s{ch}"] != 0) & (r["vr"] >= 2) & r["liq"] & r["ok"] & r["live"] & ~np.isnan(r["A"])
        if calm:
            m &= r["calm"]
        if longs:
            m &= r[f"s{ch}"] > 0
        for i in np.flatnonzero(m[a:b - 2]) + a:
            ev.append((i, -r["vr"][i], s, int(r[f"s{ch}"][i])))
    return sorted(ev)


def azar(ev, a, b, rng, D):
    """Mismas monedas y el mismo número de señales efectivas, en horas al azar del mismo periodo y con lado al azar."""
    out = []
    for i, _, s, _ in ev:
        for _ in range(20):
            k = int(rng.integers(a, b - 2))
            if D[s]["ok"][k] and D[s]["live"][k] and D[s]["liq"][k] and not np.isnan(D[s]["A"][k]):
                out.append((k, -rng.random(), s, 1 if rng.random() < .5 else -1))
                break
    return sorted(out)


def trade(r, i, side, x, wide, b):
    """Entra en la apertura de i+1. Devuelve (hora de entrada, hora de salida, precio de entrada, de salida, ATR)."""
    at, e = r["A"][i], r["O"][i + 1]
    d = x * at
    tr = 3 * at if wide else d
    stop = ext = e
    stop = e - side * d
    O, H, L = r["O"], r["H"], r["L"]
    for j in range(i + 1, b):
        if side > 0:
            if L[j] <= stop:
                return i + 1, j, e, min(O[j], stop), at
            if H[j] > ext:
                ext = H[j]
                stop = max(stop, ext - tr)
        else:
            if H[j] >= stop:
                return i + 1, j, e, max(O[j], stop), at
            if L[j] < ext:
                ext = L[j]
                stop = min(stop, ext + tr)
    return i + 1, b - 1, e, r["C"][b - 1], at


def fee(s, side, mode):
    if mode == "sin":
        return 0.0, 0.0, 0.0
    c = .001 if mode == "barato" or s in ("BTC", "ETH") else .0035
    return c + (.001 if side < 0 else 0), (.10 / 8760 if side < 0 else 0), (GAS if mode == "real" else 0)


def run(D, ev, a, b, x, wide, mode="real", cache=None):
    eq = np.full(b - a, CAP)
    op, T, cash = [], [], CAP
    for i, _, s, side in ev:
        for t in [t for t in op if t["j1"] <= i]:
            op.remove(t)
        if len(op) >= SLOTS or any(t["s"] == s for t in op):
            continue
        r = D[s]
        key = (s, i, side, x, wide, b)
        if cache is not None and key in cache:
            j0, j1, e, q, at = cache[key]
        else:
            j0, j1, e, q, at = trade(r, i, side, x, wide, b)
            if cache is not None:
                cache[key] = (j0, j1, e, q, at)
        usd = eq[i - a] / SLOTS
        if usd < 2:
            continue
        c, apr, g = fee(s, side, mode)
        path = side * usd * (r["C"][j0:j1] / e - 1) - usd * c - g - usd * apr * np.arange(1, j1 - j0 + 1)
        fin = side * usd * (q / e - 1) - usd * c * (1 + q / e) - 2 * g - usd * apr * (j1 - j0 + 1)
        eq[j0 - a:j1 - a] += path
        eq[j1 - a:] += fin
        t = dict(s=s, side=side, j0=j0, j1=j1, pnl=fin, pct=fin / usd, gross=side * (q / e - 1), R=side * (q - e) / (x * at))
        op.append(t)
        T.append(t)
    return eq, T


def stats(eq, T, ix, a):
    z = pd.Series(eq, index=ix[a:a + len(eq)])
    d = z.resample("1D").last()
    m = z.resample("ME").last()
    mr = m.pct_change().fillna(m.iloc[0] / CAP - 1)
    yrs = len(eq) / 8760
    dr = d.pct_change().dropna()
    p = np.array([t["pct"] for t in T]) if T else np.zeros(1)
    fin = max(z.iloc[-1], .01)
    lg = np.sort([t["pnl"] for t in T])[::-1]
    return dict(ret=fin / CAP - 1, cagr=(fin / CAP) ** (1 / yrs) - 1, dd=(z / z.cummax() - 1).min(), sh=dr.mean() / dr.std() * 365 ** .5 if dr.std() > 0 else 0,
                verde=(mr > 0).mean(), n=len(T), win=(p > 0).mean(), med=p.mean(), gross=np.mean([t["gross"] for t in T]) if T else 0,
                sin5=fin - CAP - lg[:5].sum(), best=p.max())


CAB = f"{'variante':34s} {'retorno':>8s} {'al año':>7s} {'caída':>7s} {'Sharpe':>6s} {'verdes':>6s} {'ops':>6s} {'acierto':>7s} {'media/op':>8s} {'sin costes':>10s} {'sin 5 mej.':>10s}"


def row(n, r):
    say(f"{n:34s} {r['ret']:+8.0%} {r['cagr']:+7.1%} {r['dd']:+7.0%} {r['sh']:6.2f} {r['verde']:6.0%} {r['n']:6d} {r['win']:7.0%} {r['med']:+8.2%} {r['gross']:+10.2%} {r['sin5']:+9.0f}$")


def main():
    syn = "--synthetic" in sys.argv
    raw = {}
    with ThreadPoolExecutor(5) as ex:
        fu = {s: ex.submit(load, s, syn) for s in (list(COINS)[:5] if syn else COINS)}
        for s, f in fu.items():
            try:
                raw[s] = f.result()
            except Exception as e:  # noqa: BLE001
                say(f"{s}: sin datos ({e})")
    ix, D = prep(raw)
    a, b = (24 * 110 if syn else int(ix.searchsorted(pd.Timestamp("2018-07-01", tz="UTC")))), len(ix)
    mid = (a + b) // 2
    say(f"# Cazador de explosiones — {'SINTÉTICOS' if syn else 'datos reales'}, {ix[a].date()} -> {ix[b - 1].date()}, {len(D)} monedas")
    say("Monedas: " + ", ".join(f"{s} ({raw[s].index[0].date()})" for s in D))
    ev = signals(D, a, b)
    say(f"Señales de ruptura con volumen: {len(ev)}")
    V = {f"stop {x} ATR, {'deja correr' if w else 'persigue pegado'}": dict(x=x, wide=w) for w in (True, False) for x in (.25, .5, 1, 2)}
    MAIN = "stop 0.5 ATR, deja correr"
    R = {}
    ca: dict = {}
    for lab, s0, s1 in (("TOTAL", a, b), ("1ª MITAD", a, mid), ("2ª MITAD", mid, b)):
        say(f"\n## {lab} ({ix[s0].date()} -> {ix[s1 - 1].date()}), costes reales\n{CAB}")
        e2 = signals(D, s0, s1)
        for n, v in V.items():
            eq, T = run(D, e2, s0, s1, **v, cache=ca)
            R[n, lab] = stats(eq, T, ix, s0)
            row(n, R[n, lab])
            if n == MAIN and lab == "TOTAL":
                E, TT = eq, T
        for n, kw, v in (("tras calma, 0.5 ATR, deja correr", dict(calm=True), V[MAIN]), ("tras calma, 1 ATR, deja correr", dict(calm=True), dict(x=1, wide=True)),
                         ("canal 10 días, 0.5 ATR", dict(ch=10), V[MAIN]), ("canal 40 días, 0.5 ATR", dict(ch=40), V[MAIN]),
                         ("solo largos, 0.5 ATR", dict(longs=True), V[MAIN]), ("solo BTC/ETH, 0.5 ATR", dict(coins=["BTC", "ETH"]), V[MAIN]),
                         ("solo BTC/ETH, 2 ATR", dict(coins=["BTC", "ETH"]), dict(x=2, wide=True))):
            eq, T = run(D, signals(D, s0, s1, **kw), s0, s1, **v, cache=ca)
            R[n, lab] = stats(eq, T, ix, s0)
            row(n, R[n, lab])

    say("\n## ¿Cuánto pesan los costes? TOTAL, mismo sistema (retorno al año / caída)")
    for n, v in V.items():
        c = []
        for m in ("sin", "barato", "real"):
            eq, T = run(D, ev, a, b, **v, mode=m, cache=ca)
            r = stats(eq, T, ix, a)
            c.append(f"{m} {r['cagr']:+7.1%} / {r['dd']:+5.0%}")
        say(f"{n:34s} " + "  ·  ".join(c))

    say("\n## ¿La señal acierta las explosiones? Veces que avanza 3 ATR a favor antes de tocar el stop, máx. 30 días")
    rng = np.random.default_rng(7)

    def hit(evs, x):
        ok = n = 0
        for i, _, s, sd in evs:
            r = D[s]
            e, at = r["O"][i + 1], r["A"][i]
            j1 = min(i + 1 + 720, b)
            fav = r["H"][i + 1:j1] >= e + 3 * at if sd > 0 else r["L"][i + 1:j1] <= e - 3 * at
            con = r["L"][i + 1:j1] <= e - x * at if sd > 0 else r["H"][i + 1:j1] >= e + x * at
            f = fav.argmax() if fav.any() else 10 ** 9
            k = con.argmax() if con.any() else 10 ** 9
            n += 1
            ok += f < k
        return ok / max(n, 1)
    rnd = azar(ev, a, b, rng, D)
    for x in (.25, .5, 1, 2):
        say(f"stop {x:<4} ATR: con señal {hit(ev, x):5.1%} · al azar {hit(rnd, x):5.1%} · en teoría, sin ventaja {x / (3 + x):5.1%}")

    say("\n## Control: entradas al azar con el mismo stop y salida (20 veces), retorno total con costes reales y media bruta por operación")
    for n in (MAIN, "stop 2 ATR, deja correr"):
        q, g = [], []
        base = [(t["j0"] - 1, 0, t["s"], t["side"]) for t in run(D, ev, a, b, **V[n], cache=ca)[1]]  # tantas entradas como hizo la señal
        for k in range(20):
            eq, T = run(D, azar(base, a, b, np.random.default_rng(100 + k), D), a, b, **V[n])
            r = stats(eq, T, ix, a)
            q.append(r["cagr"])
            g.append(r["gross"])
        say(f"{n:34s} señal {R[n, 'TOTAL']['cagr']:+.1%}/año, bruto {R[n, 'TOTAL']['gross']:+.2%} · azar: mediana {np.median(q):+.1%}/año, bruto {np.median(g):+.2%}; la señal gana a {np.mean(np.array(q) < R[n, 'TOTAL']['cagr']):.0%} de los azares")

    say(f"\n## Detalle de la variante principal ({MAIN})")
    z = pd.Series(E, index=ix[a:b]).resample("YE").last()
    say("Por año: " + ", ".join(f"{y.year} {p:+.0%}" for y, p in zip(z.index, z / z.shift(fill_value=CAP) - 1)))
    for sd, nm in ((1, "largos"), (-1, "cortos")):
        q = [t for t in TT if t["side"] == sd]
        say(f"{nm}: {len(q)} ops, acierto {np.mean([t['pct'] > 0 for t in q] or [0]):.0%}, media neta {np.mean([t['pct'] for t in q] or [0]):+.2%}, resultado {sum(t['pnl'] for t in q):+.0f} $")
    run_, w = 0, 0
    for t in TT:
        run_ = run_ + 1 if t["pnl"] <= 0 else 0
        w = max(w, run_)
    say(f"Racha más larga de pérdidas seguidas: {w}. Dura {np.median([t['j1'] - t['j0'] for t in TT]):.0f} h de mediana. Operaciones por semana: {len(TT) / ((b - a) / 168):.1f}")
    top = sorted(TT, key=lambda t: -t["pct"])[:8]
    say("Mejores: " + ", ".join(f"{t['s']} {'largo' if t['side'] > 0 else 'corto'} {ix[t['j0']].date()} {t['pct']:+.0%}" for t in top))

    say("\n## VEREDICTO con el criterio fijado antes")
    NB = {.25: [.5], .5: [.25, 1], 1: [.5, 2], 2: [1]}
    for n, v in V.items():
        t, p, q = (R[n, k] for k in ("TOTAL", "1ª MITAD", "2ª MITAD"))
        suf = n.split(", ")[1]
        nb = all(R[f"stop {k} ATR, {suf}", "TOTAL"]["ret"] > 0 for k in NB[v["x"]])
        if n == MAIN:
            nb &= R["canal 10 días, 0.5 ATR", "TOTAL"]["ret"] > 0 and R["canal 40 días, 0.5 ATR", "TOTAL"]["ret"] > 0
        ck = [("total", t["ret"] > 0), ("mitades", p["ret"] > 0 and q["ret"] > 0), ("caída", t["dd"] > -.4), ("verdes", t["verde"] >= .5), ("sin 5", t["sin5"] > 0), ("vecinos", nb)]
        say(f"{n:34s} " + " · ".join(f"{k} {'sí' if o else 'NO'}" for k, o in ck) + f" -> {'PASA' if all(o for _, o in ck) else 'no pasa'}")
    p = Path(__file__).resolve().parent.parent / "results"
    p.mkdir(exist_ok=True)
    (p / ("research_2027_01a_syn.txt" if syn else "research_2027_01a.txt")).write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
