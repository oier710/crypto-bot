"""Investigación dic-2026: ORO y EURO con el mismo sistema, sobre el dinero que hoy espera en USDC (pregunta de Oier, 27-dic).

Cripto: BTC/ETH 50/50 al 50 %, con el bot de hoy y con la versión simple (señal + stop 2 ATR). El oro o el euro usan una
parte w del capital que está parada (sin apalancar), solo en largo, con la misma señal y gestión simple. Mientras están
comprados se pierde el ~4 % anual que da el USDC en espera. Datos diarios de Yahoo (GC=F, EURUSD=X), 2005 -> hoy.
Costes: 0.30 % por lado y además un fijo por operación (gas) de 0, 0.25 y 1 $ sobre 125 $ de capital.
CRITERIO (fijado ANTES): añadirlo PASA si, con gas de 0.25 $, el Sharpe sube en el total y en ambas mitades, la caída no
empeora y los meses en verde (> 0.1 %) no bajan; y con w vecinas (25, 50 %) el signo es el mismo.
Además, cotización real ida y vuelta de PAXG en Ethereum (Uniswap V3) y gas actual. Solo lectura, sin claves.
Salida: results/research_2026_12p.txt
"""
from __future__ import annotations

import json
import sys
import traceback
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

CAP, IDLE, OUT = 125.0, .04, []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def stats(r):
    e = (1 + r).cumprod()
    m = e.resample("ME").last().pct_change().dropna()
    y = max((e.index[-1] - e.index[0]).days / 365.25, .1)
    return dict(cagr=e.iloc[-1] ** (1 / y) - 1, dd=float((e / e.cummax() - 1).min()), sh=float(r.mean() / r.std() * np.sqrt(365)),
                v=float((m > .001).mean()), r=float((m < -.001).mean()))


def asset(d, w, gas):
    """Retorno diario, sobre la cartera entera, de una posición de w en el activo (señal + stop 2 ATR, solo largo)."""
    a12.PT, a12.F = (), 1.0
    e, tr = a12.simulate(d, .003, 0.0, False)
    r = e.pct_change().fillna(0)
    on = (r != 0).astype(float)
    g = pd.Series(0.0, index=d.index)
    for t, *_ in tr:
        g[t] += 2 * gas / CAP
    return w * (r - on * IDLE / 252) - g, tr


def quotes():
    from web3 import Web3
    w3 = Web3(Web3.HTTPProvider("https://ethereum-rpc.publicnode.com", request_kwargs={"timeout": 30}))
    G, U, E = "0x45804880De22913dAFE09f4980848ECE6EcbAf78", "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48", "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2"
    q = w3.eth.contract(address="0x61fFE014bA17989E743c5F6cB21bF9697530B21e", abi=json.loads(
        '[{"name":"quoteExactInput","type":"function","stateMutability":"nonpayable","inputs":[{"name":"path","type":"bytes"},{"name":"amountIn","type":"uint256"}],'
        '"outputs":[{"name":"o","type":"uint256"},{"name":"a","type":"uint160[]"},{"name":"b","type":"uint32[]"},{"name":"g","type":"uint256"}]}]'))

    def path(h):
        o = bytes.fromhex(h[0][2:])
        for f, t in zip(h[1::2], h[2::2]):
            o += f.to_bytes(3, "big") + bytes.fromhex(t[2:])
        return o
    gp = w3.eth.gas_price / 1e9
    eth = q.functions.quoteExactInput(path([E, 500, U]), 10 ** 18).call()[0] / 1e6
    say(f"\n## PAXG en Ethereum ahora (bloque {w3.eth.block_number}): gas {gp:.3f} gwei, ETH {eth:,.0f} $")
    routes = [[U, f, G] for f in (100, 500, 3000, 10000)] + [[U, 500, E, f, G] for f in (500, 3000, 10000)]
    for usd in (30, 100, 1000):
        best = None
        for h in routes:
            try:
                o = q.functions.quoteExactInput(path(h), int(usd * 1e6)).call()
                bk = q.functions.quoteExactInput(path(h[::-1]), o[0]).call()
            except Exception:  # noqa: BLE001 - ruta sin pool
                continue
            c = 1 - bk[0] / 1e6 / usd
            gas = (o[3] + bk[3] + 2 * 100_000) * gp * 1e-9 * eth
            if best is None or c < best[0]:
                best = (c, gas, [x if isinstance(x, int) else {G: "PAXG", U: "USDC", E: "WETH"}[x] for x in h], usd / (o[0] / 1e18))
        say(f"{usd:>5d} $: " + (f"ida y vuelta {best[0]:.2%} + gas ~{best[1]:.2f} $ · ruta {best[2]} · precio pagado {best[3]:,.0f} $/onza" if best else "sin ruta"))


def main():
    syn = "--synthetic" in sys.argv
    a12.START = "2005-01-01"
    H = {s: m12.load(s, syn, j.START) for s in ("BTC", "ETH")}
    a = max([H[s].index[0] + pd.Timedelta(days=90) for s in H] + ([] if syn else [j.START]))
    b = min(H[s].index[-1] for s in H) + pd.Timedelta(hours=1)
    say(f"# Oro y euro con el mismo sistema — {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}")
    cr = {}
    for n, kw in (("bot de hoy", {}), ("versión simple", dict(PT=()))):
        x = n12.sysm(H, a, b, **kw)[0].resample("1D").last().ffill().pct_change().fillna(0)
        x.index = x.index.tz_localize(None)
        cr[n] = x
    AS = {}
    for t, n in (("GC=F", "oro"), ("EURUSD=X", "euro")):
        AS[n] = m12.load("ETH", True, j.START).resample("1D").last().tz_localize(None) if syn else a12.load(t)
    say("\n## Cada uno solo, 100 % del capital, solo largo (señal + stop), coste 0.30 %")
    for n, d in AS.items():
        r, tr = asset(d, 1.0, 0.0)
        for lab, k in (("todo", r.index >= r.index[0]), ("desde 2018", r.index >= "2018-07-01")):
            s = stats(r[k])
            ops = sum(1 for t, *_ in tr if t >= r[k].index[0])
            say(f"{n:5s} {lab:11s} {s['cagr']:+6.1%} al año · caída {s['dd']:+.0%} · Sharpe {s['sh']:.2f} · verdes {s['v']:.0%} rojos {s['r']:.0%} · {ops / max((r[k].index[-1] - r[k].index[0]).days / 365.25, .1):.1f} operaciones al año")
    for c, x in cr.items():
        say(f"\n## {c} + activo sobre el dinero parado (desde {x.index[0].date()})\n{'':30s} {'al año':>7s} {'caída':>6s} {'Sharpe':>6s} {'verdes':>6s} {'rojos':>6s} | Sharpe mitades")
        h = x.index[len(x) // 2]
        f = lambda r: (stats(r), stats(r[r.index < h])["sh"], stats(r[r.index >= h])["sh"])  # noqa: B023, E731
        ref = f(x)
        pr = lambda n, q: say(f"{n:30s} {q[0]['cagr']:+7.1%} {q[0]['dd']:+6.0%} {q[0]['sh']:6.2f} {q[0]['v']:6.0%} {q[0]['r']:6.0%} | {q[1]:.2f} / {q[2]:.2f}")  # noqa: E731
        pr("solo BTC/ETH", ref)
        for n, d in AS.items():
            ok = []
            for w in (.25, .5):
                for gas in (0.0, .25, 1.0):
                    r = asset(d, w, gas)[0].reindex(x.index).fillna(0) + x
                    q = f(r)
                    pr(f"+ {n} {w:.0%}, gas {gas:.2f} $", q)
                    if gas == .25:
                        ok.append(q[0]["sh"] > ref[0]["sh"] and q[1] > ref[1] and q[2] > ref[2] and q[0]["dd"] >= ref[0]["dd"] and q[0]["v"] >= ref[0]["v"])
            say(f"-> {n}: {'PASA' if all(ok) else 'no pasa'} {ok}")
    if not syn:
        try:
            quotes()
        except Exception:  # noqa: BLE001 - la cotización no invalida el estudio
            say("COTIZACIÓN FALLIDA: " + traceback.format_exc()[-400:])
        (base.RESULTS / "research_2026_12p.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
