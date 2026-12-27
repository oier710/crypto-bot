"""Viabilidad de ORO AUTOMÁTICO en Uniswap (Oier, 2026-12-27: "todo automático, Uniswap sí o sí"). Solo lectura, sin claves.

 1 ¿Dónde hay PAXG con liquidez? (Dexscreener, todas las redes)
 2 Puente USDC Arbitrum <-> Ethereum para 15/30/60 $ y ETH para gas (cotización de Across)
 3 Gas de Ethereum en los últimos 60 días (200 bloques repartidos): cuánto cuesta un swap normal y en los peores momentos
 4 Reglas automáticas: parte fija del 25 % en oro y se compra/vende solo al salirse de una banda (2.5 / 5 / 10 puntos), con
   el coste medido; sobre la versión simple y el bot de hoy, jul-2018 -> hoy (GC=F). Descriptivo: la decisión de mantener
   oro viene de 12q; aquí se elige la banda por menos operaciones, no por retorno.
Salida: results/research_2026_12r.txt
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import requests

import research_2026_10 as base  # noqa: E402
import research_2026_12a as a12  # noqa: E402
import research_2026_12j as j  # noqa: E402
import research_2026_12m as m12  # noqa: E402
import research_2026_12n as n12  # noqa: E402
import research_2026_12p as p12  # noqa: E402

OUT: list[str] = []
UA_ = "0xaf88d065e77c8cC2239327C5EDb3A432268e5831"   # USDC Arbitrum
UE_ = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48"   # USDC Ethereum
WA_, WE_ = "0x82aF49447D8a07e3bd95BD0d56f35241523fBab1", "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2"


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def where():
    say("\n## 1. PAXG por red (Dexscreener)")
    seen = {}
    for q in ("PAXG", "PAXG USDC", "PAXG WETH", "PAXG arbitrum"):
        for p in requests.get("https://api.dexscreener.com/latest/dex/search", params={"q": q}, timeout=30).json().get("pairs") or []:
            if "PAXG" in (p["baseToken"]["symbol"] + p["quoteToken"]["symbol"]).upper():
                seen[(p["chainId"], p["pairAddress"])] = p
    for p in sorted(seen.values(), key=lambda p: -((p.get("liquidity") or {}).get("usd") or 0))[:18]:
        say(f"{p['chainId']:10s} {p['dexId']:14s} {p['baseToken']['symbol']}/{p['quoteToken']['symbol']:8s} liquidez {(p.get('liquidity') or {}).get('usd') or 0:>14,.0f} $ · volumen 24 h {(p.get('volume') or {}).get('h24') or 0:>12,.0f} $ · {p.get('priceUsd')} $ · {p['baseToken']['address']}")


def bridge():
    say("\n## 2. Puente (Across, cotización actual)")
    for name, ti, to, o, d, amts, dec, unit in (("USDC Arbitrum -> Ethereum", UA_, UE_, 42161, 1, (15, 30, 60), 6, "$"), ("USDC Ethereum -> Arbitrum", UE_, UA_, 1, 42161, (15, 30, 60), 6, "$"),
                                                ("ETH Arbitrum -> Ethereum", WA_, WE_, 42161, 1, (.002, .005), 18, "ETH")):
        for x in amts:
            r = requests.get("https://app.across.to/api/suggested-fees", timeout=30, params=dict(inputToken=ti, outputToken=to, originChainId=o, destinationChainId=d, amount=int(x * 10 ** dec)))
            if r.status_code != 200:
                say(f"{name} {x} {unit}: {r.status_code} {r.text[:160]}")
                continue
            k = r.json()
            fee = int(k["totalRelayFee"]["total"]) / 10 ** dec
            say(f"{name} {x} {unit}: comisión {fee:.6f} {unit} ({fee / x:.2%}) · llega en ~{k.get('estimatedFillTimeSec')} s · mínimo {int((k.get('limits') or {}).get('minDeposit', 0)) / 10 ** dec} {unit}")


def gas():
    from web3 import Web3
    w3 = Web3(Web3.HTTPProvider("https://ethereum-rpc.publicnode.com", request_kwargs={"timeout": 30}))
    n = w3.eth.block_number
    f = []
    for b in np.linspace(n - 60 * 7200, n, 200).astype(int):
        try:
            f.append(w3.eth.get_block(int(b))["baseFeePerGas"] / 1e9)
        except Exception:  # noqa: BLE001 - un bloque que falla no importa
            pass
    px = float(requests.get("https://api.coinbase.com/v2/prices/ETH-USD/spot", timeout=20).json()["data"]["amount"])
    c = lambda g: 200_000 * (g + .05) * 1e-9 * px  # noqa: E731
    say(f"\n## 3. Gas de Ethereum, 60 días ({len(f)} bloques): un swap (~200k de gas), con ETH a {px:,.0f} $")
    say(" · ".join(f"{n}: {np.quantile(f, q):.2f} gwei = {c(np.quantile(f, q)):.2f} $" for n, q in (("mediana", .5), ("percentil 90", .9), ("percentil 99", .99), ("máximo", 1))))


def rules(syn):
    a12.START = "2005-01-01"
    H = {s: m12.load(s, syn, j.START) for s in ("BTC", "ETH")}
    a = max([H[s].index[0] + pd.Timedelta(days=90) for s in H] + ([] if syn else [j.START]))
    b = min(H[s].index[-1] for s in H) + pd.Timedelta(hours=1)
    d = m12.load("ETH", True, j.START).resample("1D").last().tz_localize(None) if syn else a12.load("GC=F")
    for c, kw in (("versión simple", dict(PT=())), ("bot de hoy", {})):
        x = n12.sysm(H, a, b, **kw)[0].resample("1D").last().ffill().pct_change().fillna(0)
        x.index = x.index.tz_localize(None)
        g = d.close.reindex(x.index, method="ffill").pct_change().fillna(0)
        s = p12.stats(x)
        say(f"\n## 4. Reglas automáticas: {c} (desde {x.index[0].date()}, 125 $)\n{'solo BTC/ETH':34s} {s['cagr']:+6.1%} al año · caída {s['dd']:+.0%} · Sharpe {s['sh']:.2f} · verdes {s['v']:.0%}")
        for lab, band, fix in (("banda 2.5 puntos", .025, .30), ("banda 5 puntos", .05, .30), ("banda 10 puntos", .10, .30), ("banda 5 puntos, 1 $ por ajuste", .05, 1.0), ("banda 5 puntos, 3 $ por ajuste", .05, 3.0), ("comprar y no tocar", 9, .30)):
            T, G, n, out = 125.0, 0.0, 0, []
            for i, (rx, rg) in enumerate(zip(x.values, g.values)):
                T0, dG = T, G * rg
                T += T0 * rx + dG - G * p12.IDLE / 365
                G += dG
                if i == 0 or abs(G / T - .25) > band:
                    m = abs(.25 * T - G)
                    T -= m * .0015 + fix
                    G, n = .25 * T, n + 1
                out.append(T)
            e = pd.Series(out, index=x.index)
            s = p12.stats(e.pct_change().fillna(0))
            say(f"{'+ 25 % oro, ' + lab:42s} {s['cagr']:+6.1%} al año · caída {s['dd']:+.0%} · Sharpe {s['sh']:.2f} · verdes {s['v']:.0%} · {n / ((x.index[-1] - x.index[0]).days / 365.25):.1f} ajustes al año")


def main():
    syn = "--synthetic" in sys.argv
    say("# Oro automático en Uniswap: viabilidad")
    for f in (([] if syn else [where, bridge, gas]) + [lambda: rules(syn)]):
        try:
            f()
        except Exception:  # noqa: BLE001 - un bloque que falla no invalida los demás
            say("BLOQUE FALLIDO: " + traceback.format_exc()[-400:])
    if not syn:
        (base.RESULTS / "research_2026_12r.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
