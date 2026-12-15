"""Investigación dic-2026 (4ª parte): DAR LIQUIDEZ EN UNISWAP SOLO EN MERCADO LATERAL

Idea (propuesta a Oier el 2026-12-15, aprobada): el bot gana en tendencia y está parado en lateral; justo en lateral
es cuando a quien da liquidez concentrada en Uniswap le va mejor (el precio va y viene dentro del rango y cobra
comisión en cada vaivén). Cuando la señal diaria de ETH es 0 (ADX <= 20), la parte de ETH, en vez de esperar en
Dolomite al ~5 %, da liquidez en el pool ETH/USDC 0.05 % de Arbitrum en un rango estrecho; al volver la tendencia
(o si el precio sale del rango) se retira.

Comisiones EXACTAS de la cadena: el pool acumula feeGrowthGlobal0X128 / 1X128 = comisiones por unidad de liquidez
dentro de rango. Se lee su valor cada día a las 00:00 UTC (eth_call en el bloque de ese momento) y la diferencia
diaria x la liquidez de nuestra posición = lo que habríamos cobrado ese día si estuvimos en rango todo el día
(se reparte por horas y solo cuentan las horas en rango).

Diseño (fijado ANTES de ver resultados):
  Precio horario: ETH-USD de Coinbase. Régimen: señal diaria de producción (EMA 20/60 + ADX > 20) de ETH, del cierre
  anterior. Rango centrado en el precio de entrada: ±R, con R = 10 % (principal), 5 % y 20 % (sensibilidad).
  Entrada: primera hora de un día lateral (si no está ya dentro). Salida: el precio sale del rango (se retira y se
  espera al día siguiente) o termina el lateral. Al retirar, lo que quede en ETH se vende a USDC.
  Costes: cambio de la mitad al entrar y de lo que quede en ETH al salir, 0.05 % de comisión + 0.05 % de
  deslizamiento; gas 0.10 $ por entrada y por salida (sobre 1.000 $ de parte).
  Alternativa (lo de hoy): ese mismo dinero en Dolomite al 5 %/año solo los días laterales.
  También "liquidez siempre" (sin mirar el régimen) como contraste.
Criterio (fijado antes): con R = 10 %, la liquidez en lateral gana a Dolomite en el total, en ambas mitades y en
>= 2 de 3 tercios, y su peor caída (contando solo el tiempo en lateral) no pasa de -10 %.
Salida: results/research_2026_12d.txt y .csv (+ caché results/research_2026_12d_fees.csv)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import requests

import research_2026_10 as base  # noqa: E402
from bot.strategies import trend_ema  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
FEES_FILE = OUT / "research_2026_12d_fees.csv"
RPCS = ["https://arb1.arbitrum.io/rpc", "https://arbitrum.gateway.tenderly.co", "https://arbitrum-one.public.blastapi.io",
        "https://arbitrum.drpc.org", "https://1rpc.io/arb", "https://rpc.ankr.com/arbitrum",
        "https://arbitrum.blockpi.network/v1/rpc/public", "https://arb-pokt.nodies.app",
        "https://arbitrum-one-rpc.publicnode.com", "https://arbitrum.llamarpc.com", "https://arbitrum.meowrpc.com"]
FACTORY = "0x1F98431c8aD98523631AE4a59f267346ea31F984"
WETH = "0x82aF49447D8a07e3bd95BD0d56f35241523fBab1"
USDC = "0xaf88d065e77c8cC2239327C5EDb3A432268e5831"
SEL = dict(fg0="0xf3058399", fg1="0x46141319", token0="0x0dfe1681", token1="0xd21220a7", fee="0xddca3f43",
           liquidity="0x1a686502")
CAP, SWAP, GAS, DOLO_APR = 1000.0, 0.0010, 0.10, 0.05
RANGES = (0.10, 0.05, 0.20)
Q128 = 2 ** 128
lines: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    lines.append(s)


def rpc(url, calls):
    body = [{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]
    for k in range(6):
        r = requests.post(url, json=body, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(3 * (k + 1))
    r.raise_for_status()
    out = {x["id"]: x for x in r.json()}
    return [out[i].get("result") for i in range(len(calls))]


def eth_call(to, data, block):
    return ("eth_call", [{"to": to, "data": data}, hex(block) if isinstance(block, int) else block])


def block_at(ts: int) -> int | None:
    for k in range(4):
        try:
            r = requests.get(f"https://coins.llama.fi/block/arbitrum/{ts}", timeout=30)
            r.raise_for_status()
            return int(r.json()["height"])
        except Exception:  # noqa: BLE001
            time.sleep(2 * (k + 1))
    return None


def pick_rpc(pool: str, old_block: int):
    for u in RPCS:
        try:
            res = rpc(u, [eth_call(pool, SEL["fg0"], old_block)])
            if res[0] and res[0] != "0x":
                say(f"RPC con historial: {u}")
                return u
            say(f"  {u}: sin historial ({str(res[0])[:60]})")
        except Exception as e:  # noqa: BLE001
            say(f"  {u}: {str(e)[:80]}")
    return None


def fee_growth(days: pd.DatetimeIndex) -> pd.DataFrame:
    cache = pd.read_csv(FEES_FILE, parse_dates=["day"]) if FEES_FILE.exists() else pd.DataFrame()
    have = set(cache["day"].dt.tz_localize(None).dt.normalize()) if len(cache) else set()
    url0 = RPCS[0]
    pool_raw = rpc(url0, [eth_call(FACTORY, "0x1698ee82" + WETH[2:].lower().rjust(64, "0") +
                                   USDC[2:].lower().rjust(64, "0") + hex(500)[2:].rjust(64, "0"), "latest")])[0]
    pool = "0x" + pool_raw[-40:]
    t0, t1, fee = rpc(url0, [eth_call(pool, SEL["token0"], "latest"), eth_call(pool, SEL["token1"], "latest"),
                             eth_call(pool, SEL["fee"], "latest")])
    say(f"Pool ETH/USDC 0.05 %: {pool} · token0 {('0x' + t0[-40:]).lower() == WETH.lower() and 'WETH' or t0} · "
        f"token1 {('0x' + t1[-40:]).lower() == USDC.lower() and 'USDC' or t1} · fee {int(fee, 16)}")
    if ("0x" + t0[-40:]).lower() != WETH.lower():
        raise RuntimeError("token0 no es WETH: revisar")
    todo = [d for d in days if d.tz_localize(None) not in have]
    url = None
    rows = []
    for n, d in enumerate(todo, 1):
        b = block_at(int(d.timestamp()))
        if b is None:
            continue
        if url is None:
            url = pick_rpc(pool, b)
            if url is None:
                raise RuntimeError("Ninguna RPC pública da el historial antiguo")
        try:
            g0, g1, liq = rpc(url, [eth_call(pool, SEL["fg0"], b), eth_call(pool, SEL["fg1"], b),
                                    eth_call(pool, SEL["liquidity"], b)])
            rows.append(dict(day=d.tz_localize(None), block=b, fg0=str(int(g0, 16)), fg1=str(int(g1, 16)),
                             liq=str(int(liq, 16))))
        except Exception as e:  # noqa: BLE001
            fails = locals().get("fails", 0) + 1
            if fails <= 5:
                say(f"  fallo {d.date()}: {str(e)[:80]}")
        time.sleep(0.6)
        if n % 100 == 0:
            say(f"  ... {n}/{len(todo)} días leídos")
            _save(cache, rows)
    return _save(cache, rows)


def _save(cache, rows):
    df = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True) if rows else cache.copy()
    if len(df):
        df["day"] = pd.to_datetime(df["day"])
        df = df.drop_duplicates("day").sort_values("day")
        OUT.mkdir(exist_ok=True)
        df.to_csv(FEES_FILE, index=False)
    return df


def daily_fee_per_L(fg: pd.DataFrame) -> pd.DataFrame:
    """Comisiones por unidad de liquidez (raw) de cada día: (token0 raw, token1 raw)."""
    g0 = [int(x) for x in fg.fg0.astype(str)]
    g1 = [int(x) for x in fg.fg1.astype(str)]
    out = []
    for i in range(len(fg) - 1):
        a, b = pd.Timestamp(fg.day.iloc[i]), pd.Timestamp(fg.day.iloc[i + 1])
        n = max((b - a).days, 1)
        d0 = ((g0[i + 1] - g0[i]) % 2 ** 256) / Q128 / n
        d1 = ((g1[i + 1] - g1[i]) % 2 ** 256) / Q128 / n
        for k in range(n):                      # si faltan días, el total se reparte a partes iguales
            out.append(dict(day=(a + pd.Timedelta(days=k)).tz_localize("UTC"), f0=d0, f1=d1))
    return pd.DataFrame(out).set_index("day")


def L_for(V, P, pa, pb):
    sp, sa, sb = np.sqrt(P * 1e-12), np.sqrt(pa * 1e-12), np.sqrt(pb * 1e-12)
    return V / ((1 / sp - 1 / sb) / 1e18 * P + (sp - sa) / 1e6)


def lp_amounts(L, P, pa, pb):
    """(ETH, USDC) humanos de la posición a precio P."""
    sp = np.sqrt(min(max(P, pa), pb) * 1e-12)
    sa, sb = np.sqrt(pa * 1e-12), np.sqrt(pb * 1e-12)
    return L * (1 / sp - 1 / sb) / 1e18, L * (sp - sa) / 1e6


def simulate(h: pd.DataFrame, lat: pd.Series, fees: pd.DataFrame, R: float | None, always: bool = False):
    """Devuelve (equity de la estrategia, equity de Dolomite) contando solo las horas en lateral (o todas si always)."""
    px = h["close"]
    cash, L, pa, pb = CAP, 0.0, 0.0, 0.0
    base_eq = CAP
    e_s, e_b, idx = [], [], []
    hr = DOLO_APR / (365 * 24)
    exited_day = None
    stats = dict(entradas=0, salidas_rango=0, horas_lp=0, horas_rango=0, comisiones=0.0, costes=0.0)

    def close(P):
        nonlocal cash, L
        e, u = lp_amounts(L, P, pa, pb)
        c = e * P * SWAP + GAS
        cash = e * P + u - c
        stats["costes"] += c
        L = 0.0

    for t, P in px.items():
        day = t.normalize()
        active = always or bool(lat.get(day, False))
        if not active:
            if L:
                close(P)
            continue
        if L == 0 and t.hour == 0 and exited_day != day and R is not None:
            pa, pb = P * (1 - R), P * (1 + R)
            c = cash * 0.5 * SWAP + GAS
            cash -= c
            stats["costes"] += c
            L = L_for(cash, P, pa, pb)
            cash = 0.0
            stats["entradas"] += 1
        if L:
            stats["horas_lp"] += 1
            if pa <= P <= pb:
                stats["horas_rango"] += 1
                if day in fees.index:
                    f = fees.loc[day]
                    fee = L * (f.f0 / 1e18 * P + f.f1 / 1e6) / 24
                    cash += fee
                    stats["comisiones"] += fee
            else:
                close(P)
                exited_day = day
                stats["salidas_rango"] += 1
        else:
            cash *= 1 + hr
        base_eq *= 1 + hr
        e, u = lp_amounts(L, P, pa, pb) if L else (0.0, 0.0)
        e_s.append(cash + e * P + u)
        e_b.append(base_eq)
        idx.append(t)
    return pd.Series(e_s, index=idx), pd.Series(e_b, index=idx), stats


def m(eq: pd.Series) -> dict:
    if len(eq) < 2:
        return dict(ret=0.0, dd=0.0)
    return dict(ret=float(eq.iloc[-1] / eq.iloc[0] - 1), dd=float((eq / eq.cummax() - 1).min()))


def main():
    say("# Investigación dic-2026 (4ª parte) — liquidez en Uniswap solo en mercado lateral")
    h = base.load_hourly("ETH", False)
    d = base.daily_from_hourly(h)
    sig = trend_ema.signals(d, fast=20, slow=60, adx_n=14, adx_min=20, allow_short=True).shift(1)
    lat = (sig == 0)
    start = h.index[0] + pd.Timedelta(days=90)
    h = h[h.index >= start]
    days = pd.date_range(start.normalize(), h.index[-1].normalize() + pd.Timedelta(days=1), freq="1D")
    fg = fee_growth(days)
    fees = daily_fee_per_L(fg)
    say(f"Días con datos de comisiones: {len(fees)} ({fees.index.min().date()} -> {fees.index.max().date()})")
    h = h[(h.index >= fees.index.min()) & (h.index < fees.index.max() + pd.Timedelta(days=1))]
    lat = lat[(lat.index >= fees.index.min())]
    say(f"Días laterales de ETH (señal 0): {int(lat.sum())} de {len(lat)} ({lat.mean():.0%})")
    # comisión implícita en rango para una posición de ±10 % (referencia)
    P0 = float(h.close.iloc[0])
    L10 = L_for(1.0, P0, P0 * 0.9, P0 * 1.1)
    apr = (L10 * (fees.f0 / 1e18 * P0 + fees.f1 / 1e6)).mean() * 365
    say(f"Referencia: rendimiento anual en comisiones de una posición ±10 % siempre en rango ≈ {apr:.0%}")

    mid = h.index[0] + (h.index[-1] - h.index[0]) / 2
    th = [h.index[0] + (h.index[-1] - h.index[0]) * k / 3 for k in range(4)]
    per = [("completo", h.index[0], h.index[-1] + pd.Timedelta(hours=1)), ("1ª mitad", h.index[0], mid),
           ("2ª mitad", mid, h.index[-1] + pd.Timedelta(hours=1)), ("1er tercio", th[0], th[1]),
           ("2º tercio", th[1], th[2]), ("3er tercio", th[2], th[3] + pd.Timedelta(hours=1))]
    rows, verdict = [], None
    for always in (False, True):
        for R in RANGES:
            name = f"{'siempre' if always else 'en lateral'} ±{R:.0%}"
            say(f"\n## Liquidez {name}")
            say(f"{'periodo':11s} {'liquidez':>9s} {'Dolomite':>9s} {'diferencia':>10s} {'caída liq.':>10s}")
            res = {}
            for pn, a, b in per:
                hh = h[(h.index >= a) & (h.index < b)]
                es, eb, st = simulate(hh, lat, fees, R, always)
                ms, mb = m(es), m(eb)
                res[pn] = (ms, mb)
                rows.append(dict(variante=name, periodo=pn, ret_liq=ms["ret"], ret_dolo=mb["ret"], dd_liq=ms["dd"], **st))
                say(f"{pn:11s} {ms['ret']:+9.2%} {mb['ret']:+9.2%} {ms['ret'] - mb['ret']:+10.2%} {ms['dd']:+10.2%}")
                if pn == "completo":
                    full = st
            say(f"  entradas {full['entradas']} · salidas por rango {full['salidas_rango']} · horas en liquidez "
                f"{full['horas_lp']} (en rango {full['horas_rango']}) · comisiones cobradas {full['comisiones']:.2f} $ · "
                f"costes {full['costes']:.2f} $ (sobre {CAP:.0f} $)")
            if not always and R == 0.10:
                def ex(p):
                    return res[p][0]["ret"] - res[p][1]["ret"]
                verdict = (ex("completo") > 0 and ex("1ª mitad") > 0 and ex("2ª mitad") > 0
                           and sum(ex(p) > 0 for p in ("1er tercio", "2º tercio", "3er tercio")) >= 2
                           and res["completo"][0]["dd"] > -0.10)
    say(f"\nVEREDICTO (en lateral ±10 %): {'PASA' if verdict else 'NO PASA'}")
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "research_2026_12d.csv", index=False)


if __name__ == "__main__":
    try:
        main()
    finally:
        OUT.mkdir(exist_ok=True)
        (OUT / "research_2026_12d.txt").write_text("\n".join(lines) + "\n")
