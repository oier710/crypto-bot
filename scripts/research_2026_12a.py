"""Investigación dic-2026 (1ª parte): ¿el sistema del bot funciona en ACCIONES e ÍNDICES vía perpetuos?

Contexto (2026-12-15): proyecto aparte para el hermano de Oier, residente en España, con su dinero y su control.
Desde España hay acceso legítimo (sin restricción por residencia) a perpetuos de acciones/índices 24/7 en Hyperliquid
(HIP-3, p. ej. trade.xyz: Nasdaq-100, S&P 500, NVDA, TSLA...) y a acciones tokenizadas (xStocks, Robinhood Stock Tokens).
Pregunta de Oier: "acciones tokenizadas, donde es más fácil predecir los patrones".

Qué se prueba (fijado ANTES de ver resultados):
  El sistema de producción (señal diaria EMA 20/60 + ADX > 20, stop 2 ATR, parciales a +1.5/+3 ATR con stop a entrada,
  reentrada tras corrección >= 1 ATR, stop que persigue 3 ATR desde la parcial 1, 75 % del capital por posición)
  sobre velas DIARIAS de Yahoo (2010 -> hoy, ajustadas por dividendos) en:
    SPY, QQQ (Nasdaq-100), NVDA, TSLA, AAPL, MSFT, AMZN, GOOGL, META, GLD (oro).
  Variantes: sistema largo y corto · sistema solo largo · comprar y mantener 100 % · comprar y mantener 75 %.
  Costes de perpetuo: 0.10 %/lado (comisión ~0.05-0.09 % + deslizamiento) y financiación 6 %/año pagada por los
  largos (los cortos no cobran nada: conservador). Sensibilidad: costes altos 0.20 %/lado y 10 %/año.
  Simplificaciones: stops, parciales y reentradas se comprueban una vez al día al cierre (el bot real lo haría cada
  15 min); los perpetuos no pagan dividendos (se usa el precio ajustado igualmente: favorece un poco al sistema).

Criterio para considerarlo en el diseño (fijado antes):
  En un activo o en la cartera, el sistema "PASA" si su Sharpe supera al de comprar y mantener en el periodo
  completo, en ambas mitades y en >= 2 de 3 tercios, y su caída máxima es menor.
Se informa además un cálculo aproximado DESPUÉS DE IMPUESTOS (España, base del ahorro ~23 % medio):
  sistema = paga cada año el 23 % del beneficio del año (las pérdidas se compensan con el año siguiente);
  comprar y mantener en un fondo indexado = paga el 23 % de la ganancia solo al final (traspasos sin tributar).
Salida: results/research_2026_12a.txt y .csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import requests

from bot.indicators import atr  # noqa: E402
from bot.strategies import trend_ema  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
TICKERS = ["SPY", "QQQ", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "GLD"]
START = "2010-01-01"
FAST, SLOW, N, ADX_MIN = 20, 60, 14, 20
F = 0.75
STOP_ATR, PT, PB_ATR, RESTOP_K, TRAIL_K = 2.0, (1.5, 3.0), 1.0, 1.5, 3.0
TAX = 0.23
COSTS = {"base": (0.0010, 0.06), "altos": (0.0020, 0.10)}
UA = {"User-Agent": "Mozilla/5.0"}
lines: list[str] = []


def say(s: str = "") -> None:
    print(s)
    lines.append(s)


def load(ticker: str) -> pd.DataFrame:
    last = None
    for host in ("query1", "query2"):
        for _ in range(3):
            try:
                r = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{ticker}",
                                 params={"period1": int(pd.Timestamp(START).timestamp()), "period2": int(time.time()),
                                         "interval": "1d", "events": "div,splits"},
                                 headers=UA, timeout=60)
                r.raise_for_status()
                j = r.json()["chart"]["result"][0]
                q = j["indicators"]["quote"][0]
                adj = j["indicators"]["adjclose"][0]["adjclose"]
                df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                                   "adj": adj}, index=pd.to_datetime(j["timestamp"], unit="s").normalize())
                df = df.dropna()
                if len(df) < 1000:
                    raise RuntimeError(f"solo {len(df)} velas (¿no diarias?)")
                df = df[~df.index.duplicated(keep="last")]
                k = df["adj"] / df["close"]
                for c in ("open", "high", "low", "close"):
                    df[c] = df[c] * k
                return df[df.index >= START][["open", "high", "low", "close"]]
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(3)
    raise RuntimeError(f"{ticker}: {last}")


def simulate(d: pd.DataFrame, cost: float, fund: float, allow_short: bool) -> tuple[pd.Series, list]:
    sig_d = trend_ema.signals(d, fast=FAST, slow=SLOW, adx_n=N, adx_min=ADX_MIN, allow_short=allow_short).shift(1)
    day_atr = atr(d, N).shift(1)
    cash, side, qty, full, entry, stop, atr_e, ext, ref, pb, pt_done = 1.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    stopped_day, trades, rt = None, [], 0.0
    eq = np.empty(len(d))
    opens, closes = d["open"].values, d["close"].values
    daily_fund = fund / 252

    def mtm(px):
        return cash + side * qty * px if side else cash

    for i, day in enumerate(d.index):
        a = day_atr.iloc[i]
        sg = sig_d.iloc[i]
        o, px = opens[i], closes[i]
        if not np.isnan(sg):
            sg = int(sg)
            if side and sg != side:                              # cierre por señal (a la apertura)
                c = qty * o * cost
                cash += side * qty * o - c if side == 1 else -qty * o - c
                rt += side * qty * (o - entry) - c
                trades.append((day, "señal", rt))
                side, qty, full, pt_done, rt = 0, 0.0, 0.0, 0, 0.0
            if sg != 0 and side == 0 and stopped_day != day and not np.isnan(a) and a > 0:
                usd = mtm(o) * F
                c = usd * cost
                q = usd / o
                cash += (-usd if sg == 1 else usd) - c
                side, qty, full, entry, atr_e, ext, ref, pb, pt_done, rt = sg, q, q, o, a, o, o, 0.0, 0, -c
                stop = o - side * STOP_ATR * a
        if side == 1:                                             # financiación del perpetuo (largos pagan)
            c = qty * px * daily_fund
            cash -= c
            rt -= c
        if side:
            new_ext = side * (px - ext) > 0
            partial_out = qty < full * 0.99
            if partial_out and not new_ext:
                pb = max(pb, side * (ext - px) / atr_e)
            ext = max(ext, px) if side == 1 else min(ext, px)
            fav = side * (px - ref) / atr_e
            if pt_done < len(PT) and fav >= PT[pt_done]:
                q = full / 3
                q = min(q, qty)
                c = q * px * cost
                cash += (q * px - c) if side == 1 else (-q * px - c)
                rt += side * q * (px - entry) - c
                qty -= q
                pt_done += 1
                pb = 0.0
                be = entry * (1 + side * 2 * cost)
                stop = max(stop, be) if side == 1 else min(stop, be)
            if pt_done >= 1:
                tr = ext - side * TRAIL_K * atr_e
                stop = max(stop, tr) if side == 1 else min(stop, tr)
            if (side == 1 and px <= stop) or (side == -1 and px >= stop):
                c = qty * px * cost
                cash += (qty * px - c) if side == 1 else (-qty * px - c)
                rt += side * qty * (px - entry) - c
                trades.append((day, "stop", rt))
                side, qty, full, pt_done, rt = 0, 0.0, 0.0, 0, 0.0
                stopped_day = day
            elif partial_out and new_ext and pb >= PB_ATR and not np.isnan(sg) and int(sg) == side:
                q = full - qty
                c = q * px * cost
                cash += (-q * px if side == 1 else q * px) - c
                entry = (entry * qty + px * q) / (qty + q)
                qty += q
                rt -= c
                pt_done, ref, pb = 0, px, 0.0
                if not np.isnan(a) and a > 0:
                    atr_e = a
                    ns = px - side * RESTOP_K * a
                    stop = max(stop, ns) if side == 1 else min(stop, ns)
        eq[i] = mtm(px)
    return pd.Series(eq, index=d.index), trades


def hold(d: pd.DataFrame, w: float) -> pd.Series:
    return (1 - w) + w * d["close"] / d["close"].iloc[0]


def metrics(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    dd = float((eq / eq.cummax() - 1).min())
    m = eq.resample("ME").last().pct_change().dropna()
    return dict(ret=eq.iloc[-1] / eq.iloc[0] - 1, cagr=(eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1, dd=dd,
                sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0,
                neg=int((m < 0).sum()), months=len(m))


def after_tax_system(eq: pd.Series) -> float:
    y = eq.resample("YE").last()
    y = pd.concat([pd.Series([eq.iloc[0]], index=[eq.index[0]]), y])
    w, carry = 1.0, 0.0
    for a, b in zip(y.values[:-1], y.values[1:]):
        g = w * (b / a - 1)
        base_ = g + carry
        if base_ > 0:
            w += g - TAX * base_
            carry = 0.0
        else:
            w += g
            carry = base_
    return w


def after_tax_hold(eq: pd.Series) -> float:
    g = eq.iloc[-1] / eq.iloc[0] - 1
    return 1 + g - TAX * max(g, 0)


def periods(idx: pd.DatetimeIndex):
    s, e = idx[0], idx[-1]
    mid = s + (e - s) / 2
    th = [s + (e - s) * k / 3 for k in range(4)]
    return {"completo": (s, e), "1ª mitad": (s, mid), "2ª mitad": (mid, e),
            "1er tercio": (th[0], th[1]), "2º tercio": (th[1], th[2]), "3er tercio": (th[2], th[3])}


def cut(eq: pd.Series, a, b) -> pd.Series:
    x = eq[(eq.index >= a) & (eq.index <= b)]
    return x / x.iloc[0]


def evaluate(name: str, curves: dict[str, pd.Series], rows: list, bench: str = "comprar y mantener 100 %"):
    say(f"\n### {name}")
    idx = curves[bench].index
    per = periods(idx)
    say(f"{'variante':32s} {'periodo':11s} {'retorno':>9s} {'CAGR':>7s} {'caída':>7s} {'Sharpe':>6s} {'meses-':>7s}")
    verdict = {}
    for v, eq in curves.items():
        wins, sh = 0, {}
        for pn, (a, b) in per.items():
            mm = metrics(cut(eq, a, b))
            sh[pn] = mm
            rows.append(dict(bloque=name, variante=v, periodo=pn, **mm))
            if pn in ("completo", "1ª mitad", "2ª mitad"):
                say(f"{v:32s} {pn:11s} {mm['ret']:+9.1%} {mm['cagr']:+7.1%} {mm['dd']:+7.1%} {mm['sharpe']:6.2f} "
                    f"{mm['neg']:>3d}/{mm['months']:<3d}")
        verdict[v] = sh
    b = verdict[bench]
    for v in curves:
        if v.startswith("comprar"):
            continue
        s = verdict[v]
        halves = all(s[p]["sharpe"] > b[p]["sharpe"] for p in ("1ª mitad", "2ª mitad"))
        thirds = sum(s[p]["sharpe"] > b[p]["sharpe"] for p in ("1er tercio", "2º tercio", "3er tercio"))
        full = s["completo"]["sharpe"] > b["completo"]["sharpe"]
        dd = s["completo"]["dd"] > b["completo"]["dd"]
        ok = full and halves and thirds >= 2 and dd
        at_s = after_tax_system(curves[v])
        at_h = after_tax_hold(curves[bench])
        say(f"  -> {v}: {'PASA' if ok else 'no pasa'} (Sharpe completo {'sí' if full else 'no'}, mitades "
            f"{'sí' if halves else 'no'}, tercios {thirds}/3, caída menor {'sí' if dd else 'no'}) · "
            f"tras impuestos: 1 € -> {at_s:.2f} € vs comprar y mantener {at_h:.2f} €")


def main():
    say("# Investigación dic-2026 (1ª parte) — sistema del bot en acciones e índices vía perpetuos")
    say(f"Datos Yahoo diarios ajustados desde {START}. Costes base 0.10 %/lado + 6 %/año (largos); altos 0.20 % + 10 %.")
    data = {}
    for t in TICKERS:
        try:
            data[t] = load(t)
            say(f"{t}: {data[t].index[0].date()} -> {data[t].index[-1].date()} ({len(data[t])} días)")
        except Exception as e:  # noqa: BLE001
            say(f"{t}: SIN DATOS ({e})")
    rows: list = []
    port: dict[str, list] = {}
    for t, d in data.items():
        curves = {}
        for cn, (cost, fund) in COSTS.items():
            ls, _ = simulate(d, cost, fund, True)
            lo, _ = simulate(d, cost, fund, False)
            curves[f"sistema L+C (costes {cn})"] = ls
            curves[f"sistema solo largo (costes {cn})"] = lo
        curves["comprar y mantener 100 %"] = hold(d, 1.0)
        curves["comprar y mantener 75 %"] = hold(d, 0.75)
        _, tr = simulate(d, *COSTS["base"], True)
        evaluate(f"{t} ({len(tr)} operaciones L+C, costes base)", curves, rows)
        for k, v in curves.items():
            port.setdefault(k, []).append(v / v.iloc[0])
    say("\n## CARTERA: los activos a partes iguales (cada uno en su parte, sin reequilibrar)")
    common = None
    for k, lst in port.items():
        start = max(x.index[0] for x in lst)
        for x in lst:
            common = x.index[x.index >= start] if common is None else common.intersection(x.index[x.index >= start])
    pc = {k: pd.concat([x.reindex(common).ffill() / x.reindex(common).ffill().iloc[0] for x in lst], axis=1).mean(axis=1)
          for k, lst in port.items()}
    evaluate(f"CARTERA {len(data)} activos ({common[0].date()} -> {common[-1].date()})", pc, rows)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "research_2026_12a.csv", index=False)
    (OUT / "research_2026_12a.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
