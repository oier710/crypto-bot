"""Investigación dic-2026 (5ª parte): TENDENCIA DE LA RELACIÓN ETH/BTC (operar ETH contra BTC)

Idea (propuesta a Oier el 2026-12-15, aprobada: "vamos a estudiar bien las dos"): además de apostar a BTC/ETH contra el
dólar, aprovechar las tendencias largas de ETH frente a BTC. Relación ETH/BTC al alza -> largo ETH + corto BTC;
a la baja -> largo BTC + corto ETH. Se ejecutaría con lo mismo de hoy (Uniswap para los largos, Dolomite para los
cortos) y se mueve casi independiente de la dirección del mercado.

Diseño (fijado ANTES de ver resultados, SIN ajustar parámetros):
  Serie: relación ETH/BTC horaria = precio ETH / precio BTC (Coinbase, ~3 años).
  Sistema: EL DE PRODUCCIÓN tal cual (EMA 20/60 + ADX > 20 diario, stop 2 ATR, parciales 1.5/3 ATR, reentrada,
  stop que persigue 3 ATR desde la parcial 1) aplicado a la relación.
  Tamaño: cada pata = f x capital de la parte, f = 0.50 y 0.625 (las dos patas necesitan garantía: con 0.75 no cabe).
  Costes: dos patas -> 0.20 %/lado + 0.10 % del corto (Dolomite); interés del préstamo 4 %/año sobre el nocional
  SIEMPRE (en largos de la relación se pide BTC; en cortos, ETH; conservador: algo de doble cobro en cortos).
  Comparación: la cartera actual (producción v6 BTC 42.5 / ETH 42.5 / ARB 15) frente a cartera actual 80 % +
  ETH/BTC 20 % (y 70/30), con el mismo capital total.
Criterio (fijado antes):
  1) ETH/BTC sola (f 0.50): retorno > 0 en ambas mitades y en >= 2 de 3 tercios, Sharpe del periodo completo > 0.5.
  2) Combinada 80/20: Sharpe mayor que la actual en el periodo completo y en ambas mitades, y caída máxima no peor
     que la actual en más de 1 punto.
  PASA si cumple 1) y 2).
Salida: results/research_2026_12e.txt y .csv (1ª ejecución: 2026-12-15)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_11k as k11  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
COST_PAIR, APR_PAIR = 0.0020, 0.04
lines: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    lines.append(s)


def metrics(eq: pd.Series) -> dict:
    d = eq.resample("1D").last().dropna()
    r = d.pct_change().dropna()
    mo = d.resample("ME").last().pct_change().dropna()
    years = max((d.index[-1] - d.index[0]).days / 365, 1e-9)
    return dict(ret=float(d.iloc[-1] / d.iloc[0] - 1), cagr=float((d.iloc[-1] / d.iloc[0]) ** (1 / years) - 1),
                dd=float((d / d.cummax() - 1).min()),
                sharpe=float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else 0.0,
                neg=int((mo < 0).sum()), months=len(mo))


def ratio_frame(he: pd.DataFrame, hb: pd.DataFrame) -> pd.DataFrame:
    j = he[["open", "close"]].join(hb[["open", "close"]], lsuffix="_e", rsuffix="_b", how="inner")
    o = j.open_e / j.open_b
    c = j.close_e / j.close_b
    return pd.DataFrame(dict(open=o, high=np.maximum(o, c), low=np.minimum(o, c), close=c, volume=1.0))


def pair_equity(h: pd.DataFrame, d: pd.DataFrame, var, start, end) -> tuple[pd.Series, list]:
    hh = h[(h.index >= start) & (h.index < end)]
    eq, s = k11.simulate(hh, d, var, 1000.0, COST_PAIR, APR_PAIR)
    extra = (s.notional * APR_PAIR / (365 * 24)).cumsum()      # interés de la otra pata (conservador)
    return (eq - extra.reindex(eq.index).fillna(0)), s.trades


def current_equity(data: dict, start, end) -> pd.Series:
    eqs = []
    for sym, w in k11.WEIGHTS.items():
        h, d = data[sym]
        hh = h[(h.index >= start) & (h.index < end)]
        e, _ = k11.simulate(hh, d, k11.REFS[2], 1000.0 * w, k11.COST[sym], k11.APR[sym])
        eqs.append(e)
    return pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1)


def main():
    synthetic = "--synthetic" in sys.argv
    say("# Investigación dic-2026 (5ª parte) — tendencia de la relación ETH/BTC")
    data = {}
    for sym in k11.WEIGHTS:
        h = base.load_hourly(sym if not synthetic else ("BTC" if sym == "BTC" else "ETH"), synthetic)
        if synthetic and sym == "ARB":
            h = h * 1.0001
        data[sym] = (h, base.daily_from_hourly(h))
    hr = ratio_frame(data["ETH"][0], data["BTC"][0])
    dr = base.daily_from_hourly(hr)
    t0 = max(data[s][0].index[0] for s in data)
    t1 = min(data[s][0].index[-1] for s in data)
    start, end = t0 + pd.Timedelta(days=90), t1 + pd.Timedelta(hours=1)
    mid = start + (t1 - start) / 2
    th = [start + (t1 - start) * k / 3 for k in range(4)]
    th[-1] = end
    say(f"Datos Coinbase 1h {'SINTÉTICOS' if synthetic else 'reales'} · evaluación {start.date()} -> {t1.date()}")
    say(f"ETH/BTC: {hr.close[hr.index >= start].iloc[0]:.5f} -> {hr.close.iloc[-1]:.5f} "
        f"({hr.close.iloc[-1] / hr.close[hr.index >= start].iloc[0] - 1:+.1%})")

    cur = current_equity(data, start, end)
    cur = cur / cur.iloc[0]
    pairs, ntr = {}, {}
    for v in (k11.REFS[0], k11.REFS[1]):
        e, tr = pair_equity(hr, dr, v, start, end)
        pairs[v.fixed] = e / e.iloc[0]
        ntr[v.fixed] = tr
    curves = {"actual (BTC/ETH/ARB)": cur}
    for f, e in pairs.items():
        curves[f"ETH/BTC sola (f {f:.3g})"] = e
    for w in (0.2, 0.3):
        curves[f"actual {1 - w:.0%} + ETH/BTC {w:.0%} (f 0.5)"] = (1 - w) * cur + w * pairs[0.5].reindex(cur.index).ffill()

    per = [("completo", start, end), ("1ª mitad", start, mid), ("2ª mitad", mid, end),
           ("1er tercio", th[0], th[1]), ("2º tercio", th[1], th[2]), ("3er tercio", th[2], th[3])]
    res, rows = {}, []
    for pn, a, b in per:
        say(f"\n## {pn} ({a.date()} -> {min(b, t1).date()})")
        say(f"{'variante':40s} {'retorno':>8s} {'CAGR':>7s} {'caída':>7s} {'Sharpe':>6s} {'meses-':>7s}")
        for name, e in curves.items():
            x = e[(e.index >= a) & (e.index < b)]
            mm = metrics(x / x.iloc[0])
            res[(name, pn)] = mm
            rows.append(dict(variante=name, periodo=pn, **mm))
            say(f"{name:40s} {mm['ret']:+8.1%} {mm['cagr']:+7.1%} {mm['dd']:+7.1%} {mm['sharpe']:6.2f} "
                f"{mm['neg']:>3d}/{mm['months']:<3d}")
    for f, tr in ntr.items():
        pnl = [p for (_, _, p) in tr]
        say(f"\nETH/BTC f {f:.3g}: {len(pnl)} operaciones, acierto {np.mean([p > 0 for p in pnl]) if pnl else 0:.0%}")
    dcur = cur.resample("1D").last().pct_change()
    dpair = pairs[0.5].resample("1D").last().pct_change()
    say(f"Correlación diaria ETH/BTC (f 0.5) con la cartera actual: {dcur.corr(dpair):+.2f}")

    s = "ETH/BTC sola (f 0.5)"
    c1 = (res[(s, "1ª mitad")]["ret"] > 0 and res[(s, "2ª mitad")]["ret"] > 0
          and sum(res[(s, p)]["ret"] > 0 for p in ("1er tercio", "2º tercio", "3er tercio")) >= 2
          and res[(s, "completo")]["sharpe"] > 0.5)
    cb, ac = "actual 80% + ETH/BTC 20% (f 0.5)", "actual (BTC/ETH/ARB)"
    c2 = (all(res[(cb, p)]["sharpe"] > res[(ac, p)]["sharpe"] for p in ("completo", "1ª mitad", "2ª mitad"))
          and res[(cb, "completo")]["dd"] >= res[(ac, "completo")]["dd"] - 0.01)
    say(f"\nCriterio 1 (ETH/BTC sola rentable y estable): {'sí' if c1 else 'no'}")
    say(f"Criterio 2 (combinada 80/20 mejora a la actual): {'sí' if c2 else 'no'}")
    say(f"VEREDICTO: {'PASA' if c1 and c2 else 'NO PASA'}")
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "research_2026_12e.csv", index=False)


if __name__ == "__main__":
    try:
        main()
    finally:
        if "--synthetic" not in sys.argv:
            OUT.mkdir(exist_ok=True)
            (OUT / "research_2026_12e.txt").write_text("\n".join(lines) + "\n")
