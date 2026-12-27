"""Investigación dic-2026 (10ª parte): DARSE LA VUELTA y SUBIRSE AL IMPULSO, jul-2018 -> hoy (BTC/ETH 50/50).

Idea de Oier (2026-12-27): "si va a caer un 25 o más, que cierre enseguida y aprovechar una compra [...] cuando comienza a
subir hacia una dirección, aprovechar ese movimiento [...] lo único que nos mataría es el mercado lateral".
Ya probado: girar con EMA 9/21, RSI, MACD (11j, no pasa). NO probado: girar en el propio stop, ni entrar por impulso.

Variantes (fijadas ANTES de ver resultados); la posición girada lleva la gestión normal (stop 2 ATR, parciales, persigue
3 ATR) y vive hasta su stop aunque la señal diaria diga lo contrario; no se gira dos veces seguidas:
  G1 al saltar un stop, abre la contraria entera          G2 igual, a media posición
  G3 solo si el stop es el inicial (sin parcial cobrada)  G4 solo si el precio ya cruzó la EMA20 de ayer
  I1 plano y el precio se mueve >= 1 ATR desde el cierre de ayer: entra en esa dirección
  I2 igual con 1.5 ATR                                    I3 1.5 ATR, y si hay posición contraria, la gira
Criterio de siempre: ganar en ambas mitades y >= 2 de 3 tercios, sin más caída máxima ni más meses en rojo.
Además (descriptivo): resultado del sistema actual según el tipo de mes (lateral / intermedio / tendencia; tercios de
|movimiento neto| / suma de movimientos diarios, media BTC y ETH) y anatomía de la peor caída.
Salida: results/research_2026_12j.txt y .csv
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import research_2026_10 as base  # noqa: E402
import research_2026_11k as k11  # noqa: E402
from bot.indicators import ema  # noqa: E402

START = pd.Timestamp("2018-07-01", tz="UTC")
VARS = {"A actual": None, "G1 gira en el stop": ("stop", 1.0, "todo"), "G2 gira, media posición": ("stop", 0.5, "todo"),
        "G3 gira, stop inicial": ("stop", 1.0, "ini"), "G4 gira si cruza EMA20": ("stop", 1.0, "ema"),
        "I1 impulso 1 ATR": ("imp", 1.0, False), "I2 impulso 1.5 ATR": ("imp", 1.5, False),
        "I3 impulso 1.5, gira": ("imp", 1.5, True)}


def build():
    src = inspect.getsource(k11.simulate)

    def rep(old, new):
        nonlocal src
        assert src.count(old) == 1, (src.count(old), old)
        src = src.replace(old, new)
    rep("def simulate(h, d, v: Var, capital, cost_pct, apr):", "def simulate_j(h, d, v, capital, cost_pct, apr, rule):")
    rep("    last_day, cur_sig = None, 0\n",
        "    last_day, cur_sig = None, 0\n    cn = {'on': False, 'size': 1.0, 'n': 0, 'pnl': 0.0, 'ok': 0, 'open': 0.0}\n"
        "    prev = pd.DataFrame({'c': d.close, 'e': ema(d.close, FAST)}).shift(1)\n    pc = pe = np.nan\n")
    rep("        f = frac(v, clar.loc[day] if clar is not None and day in clar.index else None, side)\n",
        "        f = frac(v, None, side) * cn['size']\n")
    # contabilidad de las operaciones giradas / por impulso
    rep("            s.trades.append((t, kind, s.realized_trade))\n",
        "            s.trades.append((t, kind, s.realized_trade))\n"
        "            if cn['on']:\n                cn['n'] += 1; cn['pnl'] += s.realized_trade; cn['ok'] += s.realized_trade > 0\n"
        "            cn['on'] = False\n")
    rep("            last_day = day\n", "            last_day = day\n            pc, pe = (prev.c.loc[day], prev.e.loc[day]) if day in prev.index else (np.nan, np.nan)\n")
    rep("                if s.side and cur_sig != s.side:\n", "                if s.side and cur_sig != s.side and not cn['on']:\n")
    rep("        if s.side == -1:\n            c = s.qty * px * hourly_rate\n",
        "        if rule is not None and rule[0] == 'imp' and s.stopped_day != day and not np.isnan(a_day) and not np.isnan(pc):\n"
        "            mv = (px - pc) / a_day\n"
        "            dr = 1 if mv >= rule[1] else -1 if mv <= -rule[1] else 0\n"
        "            if dr and s.side != dr and (s.side == 0 or (rule[2] and not cn['on'])):\n"
        "                if s.side:\n                    close_part(px, 1.0, 'giro', t)\n"
        "                open_pos(px, dr, a_day, t, day)\n                cn['on'] = bool(s.side) and dr != cur_sig\n"
        "        if s.side == -1:\n            c = s.qty * px * hourly_rate\n")
    rep('                close_part(px, 1.0, "stop", t)\n                s.stopped_day = day\n',
        "                was, pt0 = cn['on'], s.pt_done\n"
        '                close_part(px, 1.0, "stop", t)\n                s.stopped_day = day\n'
        "                if rule is not None and rule[0] == 'stop' and not was and not np.isnan(a_day) and (rule[2] == 'todo' \\\n"
        "                        or (rule[2] == 'ini' and pt0 == 0) or (rule[2] == 'ema' and -side * (px - pe) > 0)):\n"
        "                    cn['size'] = rule[1]\n                    open_pos(px, -side, a_day, t, day)\n"
        "                    cn['size'], cn['on'] = 1.0, bool(s.side)\n")
    rep('    s.fs, s.adj = st["fs"], st["adj"]\n', '    s.fs, s.adj, s.cn = st["fs"], st["adj"], cn\n')
    ns = dict(vars(k11))
    ns["ema"] = ema
    exec(src, ns)  # noqa: S102
    return ns["simulate_j"]


SIM = build()


def run(data, rule, a, b):
    eqs, trades, fees, cn = [], [], 0.0, []
    for sym, (h, d) in data.items():
        hh = h[(h.index >= a) & (h.index < b)]
        e, s = SIM(hh, d, k11.REFS[2], base.CAPITAL / 2, k11.COST[sym], k11.APR[sym], rule)
        eqs.append(e)
        trades += s.trades
        fees += s.fees
        cn.append(s.cn)
    eq = pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1)
    r = base.metrics(eq, trades, fees)
    r["g_n"], r["g_ok"], r["g_pnl"] = (sum(c[k] for c in cn) for k in ("n", "ok", "pnl"))
    return r, eq, trades


def main():
    syn = "--synthetic" in sys.argv
    if not syn:
        base.DAYS = (pd.Timestamp.now(tz="UTC") - START).days + 100
    data = {}
    for sym in ("BTC", "ETH"):
        h = base.load_hourly(sym, syn)
        h = h[~h.index.duplicated()].sort_index()
        data[sym] = (h, base.daily_from_hourly(h))
    a = max([x[0].index[0] + pd.Timedelta(days=90) for x in data.values()] + ([] if syn else [START]))
    b = min(x[0].index[-1] for x in data.values()) + pd.Timedelta(hours=1)
    mid = a + (b - a) / 2
    th = [a + (b - a) * k / 3 for k in range(3)] + [b]
    per = [("COMPLETO", a, b), ("1ª MITAD", a, mid), ("2ª MITAD", mid, b), ("TERCIO 1", th[0], th[1]),
           ("TERCIO 2", th[1], th[2]), ("TERCIO 3", th[2], th[3])]
    out = [f"# Darse la vuelta e impulso — BTC/ETH 1h {'SINTÉTICOS' if syn else 'reales'}, {a.date()} -> {b.date()}"]
    h, d = data["ETH"]
    hh = h[(h.index >= a) & (h.index < b)]
    x, _ = k11.simulate(hh, d, k11.REFS[2], 50.0, 0.001, 0.04)
    y, _ = SIM(hh, d, k11.REFS[2], 50.0, 0.001, 0.04, None)
    out.append(f"Comprobación con producción: diferencia máxima {float((x - y).abs().max()):.6f} $ (debe ser 0)")
    R, rows = {}, []
    for lab, s0, s1 in per:
        out += ["", f"## {lab} ({s0.date()} -> {s1.date()})",
                f"{'variante':24s} {'retorno':>8s} {'CAGR':>7s} {'caída':>7s} {'Sharpe':>6s} {'meses-':>7s} {'peor m':>7s} {'ops':>4s} {'costes$':>7s} | giros/impulsos: nº, acierto, $"]
        for n, v in VARS.items():
            r, eq, tr = run(data, v, s0, s1)
            R[(n, lab)] = r
            if v is None and lab == "COMPLETO":
                E, TR = eq, tr
            rows.append(dict(variante=n, periodo=lab, **r))
            out.append(f"{n:24s} {r['ret']:+8.1%} {r['cagr']:+7.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['neg_months']:3d}/{r['months']:<3d} "
                       f"{r['worst_month']:+7.1%} {r['trades']:4d} {r['fees_usd']:7.2f} | {r['g_n']:3d} {r['g_ok'] / max(r['g_n'], 1):5.0%} {r['g_pnl']:+8.2f}")
    out += ["", "## Sistema actual según el tipo de mes"]
    er = []
    for _, dd in data.values():
        c = dd.close[(dd.index >= a) & (dd.index < b)]
        g = c.groupby(c.index.strftime("%Y-%m"))
        er.append(g.apply(lambda s: abs(s.iloc[-1] - s.iloc[0]) / max(s.diff().abs().sum(), 1e-9)))
    er = pd.concat(er, axis=1).mean(axis=1)
    m = E.groupby(E.index.strftime("%Y-%m")).agg(lambda s: s.iloc[-1] / s.iloc[0] - 1)
    q = pd.qcut(er.reindex(m.index), 3, labels=["lateral", "intermedio", "tendencia"])
    for k in ("lateral", "intermedio", "tendencia"):
        z = m[q == k]
        out.append(f"{k:11s} {len(z):3d} meses · media {z.mean():+.2%} · en rojo {(z < 0).mean():.0%} · peor {z.min():+.1%} · mejor {z.max():+.1%} · acumulado {(1 + z).prod() - 1:+.0%}")
    dy = E.resample("1D").last().dropna()
    ddn = dy / dy.cummax() - 1
    lo = ddn.idxmin()
    pk = dy[:lo].idxmax()
    w = [(t, k, p) for t, k, p in TR if pk <= t <= lo + pd.Timedelta(days=1)]
    big = sorted((p for *_, p in w))[:1]
    out += ["", f"## Peor caída: {ddn.min():+.1%}, del {pk.date()} al {lo.date()} ({(lo - pk).days} días)",
            f"Operaciones cerradas {len(w)}, en pérdida {sum(p <= 0 for *_, p in w)}; la peor {big[0] if big else 0:+.2f} $ sobre {dy[pk]:.2f} $ de máximo "
            f"({(big[0] if big else 0) / dy[pk]:+.1%} de la cartera)"]
    A = "A actual"
    out += ["", "## VEREDICTO"]
    for n in list(VARS)[1:]:
        mt, tt = (sum(R[(n, p)]["ret"] > R[(A, p)]["ret"] for p in P) for P in (("1ª MITAD", "2ª MITAD"), ("TERCIO 1", "TERCIO 2", "TERCIO 3")))
        c, a0 = R[(n, "COMPLETO")], R[(A, "COMPLETO")]
        dd, ng = c["max_dd"] >= a0["max_dd"], c["neg_months"] <= a0["neg_months"]
        out.append(f"{n:24s} mitades {mt}/2 · tercios {tt}/3 · caída {'ok' if dd else 'peor'} · meses rojo {'ok' if ng else 'más'} -> {'PASA' if mt == 2 and tt >= 2 and dd and ng else 'no pasa'}")
    print("\n".join(out))
    if not syn:
        (base.RESULTS / "research_2026_12j.txt").write_text("\n".join(out) + "\n")
        pd.DataFrame(rows).to_csv(base.RESULTS / "research_2026_12j.csv", index=False)


if __name__ == "__main__":
    main()
