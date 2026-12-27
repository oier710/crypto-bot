"""Investigación dic-2026 (7ª parte): REENTRADA TRAS UN STOP.

Pregunta de Oier (2026-12-27): "asi tendemos a acumular poco [...] estamos perdiendo dinero asi". En real: el stop cerró
ETH (17-dic) y BTC (22-dic) con ganancia y el bot reabrió esa misma noche a tamaño completo, en pleno rebote.
Hoy: tras un stop solo se espera al día siguiente; si la señal diaria sigue igual, se vuelve a entrar completo.
Ya probado (11f, T2): esperar a superar el extremo de 10 días según cierre diario -> +44 % frente a +84 %, no pasa.

Variantes (fijadas ANTES de ver resultados). Solo actúan tras un STOP y mientras la señal no cambie; si la señal cambia
(a 0 o al otro lado) se olvida el stop y se entra como siempre. Nunca se reentra el mismo día del stop (como hoy).
  R1 giro 1 ATR    : esperar a que el precio retroceda 1 ATR a favor desde el peor punto del rebote (el rebote se agotó)
  R2 giro 0.5 ATR  : igual con 0.5 ATR (vecino)
  R3 cierre EMA20  : esperar a que el cierre diario esté del lado de la señal respecto a la EMA20
  R4 nuevo extremo : esperar a que el precio marque un extremo nuevo respecto a la operación cerrada
  R5 media posición: reentrar igual que hoy, pero a la mitad de tamaño
  R6 giro 1 ATR solo tras stop con parcial hecha (caso real de ETH y BTC); tras un stop inicial, como hoy
Todo lo demás idéntico a producción (v6, stop que persigue 3 ATR) y con costes reales. Sin cambios da lo mismo que 11k.
Criterio (el de siempre): ganar a la actual en ambas mitades y en >= 2 de 3 tercios, sin más caída máxima ni más meses
en rojo. Son 6 variantes: que una gane por poco puede ser casualidad; se mira también que su vecina vaya en la misma línea.
Salida: results/research_2026_12g.txt y .csv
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

VARS = {"A actual": None, "R1 giro 1 ATR": ("giro", 1.0, False), "R2 giro 0.5 ATR": ("giro", 0.5, False),
        "R3 cierre EMA20": ("ema", 0, False), "R4 nuevo extremo": ("ext", 0, False),
        "R5 media posición": ("mitad", 0, False), "R6 giro 1 ATR tras parcial": ("giro", 1.0, True)}


def build():
    src = inspect.getsource(k11.simulate)

    def rep(old, new):
        nonlocal src
        assert src.count(old) == 1, (src.count(old), old)
        src = src.replace(old, new)
    rep("def simulate(h, d, v: Var, capital, cost_pct, apr):", "def simulate_r(h, d, v, capital, cost_pct, apr, rule):")
    rep("    last_day, cur_sig = None, 0\n",
        "    last_day, cur_sig = None, 0\n"
        "    bl, flags = {'side': 0}, []\n"
        "    ema_c = pd.DataFrame({'c': d.close, 'e': ema(d.close, FAST)}).shift(1)\n"
        "    def blocked(px, day):\n"
        "        if not bl['side'] or rule is None or rule[0] == 'mitad' or (rule[2] and not bl['pt']):\n"
        "            return False\n"
        "        sd = bl['side']\n"
        "        if rule[0] == 'giro':\n"
        "            return sd * (px - bl['worst']) < rule[1] * bl['atr']\n"
        "        if rule[0] == 'ema':\n"
        "            return day not in ema_c.index or not sd * (ema_c.c.loc[day] - ema_c.e.loc[day]) > 0\n"
        "        return not sd * (px - bl['ext']) > 0\n")
    rep("        f = frac(v, clar.loc[day] if clar is not None and day in clar.index else None, side)\n",
        "        f = frac(v, None, side) * (0.5 if bl['side'] and rule is not None and rule[0] == 'mitad' else 1.0)\n")
    rep('        st["fs"].append(f)\n', '        st["fs"].append(f)\n        flags.append(bool(bl["side"]))\n        bl["side"] = 0\n')
    rep("                cur_sig = int(sig)\n",
        "                cur_sig = int(sig)\n                if bl['side'] and cur_sig != bl['side']:\n                    bl['side'] = 0\n")
    rep("if cur_sig != 0 and s.side == 0 and s.stopped_day != day:",
        "if cur_sig != 0 and s.side == 0 and s.stopped_day != day and not blocked(o, day):")
    rep("        if s.side == -1:\n            c = s.qty * px * hourly_rate\n",
        "        if s.side == 0 and bl['side']:\n"
        "            bl['worst'] = min(bl['worst'], px) if bl['side'] == 1 else max(bl['worst'], px)\n"
        "            if rule is not None and rule[0] in ('giro', 'ext') and cur_sig == bl['side'] and s.stopped_day != day \\\n"
        "                    and not blocked(px, day):\n"
        "                open_pos(px, cur_sig, a_day, t, day)\n"
        "        if s.side == -1:\n            c = s.qty * px * hourly_rate\n")
    rep('                close_part(px, 1.0, "stop", t)\n',
        "                bl.update(side=side, worst=px, ext=s.extreme, atr=s.atr_e, pt=s.pt_done > 0)\n"
        '                close_part(px, 1.0, "stop", t)\n')
    rep('    s.fs, s.adj = st["fs"], st["adj"]\n', '    s.fs, s.adj, s.flags = st["fs"], st["adj"], flags\n')
    ns = dict(vars(k11))
    ns["ema"] = ema
    exec(src, ns)  # noqa: S102
    return ns["simulate_r"]


SIM = build()


def portfolio(data, rule, start, end):
    eqs, trades, fees, re_ = [], [], 0.0, []
    for sym, w in k11.WEIGHTS.items():
        h, d = data[sym]
        hh = h[(h.index >= start) & (h.index < end)]
        e, s = SIM(hh, d, k11.REFS[2], base.CAPITAL * w, k11.COST[sym], k11.APR[sym], rule)
        eqs.append(e)
        trades += s.trades
        fees += s.fees
        re_ += [p for f, (_, _, p) in zip(s.flags, s.trades) if f]
    r = base.metrics(pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1), trades, fees)
    r["re_n"], r["re_pnl"], r["re_ok"] = len(re_), float(np.sum(re_)), float(np.mean([p > 0 for p in re_])) if re_ else 0.0
    return r


def main():
    syn = "--synthetic" in sys.argv
    data = {}
    for sym in k11.WEIGHTS:
        h = base.load_hourly(sym if not syn else ("BTC" if sym == "BTC" else "ETH"), syn)
        data[sym] = (h, base.daily_from_hourly(h))
    t0 = max(x[0].index[0] for x in data.values())
    t1 = min(x[0].index[-1] for x in data.values())
    start, end = t0 + pd.Timedelta(days=90), t1 + pd.Timedelta(hours=1)
    mid = start + (t1 - start) / 2
    th = [start + (t1 - start) * k / 3 for k in range(3)] + [end]
    per = [("COMPLETO", start, end), ("1ª MITAD", start, mid), ("2ª MITAD", mid, end),
           ("TERCIO 1", th[0], th[1]), ("TERCIO 2", th[1], th[2]), ("TERCIO 3", th[2], th[3])]
    out = [f"# Reentrada tras un stop — datos Coinbase 1h {'SINTÉTICOS' if syn else 'reales'}, {start.date()} -> {t1.date()}"]
    h, d = data["ETH"]
    hh = h[(h.index >= start) & (h.index < end)]
    a, _ = k11.simulate(hh, d, k11.REFS[2], 50.0, 0.001, 0.04)
    b, _ = SIM(hh, d, k11.REFS[2], 50.0, 0.001, 0.04, None)
    out.append(f"Comprobación con producción: diferencia máxima {float((a - b).abs().max()):.6f} $ (debe ser 0)")
    R, rows = {}, []
    for lab, s0, s1 in per:
        out += ["", f"## {lab} ({s0.date()} -> {min(s1, t1).date()})",
                f"{'variante':28s} {'retorno':>8s} {'caída':>7s} {'Sharpe':>6s} {'meses-':>7s} {'peor m':>7s} {'ops':>4s} {'costes$':>7s} | reentradas tras stop: nº, acierto, $"]
        for n, rule in VARS.items():
            r = R[(n, lab)] = portfolio(data, rule, s0, s1)
            rows.append(dict(variante=n, periodo=lab, **r))
            out.append(f"{n:28s} {r['ret']:+8.1%} {r['max_dd']:+7.1%} {r['sharpe']:6.2f} {r['neg_months']:3d}/{r['months']:<3d} "
                       f"{r['worst_month']:+7.1%} {r['trades']:4d} {r['fees_usd']:7.2f} | {r['re_n']:3d} {r['re_ok']:5.0%} {r['re_pnl']:+7.2f}")
    out += ["", "## VEREDICTO"]
    for n in list(VARS)[1:]:
        w = lambda p: R[(n, p)]["ret"] > R[("A actual", p)]["ret"]  # noqa: E731
        m, t = sum(map(w, ("1ª MITAD", "2ª MITAD"))), sum(map(w, ("TERCIO 1", "TERCIO 2", "TERCIO 3")))
        c, a0 = R[(n, "COMPLETO")], R[("A actual", "COMPLETO")]
        dd, neg = c["max_dd"] >= a0["max_dd"], c["neg_months"] <= a0["neg_months"]
        out.append(f"{n:28s} mitades {m}/2 · tercios {t}/3 · caída {'ok' if dd else 'peor'} · meses rojo {'ok' if neg else 'más'}"
                   f" -> {'PASA' if m == 2 and t >= 2 and dd and neg else 'no pasa'}")
    print("\n".join(out))
    if not syn:
        base.RESULTS.mkdir(exist_ok=True)
        (base.RESULTS / "research_2026_12g.txt").write_text("\n".join(out) + "\n")
        pd.DataFrame(rows).to_csv(base.RESULTS / "research_2026_12g.csv", index=False)


if __name__ == "__main__":
    main()
