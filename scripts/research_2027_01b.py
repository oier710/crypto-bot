"""Investigación ene-2027 (2ª parte): ¿SE PUEDE FIAR UNO DEL SIMULADOR? Revisión de las cuentas desde cero.

Oier (2027-01-02): "¿realmente calculas según el histórico cuándo hubieses entrado y cuándo salido? ¿haces una simulación
real de todos los potenciales movimientos? [...] puede ser que muchos análisis haya que volver a verlos".
Este archivo NO usa ninguna función de los simuladores anteriores (solo la 2ª prueba los llama, para compararlos): trae
indicadores, contabilidad y bucle escritos de nuevo, en velas de 15 min como mira el bot real.
  1. REPETICIÓN: con solo precios históricos y las reglas vigentes en cada fecha, ¿salen las mismas operaciones que hizo el
     bot con dinero real desde el 26-sep-2026? Operación por operación.
  2. SIMULADOR VIEJO frente a uno nuevo, con las mismas reglas: deben dar lo mismo al céntimo.
  3. TRAMPAS: (a) mirar cada 15 min frente a cada hora; (b) ejecutar 15 min tarde; (c) stop tocado por la mecha y con 0.3 % de
     deslizamiento; (d) costes dobles; (e) cortar los datos no cambia el pasado; (f) con los días barajados no debe ganar.
  4. IDEAS YA DESCARTADAS, repetidas en 2018-2027 (muchas se vieron solo con 3 años) sobre el bot de hoy y sobre la versión
     simple. CRITERIO fijado antes, frente a su base: Sharpe mayor en el total y en ambas mitades, caída no más de 2 puntos
     peor y meses en verde no más de 1 punto peor. Son ~25 variantes: 1 o 2 pueden pasar por azar.
  5. LISTA de todas las operaciones simuladas, con fecha y precio, para comprobarlas a mano en cualquier gráfico.
Salida: results/research_2027_01b.txt, research_2027_01b_hoy.csv y research_2027_01b_simple.csv
"""
from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import requests

UTC = "UTC"
CAP = 115.75
OUT: list[str] = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


# ------------------------------------------------------------------ datos
def _chunk(sym, a, b):
    for k in range(12):
        try:
            r = requests.get(f"https://api.exchange.coinbase.com/products/{sym}-USD/candles", timeout=30, headers={"User-Agent": "crypto-bot/0.1"},
                             params=dict(granularity=900, start=pd.Timestamp(a, unit="s").isoformat() + "Z", end=pd.Timestamp(b - 900, unit="s").isoformat() + "Z"))
            if r.status_code == 200:
                time.sleep(.35)
                return [x[:6] for x in r.json()]
        except requests.RequestException:
            pass
        time.sleep(1 + k)
    raise RuntimeError(f"{sym}: sin respuesta de Coinbase")


def load(sym, start, syn):
    if syn:
        rng = np.random.default_rng(len(sym) + ord(sym[0]))
        ix = pd.date_range(start, periods=96 * 900, freq="15min", tz=UTC)
        dr = np.repeat(rng.choice([-.00006, 0, .00008], len(ix) // 2000 + 1), 2000)[:len(ix)]
        c = 1000 * np.exp(np.cumsum(dr + rng.normal(0, .003, len(ix))))
        o = np.r_[1000, c[:-1]]
        w = np.abs(rng.normal(0, .001, (2, len(ix))))
        return pd.DataFrame(dict(open=o, high=np.maximum(o, c) * (1 + w[0]), low=np.minimum(o, c) * (1 - w[1]), close=c), index=ix)
    a, b = int(pd.Timestamp(start, tz=UTC).timestamp()), int(time.time()) // 900 * 900
    rows = []
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(lambda s: _chunk(sym, s, min(s + 300 * 900, b)), range(a, b, 300 * 900)):
            rows += r
    d = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "v"]).drop_duplicates("t").sort_values("t")
    d.index = pd.to_datetime(d.t, unit="s", utc=True)
    return d[["open", "high", "low", "close"]].astype(float)


def grid(D, freq="15min"):
    """Rejilla común; huecos de Coinbase = último precio."""
    ix = pd.date_range(max(d.index[0] for d in D.values()).ceil("1D"), min(d.index[-1] for d in D.values()), freq=freq)
    G = {}
    for s, d in D.items():
        if freq != "15min":
            d = d.resample(freq).agg(dict(open="first", high="max", low="min", close="last")).dropna()
        x = d.reindex(ix)
        x["close"] = x.close.ffill()
        for k in ("open", "high", "low"):
            x[k] = x[k].fillna(x.close)
        G[s] = x
    return ix, G


# ------------------------------------------------------------------ indicadores, escritos de nuevo (bucles, sin pandas)
def ema_(x, n):
    k, out, e = 2 / (n + 1), [], None
    for v in x:
        e = v if e is None else e + k * (v - e)
        out.append(e)
    return np.array(out)


def wilder(x, n):
    out, e = [], None
    for v in x:
        e = v if e is None else e + (v - e) / n
        out.append(e)
    return np.array(out)


def atr_adx(h, l, c, n=14):
    tr, up, dn = [h[0] - l[0]], [0.0], [0.0]
    for i in range(1, len(c)):
        tr.append(max(h[i], c[i - 1]) - min(l[i], c[i - 1]))
        u, d = h[i] - h[i - 1], l[i - 1] - l[i]
        up.append(u if u > d and u > 0 else 0.0)
        dn.append(d if d > u and d > 0 else 0.0)
    a, p, m = wilder(tr, n), wilder(up, n), wilder(dn, n)
    dx = [abs(x - y) / (x + y) * 100 if x + y > 0 else 0.0 for x, y in zip(p, m)]
    return a, wilder(dx, n)


def days(x):
    d = x.resample("1D").agg(dict(open="first", high="max", low="min", close="last")).dropna()
    h, l, c = d.high.tolist(), d.low.tolist(), d.close.tolist()
    at, ad = atr_adx(h, l, c)
    f, s = ema_(c, 20), ema_(c, 60)
    side = np.where(ad > 20, np.sign(f - s), 0).astype(int)
    e9, e21, e10, e50 = ema_(c, 9), ema_(c, 21), ema_(c, 10), ema_(c, 50)
    ali = np.where((e10 > f) & (f > e50), 1, np.where((e10 < f) & (f < e50), -1, 0))
    o = pd.DataFrame(dict(sig=side, atr=at, e921=np.sign(e9 - e21).astype(int), ali=ali, hi10=d.high.rolling(10).max(), lo10=d.low.rolling(10).min(),
                          hi20=d.high.rolling(20).max(), lo20=d.low.rolling(20).min()), index=d.index)
    return o.shift(1)            # en el día t solo se conoce lo cerrado hasta t-1


# ------------------------------------------------------------------ motor
HOY = dict(frac=.50, stop=2.0, pts=(1.5, 3.0), trail=3.0, rebuy=True, be=None, cap=None, struct=None, block=0, exit921=False, sig="sig", tp=None)
SIMPLE = HOY | dict(pts=(), trail=None, rebuy=False)


def engine(ix, G, DD, a, b, cfg, w, legacy=False, delay=0, wick=False, cost=.001, extra=.001, gas=.03, apr=None, mint=3.0, brakes=False, sched=None):
    """Un solo bolsillo de dinero. Devuelve (equity por paso, operaciones, movimientos).
    Normal (como el bot): en cada paso mira el precio; gestiona lo abierto y, en el primero del día, aplica la señal.
    legacy: reglas de los simuladores viejos (señal en la apertura de la hora, gestión en su cierre)."""
    apr = apr or {}
    P0 = {s: G[s].open.to_numpy() for s in w}
    P1 = {s: G[s].close.to_numpy() for s in w} if legacy else P0
    HI, LO = ({s: G[s].high.to_numpy() for s in w}, {s: G[s].low.to_numpy() for s in w}) if wick else ({}, {})
    dix = ix.floor("1D")
    dn = ((dix - dix[0]) // pd.Timedelta("1D")).to_numpy()
    T = {s: DD[s].reindex(pd.date_range(dix[0], dix[-1], freq="1D")).to_dict("list") for s in w}
    step_h = (ix[1] - ix[0]) / pd.Timedelta("1h")
    cash, pos, blocked, ops, mov = CAP, {}, {}, [], []
    eq = np.empty(b - a)
    last, peak, day0, halt = -1, CAP, CAP, -1

    def fee(usd, side):
        return usd * (cost + (extra if side < 0 else 0)) + gas

    def value(P, i):
        return cash + sum(p["side"] * p["q"] * P[s][i] for s, p in pos.items())

    def out(s, i, px, q, why):
        nonlocal cash
        p = pos[s]
        q = min(q, p["q"])
        f = fee(q * px, p["side"])
        cash += p["side"] * q * px - f
        p["pnl"] += p["side"] * q * (px - p["entry"]) - f
        p["q"] -= q
        mov.append((ix[i], s, "cierra " + ("largo" if p["side"] > 0 else "corto"), why, px))
        if p["q"] * px < 1e-6:
            ops.append(dict(moneda=s, lado="largo" if p["side"] > 0 else "corto", entra=p["t"], precio_entrada=p["e0"], sale=ix[i], precio_salida=px,
                            motivo=why, resultado_usd=p["pnl"], resultado_pct=p["pnl"] / p["usd0"]))
            del pos[s]

    def enter(s, i, px, side, at, base, c):
        nonlocal cash
        usd = base * w[s] * c["frac"]
        if usd < mint or np.isnan(at):
            return
        f = fee(usd, side)
        cash -= side * usd + f
        pos[s] = dict(side=side, q=usd / px, full=usd / px, entry=px, e0=px, ref=px, at=at, ext=px, pt=0, pb=0.0, stop=px - side * c["stop"] * at if c["stop"] else None,
                      pnl=-f, t=ix[i], usd0=usd, last=px)
        mov.append((ix[i], s, "abre " + ("largo" if side > 0 else "corto"), "señal", px))

    def tight(p, x):
        p["stop"] = x if p["stop"] is None else (max(p["stop"], x) if p["side"] > 0 else min(p["stop"], x))

    def manage(s, i, c, first):
        nonlocal cash
        p, px, k = pos[s], P1[s][i], min(i + delay, b - 1)
        side, at, d = p["side"], p["at"], dn[i]
        ex = P1[s][k]                                     # precio al que se ejecuta
        if wick and p["stop"] is not None and i > a:      # lo tocado dentro de la vela anterior
            worst = LO[s][i - 1] if side > 0 else HI[s][i - 1]
            if side * (worst - p["stop"]) <= 0:
                out(s, i, (min if side > 0 else max)(p["stop"], G_open[s][i - 1]) * (1 - side * .003), p["q"], "stop")
                blocked[s] = d
                return
        new = side * (px - p["ext"]) > 0
        partial = p["q"] < p["full"] * .95
        if partial and not new:
            p["pb"] = max(p["pb"], side * (p["ext"] - px) / at)
        if new:
            p["ext"] = px
        fav, done = side * (px - p["ref"]) / at, False
        if c["tp"] and fav >= c["tp"]:
            out(s, i, ex, p["q"], "objetivo")
            return
        if p["pt"] < len(c["pts"]) and fav >= c["pts"][p["pt"]]:
            if p["full"] / 3 * px >= (0 if legacy else mint):
                out(s, i, ex, p["full"] / 3, f"parcial {p['pt'] + 1}")
                done = True
            if s not in pos:
                return
            p["pt"] += 1
            p["pb"] = 0.0
            tight(p, p["entry"] * (1 + side * .002))
        if c["be"] and fav >= c["be"]:
            tight(p, p["entry"] * (1 + side * .002))
        if c["trail"] and (p["pt"] >= 1 or not c["pts"]):
            tight(p, p["ext"] - side * c["trail"] * at)
        if c["cap"] and (p["pt"] >= 1 or not c["pts"]):
            tight(p, p["ext"] * (1 - side * c["cap"]))
        if c["struct"] and (p["pt"] >= 1 or not c["pts"]):
            v = T[s][("lo" if side > 0 else "hi") + str(c["struct"])][d]
            if not np.isnan(v) and side * (px - v) > 0:
                tight(p, v)
        if p["stop"] is not None and side * (px - p["stop"]) <= 0:
            out(s, i, ex, p["q"], "stop")
            blocked[s] = d
            return
        q = p["full"] - p["q"]
        if c["rebuy"] and partial and new and not done and p["pb"] >= 1 and (legacy or not first) and T[s][c["sig"]][d] == side and q * px >= mint:
            f = fee(q * ex, side)
            cash -= side * q * ex + f
            p["pnl"] -= f
            p["entry"] = (p["entry"] * p["q"] + ex * q) / p["full"]
            at2 = T[s]["atr"][d]
            p.update(q=p["full"], ref=px, at=at2, pt=0, pb=0.0)
            tight(p, px - side * 1.5 * at2)
            mov.append((ix[i], s, "amplía " + ("largo" if side > 0 else "corto"), "reentrada", ex))

    def cycle(i, c):
        d, k = dn[i], min(i + delay, b - 1)
        for s in list(pos):
            g = T[s][c["sig"]][d]
            if g != pos[s]["side"] and not np.isnan(g):
                out(s, i, P0[s][k], pos[s]["q"], "señal")
            elif c["exit921"] and T[s]["e921"][d] == -pos[s]["side"]:
                out(s, i, P0[s][k], pos[s]["q"], "giro 9/21")
                blocked[s] = d
        base = value(P0, i)
        for s in w:
            g = T[s][c["sig"]][d]
            if s in pos or np.isnan(g) or g == 0 or not w[s] or (s in blocked and d - blocked[s] <= c["block"]):
                continue
            if c["exit921"] and T[s]["e921"][d] == -g:
                continue
            enter(s, i, P0[s][k], int(g), T[s]["atr"][d], base, c)

    G_open = P0
    for i in range(a, b):
        c = cfg
        if sched:
            for t0, c0, w0 in sched:
                if ix[i] >= t0:
                    c, wn = c0, w0
            w = wn
        first = dn[i] != last
        if i > a:
            for s, p in pos.items():
                if p["side"] < 0:
                    cash -= p["q"] * P1[s][i] * apr.get(s, .04) / 8760 * step_h if not legacy else 0
        if brakes:
            v = value(P1, i)
            if first:
                day0 = v
            peak = max(peak, v)
            if pos and (v < day0 * .95 or v < peak * .75):
                for s in list(pos):
                    out(s, i, P1[s][i], pos[s]["q"], "freno")
                halt, peak = dn[i] + 7, value(P1, i)
        if legacy and first:
            last = dn[i]
            cycle(i, c)
        if legacy:
            for s, p in pos.items():
                if p["side"] < 0:
                    cash -= p["q"] * P1[s][i] * apr.get(s, .04) / 8760
        for s in list(pos):
            manage(s, i, c, first)
        if not legacy and first and dn[i] >= halt:
            cycle(i, c)
        last = dn[i]
        eq[i - a] = value(P1, i)
    return eq, ops, mov, pos


def stats(eq, ops, ix, a):
    z = pd.Series(eq, index=ix[a:a + len(eq)])
    d = z.resample("1D").last()
    m = z.resample("ME").last().pct_change()
    m.iloc[0] = z.resample("ME").last().iloc[0] / CAP - 1
    r = d.pct_change().dropna()
    y = (z.index[-1] - z.index[0]) / pd.Timedelta("365D")
    f = max(z.iloc[-1] / CAP, 1e-6)
    return dict(ret=f - 1, cagr=f ** (1 / y) - 1, dd=(d / d.cummax() - 1).min(), sh=r.mean() / r.std() * 365 ** .5 if r.std() > 0 else 0, green=(m > 0).mean(), n=len(ops),
                win=np.mean([o["resultado_usd"] > 0 for o in ops]) if ops else 0)


def line(n, r):
    return f"{n:42s} {r['cagr']:+7.1%} {r['dd']:+6.0%} {r['sh']:6.2f} {r['green']:5.0%} {r['n']:5d} {r['win']:5.0%}"


HEAD = f"{'':42s} {'al año':>7s} {'caída':>6s} {'Sharpe':>6s} {'verde':>5s} {'ops':>5s} {'acier':>5s}"


# ------------------------------------------------------------------ 1. repetición de lo real
def repeticion(D):
    ix, G = grid(D)
    DD = {s: days(d) for s, d in D.items()}
    ts = lambda x: pd.Timestamp(x, tz=UTC)  # noqa: E731
    w2, w3, w5 = {"BTC": .5, "ETH": .5, "ARB": 0}, {"BTC": .425, "ETH": .425, "ARB": .15}, {"BTC": .5, "ETH": .5, "ARB": 0}
    v2, v3 = HOY | dict(frac=.75, pts=(), trail=None, rebuy=False), HOY | dict(frac=.75, trail=None)
    sched = [(ts("2026-09-26"), v2, w2), (ts("2026-10-10"), v3, w2), (ts("2026-10-30 10:36"), v3, w3), (ts("2026-11-18 04:20"), HOY | dict(frac=.75), w3),
             (ts("2026-12-17 18:30"), HOY | dict(frac=.75, trail=2.0), w3), (ts("2026-12-26 20:00"), HOY | dict(frac=.75), w3), (ts("2026-12-27 12:12"), HOY, w5)]
    a, b = int(ix.searchsorted(ts("2026-09-26 21:45"))), len(ix)
    eq, ops, mov, pos = engine(ix, G, DD, a, b, v2, w3, sched=sched, apr={"BTC": .016, "ETH": .033, "ARB": .067})
    real = []
    NM = {"BUY": "abre largo", "SHORT": "abre corto", "SELL": "cierra largo", "COVER": "cierra corto"}
    for r in csv.DictReader(open(ROOT / "logs" / "onchain_trades.csv")):
        if r["side"] not in NM or r["reason"] == "prueba":
            continue
        t, act, why = pd.Timestamp(r["time"]), NM[r["side"]], r["reason"].split(" +")[0].split(" -")[0]
        if t < ts("2026-09-26 22:00"):
            act = "abre largo"
        if why.startswith("reentrada"):
            act, why = act.replace("abre", "amplía"), "reentrada"
        real.append([t, r["coin"], act, why, float(r["price"])])
    say(f"\n## 1. Repetición, 26-sep-2026 -> {ix[-1].date()}: lo que hizo el bot con dinero real y lo que dice el simulador")
    say(f"{'moneda':6s} {'movimiento':14s} {'motivo':10s} | {'REAL':>12s} {'precio':>10s} | {'SIMULADO':>12s} {'precio':>10s} | diferencia")
    left, ok, dif = list(mov), 0, []
    for t, s, act, why, px in real:
        cand = [m for m in left if m[1] == s and m[2] == act and m[3] == why and abs(m[0] - t) <= pd.Timedelta("36h")]
        if cand:
            m = min(cand, key=lambda q: abs(q[0] - t))
            left.remove(m)
            ok += 1
            dif.append(abs(m[4] / px - 1))
            say(f"{s:6s} {act:14s} {why:10s} | {t:%d-%b %H:%M} {px:10.2f} | {m[0]:%d-%b %H:%M} {m[4]:10.2f} | {m[4] / px - 1:+.2%}")
        else:
            say(f"{s:6s} {act:14s} {why:10s} | {t:%d-%b %H:%M} {px:10.2f} | {'—':>12s} {'—':>10s} | NO SALE EN EL SIMULADOR")
    for m in left:
        say(f"{m[1]:6s} {m[2]:14s} {m[3]:10s} | {'—':>12s} {'—':>10s} | {m[0]:%d-%b %H:%M} {m[4]:10.2f} | SOLO EN EL SIMULADOR")
    say(f"Coinciden {ok} de {len(real)} movimientos reales; sobran {len(left)} en el simulador. Diferencia de precio mediana {np.median(dif) if dif else 0:.2%}, máxima {max(dif) if dif else 0:.2%}.")
    last = [x for x in csv.reader(open(ROOT / "logs" / "equity.csv"))][-1]
    gas = sum(float(r["usd"]) for r in csv.DictReader(open(ROOT / "logs" / "onchain_trades.csv")) if r["side"] == "GAS")
    say(f"Valor final: real {float(last[19]):.2f} $ (con {gas:.2f} $ gastados en recargar gas) · simulado {eq[-1]:.2f} $ · abierto en el simulador: "
        + ", ".join(f"{s} {'largo' if p['side'] > 0 else 'corto'} desde {p['entry']:.2f}, stop {p['stop']:.2f}" for s, p in pos.items()))


# ------------------------------------------------------------------ 2. simulador viejo frente a nuevo
def viejo(D):
    import research_2026_10 as base
    import research_2026_11k as k11
    say("\n## 2. Simulador viejo frente al nuevo, mismas reglas y velas de 1 h (cada moneda por separado)")
    ix, G = grid(D, "1h")
    a, b = int(ix.searchsorted(ix[0] + pd.Timedelta("90D"))), len(ix)
    dif = 0.0
    for s in ("BTC", "ETH"):
        h = G[s].assign(volume=1.0)
        e, sl = k11.simulate(h.iloc[a:b], base.daily_from_hourly(h), k11.REFS[0], CAP, .001, .04)
        q, ops, _, _ = engine(ix, {s: h}, {s: days(h)}, a, b, HOY, {s: 1.0}, legacy=True, mint=5.0)
        x = float(np.abs(e.to_numpy() / q - 1).max())
        dif = max(dif, x)
        say(f"{s}: viejo {e.iloc[-1]:.2f} $ con {len(sl.trades)} operaciones · nuevo {q[-1]:.2f} $ con {len(ops)} · mayor diferencia en cualquier hora {x:.4%}")
    return dif


def main():
    syn = "--synthetic" in sys.argv
    t0 = "2024-01-01" if syn else "2018-01-01"
    D = {}
    for s in ("BTC", "ETH"):
        D[s] = load(s, t0, syn)
    say(f"# ¿Se puede fiar uno del simulador? — {'SINTÉTICOS' if syn else 'datos reales de Coinbase'}, velas de 15 min, {D['BTC'].index[0].date()} -> {D['BTC'].index[-1].date()}")
    say(f"Velas: BTC {len(D['BTC'])}, ETH {len(D['ETH'])}")
    if not syn:
        r = {s: d[d.index >= "2026-02-01"] for s, d in D.items()} | {"ARB": load("ARB", "2026-02-01", False)}
        try:
            repeticion(r)
        except Exception as e:  # noqa: BLE001
            say(f"1. no se pudo hacer: {type(e).__name__}: {e}")
    viejo(D)

    ix, G = grid(D)
    DD = {s: days(d) for s, d in D.items()}
    from bot.indicators import atr as atr_b
    from bot.strategies import trend_ema
    for s in D:
        q = D[s].resample("1D").agg(dict(open="first", high="max", low="min", close="last")).dropna()
        m = (trend_ema.signals(q).shift(1) != DD[s].sig).iloc[60:].sum()
        say(f"{s}: días con señal distinta a la del bot {m} de {len(q)}; diferencia máxima de ATR {float((atr_b(q).shift(1) / DD[s].atr - 1).abs().iloc[60:].max()):.2e}")
    W = {"BTC": .5, "ETH": .5}
    a, b = int(ix.searchsorted(ix[0] + pd.Timedelta("90D") if syn else pd.Timestamp("2018-07-01", tz=UTC))), len(ix)
    mid = (a + b) // 2
    B = {"BOT DE HOY": HOY, "VERSIÓN SIMPLE": SIMPLE}

    say(f"\n## 3. ¿Cambia el resultado si soy más duro? {ix[a].date()} -> {ix[-1].date()}, tamaño 50 %, sin frenos\n{HEAD}")
    ix1, G1 = grid(D, "1h")
    a1 = int(ix1.searchsorted(ix[a]))
    for n, c in B.items():
        for lab, kw in (("mira cada 15 min (como el bot)", {}), ("ejecuta 15 min tarde", dict(delay=1)), ("la mecha toca el stop, 0.3 % peor", dict(wick=True)),
                        ("costes dobles", dict(cost=.002, extra=.002, gas=.06)), ("con los frenos del bot", dict(brakes=True))):
            e, o, _, _ = engine(ix, G, DD, a, b, c, W, **kw)
            say(line(f"{n}: {lab}", stats(e, o, ix, a)))
            if not kw:
                tag = "hoy" if c is HOY else "simple"
                x = pd.DataFrame(o)
                for k in ("entra", "sale"):
                    x[k] = x[k].dt.strftime("%Y-%m-%d %H:%M")
                x["resultado_pct"] = (x.resultado_pct * 100).round(2)
                if not syn:
                    x.round(2).to_csv(ROOT / "results" / f"research_2027_01b_{tag}.csv", index=False)
                cut = b - 96 * 200
                e2, _, _, _ = engine(ix[:cut], {s: g.iloc[:cut] for s, g in G.items()}, {s: days(d[d.index < ix[cut]]) for s, d in D.items()}, a, cut, c, W)
                say(f"   (e) cortando los últimos 200 días, el pasado cambia como mucho {float(np.abs(e2 / e[:cut - a] - 1).max()):.2e}")
        e, o, _, _ = engine(ix1, G1, DD, a1, len(ix1), c, W)
        say(line(f"{n}: mira cada hora", stats(e, o, ix1, a1)))

    say("\n(f) Con los días barajados al azar, 30 veces. Si el simulador hiciera trampa, aquí también ganaría:")
    rng = np.random.default_rng(5)
    nd = len(ix) // 96
    sh = {n: [] for n in B}
    for _ in range(3 if syn else 30):
        perm = rng.permutation(nd)
        G2 = {}
        for s, g in G.items():
            v = np.log(g[["open", "high", "low", "close"]].to_numpy()[:nd * 96]).reshape(nd, 96, 4)
            o0 = np.r_[v[0, 0, 0], v[:-1, -1, 3]]                       # cada día, relativo al cierre anterior
            rel = (v - o0[:, None, None])[perm]
            lvl = v[0, 0, 0] + np.r_[0, np.cumsum(rel[:, -1, 3])[:-1]]
            G2[s] = pd.DataFrame(np.exp(rel + lvl[:, None, None]).reshape(-1, 4), columns=["open", "high", "low", "close"], index=ix[:nd * 96])
        D2 = {s: days(g) for s, g in G2.items()}
        for n, c in B.items():
            e, o, _, _ = engine(ix[:nd * 96], G2, D2, a, nd * 96, c, W)
            sh[n].append(stats(e, o, ix, a))
    for n, c in B.items():
        e, o, _, _ = engine(ix, G, DD, a, b, c, W)
        r = stats(e, o, ix, a)
        q = sh[n]
        say(f"{n}: real {r['cagr']:+.1%}/año (Sharpe {r['sh']:.2f}) · barajado: mediana {np.median([x['cagr'] for x in q]):+.1%}/año (Sharpe {np.median([x['sh'] for x in q]):.2f}); "
            f"lo real supera a {np.mean([x['sh'] < r['sh'] for x in q]):.0%} de los barajados")

    say(f"\n## 4. Ideas ya descartadas, repetidas con toda la historia\n{HEAD} | Sharpe mitades | veredicto")
    V = {"BOT DE HOY": {"stop inicial 1 ATR": dict(stop=1.0), "stop inicial 1.5 ATR": dict(stop=1.5), "stop inicial 3 ATR": dict(stop=3.0), "persigue a 2 ATR": dict(trail=2.0),
                        "persigue a 4 ATR": dict(trail=4.0), "tope del 10 % al perseguir": dict(cap=.10), "stop a entrada a +1 ATR": dict(be=1.0),
                        "stop en suelo/techo de 10 días": dict(struct=10), "sin reentrada": dict(rebuy=False), "espera 10 días tras un stop": dict(block=10),
                        "cierra si giran EMA 9/21": dict(exit921=True), "cobra todo a 1.5 ATR": dict(tp=1.5, pts=())},
         "VERSIÓN SIMPLE": {"stop 1 ATR": dict(stop=1.0), "stop 1.5 ATR": dict(stop=1.5), "stop 3 ATR": dict(stop=3.0), "sin stop": dict(stop=None), "persigue a 3 ATR": dict(trail=3.0),
                            "persigue a 5 ATR": dict(trail=5.0), "stop a entrada a +1 ATR": dict(be=1.0), "stop a entrada a +2 ATR": dict(be=2.0),
                            "stop en suelo/techo de 10 días": dict(struct=10), "stop en suelo/techo de 20 días": dict(struct=20), "espera 10 días tras un stop": dict(block=10),
                            "cierra si giran EMA 9/21": dict(exit921=True), "medias alineadas 10/20/50": dict(sig="ali"), "objetivo de 4 ATR": dict(tp=4.0)}}
    for n, c in B.items():
        def three(cc):
            r = []
            for s0, s1 in ((a, b), (a, mid), (mid, b)):
                e, o, _, _ = engine(ix, G, DD, s0, s1, cc, W)
                r.append(stats(e, o, ix, s0))
            return r
        z = three(c)
        say(line(n, z[0]) + f" | {z[1]['sh']:5.2f} / {z[2]['sh']:5.2f}  | base")
        for m, kw in V[n].items():
            r = three(c | kw)
            good = all(x["sh"] > y["sh"] for x, y in zip(r, z)) and r[0]["dd"] >= z[0]["dd"] - .02 and r[0]["green"] >= z[0]["green"] - .01
            say(line("  " + m, r[0]) + f" | {r[1]['sh']:5.2f} / {r[2]['sh']:5.2f}  | {'PASA' if good else 'no pasa'}")
    (ROOT / "results" / ("research_2027_01b_syn.txt" if syn else "research_2027_01b.txt")).write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001 - guardar lo que haya salido y el fallo
        import traceback
        say("FALLO: " + "".join(traceback.format_exception(e))[-1500:])
        (ROOT / "results" / "research_2027_01b.txt").write_text("\n".join(OUT) + "\n")
