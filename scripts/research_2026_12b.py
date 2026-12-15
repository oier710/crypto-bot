"""Investigación dic-2026 (2ª parte): ¿COPIAR cuentas rentables de Hyperliquid? (segundo bot, "el copiador")

Idea de Oier (2026-12-15): copiar los movimientos de una cuenta que históricamente es rentable y sigue activa, en BTC,
ETH u otra moneda. Matiz de Oier: elegir por ACIERTOS, no por apalancamiento: que copiándola A NUESTRA MANERA
(sin apalancar) sea rentable.

Datos: públicos de Hyperliquid (todas las cuentas y operaciones son visibles). Solo se LEEN; la ejecución sería en
Uniswap + Dolomite (Arbitrum), como el bot actual.

Diseño (fijado ANTES de ver resultados):
  Ventana: últimos 360 días. 1ª mitad = ELEGIR, 2ª mitad = PROBAR (fuera de muestra).
  Grupo de cuentas: del ranking de Hyperliquid, cuentas con valor >= 25 k$ y volumen del último mes entre 0.5 M$ y
  300 M$ (excluye creadores de mercado y alta frecuencia). SIN filtrar por beneficio (evita elegir a dedo a los que ya
  ganaron). Muestra aleatoria fija (semilla 12) de hasta 160 cuentas.
  De cada cuenta: sus operaciones (fills) en BTC y ETH -> su posición en cada momento (larga / corta / fuera). Solo
  cuentan cuentas cuyo historial disponible llega al inicio de la ventana (Hyperliquid da las 10.000 últimas).
  COPIA a nuestra manera: cada moneda tiene su parte (BTC 50 % / ETH 50 %); si la cuenta está larga (o corta) con un
  tamaño >= 5 % de su mayor posición de la ventana, nosotros largos (o cortos) con el 75 % de la parte; si no, fuera.
  Revisión horaria con 1 hora de retraso (el bot real miraría cada 15 min). Costes reales: 0.10 %/lado, cortos +0.10 %
  e interés 4 %/año. Sin apalancamiento.
  Elección (solo 1ª mitad): >= 8 cambios de posición, caída máxima de la copia mejor que -25 %, retorno > 0;
  se ordenan por Sharpe de la copia; las 10 mejores forman la cartera copiadora (a partes iguales).
Criterio (fijado antes):
  En la 2ª mitad la cartera copiadora (a) gana dinero, (b) tiene Sharpe mayor que nuestro sistema actual en BTC/ETH en
  el mismo periodo, o bien su correlación diaria con él es < 0.3 y su Sharpe > 0.5 (sumaría como segunda estrategia),
  y (c) lo cumple en los dos cuartos del periodo de prueba.
Aviso de sesgo: el grupo sale del ranking de HOY (cuentas que siguen vivas): favorece a la copia. Si aun así no pasa,
la respuesta es un no claro.
Salida: results/research_2026_12b.txt y .csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import requests

import research_2026_10 as base  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
API = "https://api.hyperliquid.xyz/info"
LB = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
COINS = {"BTC": 0.5, "ETH": 0.5}
DAYS = 360
F = 0.75
COST, SHORT_EXTRA, BORROW = 0.0010, 0.0010, 0.04
MIN_FRAC = 0.05
POOL_MAX, SEED, TOP = 160, 12, 10
MIN_CHANGES, MAX_DD = 8, -0.25
lines: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    lines.append(s)


def post(body: dict, tries: int = 5):
    for k in range(tries):
        try:
            r = requests.post(API, json=body, timeout=60)
            if r.status_code == 429:
                time.sleep(10 * (k + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(3 * (k + 1))
    return None


def leaderboard() -> pd.DataFrame:
    r0 = requests.get(LB, timeout=120)
    j = r0.json()
    if not j.get("leaderboardRows"):
        say(f"Ranking vacío o con otro formato: {r0.text[:400]}")
    else:
        say(f"Ejemplo de fila del ranking: {json.dumps(j['leaderboardRows'][0])[:400]}")
    rows = []
    for r in j.get("leaderboardRows", []):
        w = {x[0]: x[1] for x in r.get("windowPerformances", [])}
        rows.append(dict(addr=r["ethAddress"], value=float(r.get("accountValue") or 0),
                         vlm_month=float(w.get("month", {}).get("vlm") or 0),
                         pnl_all=float(w.get("allTime", {}).get("pnl") or 0)))
    return pd.DataFrame(rows)


def fills(addr: str, t0: int, t1: int) -> tuple[list, bool]:
    """Devuelve fills de BTC/ETH entre t0 y t1 (ms) y si el historial llega hasta t0."""
    if addr in CACHE:
        return CACHE[addr]
    res, reached = _fills(addr, t0, t1)
    CACHE[addr] = (res, reached)
    return res, reached


CACHE_FILE = OUT / "research_2026_12b_fills.csv"
CACHE: dict = {}


def load_cache():
    if not CACHE_FILE.exists():
        return
    c = pd.read_csv(CACHE_FILE)
    for addr, g in c.groupby("addr"):
        reached = bool(g["reached"].iloc[0])
        fl = [dict(coin=r.coin, time=int(r.time), startPosition=str(r.startPosition), sz=str(r.sz), side=r.side)
              for r in g.itertuples() if isinstance(r.coin, str)]
        CACHE[addr] = (fl, reached)
    say(f"Caché: {len(CACHE)} cuentas ya leídas antes")


def save_cache():
    rows = []
    for addr, (fl, reached) in CACHE.items():
        if not fl:
            rows.append(dict(addr=addr, reached=reached, coin=None, time=0, startPosition=0, sz=0, side=None))
        for f in fl:
            rows.append(dict(addr=addr, reached=reached, coin=f["coin"], time=int(f["time"]),
                             startPosition=f["startPosition"], sz=f["sz"], side=f["side"]))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(CACHE_FILE, index=False)


def _fills(addr: str, t0: int, t1: int) -> tuple[list, bool]:
    out, start, end, reached = [], t0, t1, False
    for _ in range(6):                                   # 6 x 2000 > el máximo que da la API (10.000 últimos)
        j = post({"type": "userFillsByTime", "user": addr, "startTime": start, "endTime": end})
        time.sleep(1.1)
        if j is None:
            break
        out += j
        if len(j) < 2000:
            reached = True
            break
        ts = [int(f["time"]) for f in j]
        if ts[0] <= ts[-1]:                              # orden ascendente: seguir hacia delante
            start = max(ts) + 1
        else:                                            # orden descendente: seguir hacia atrás
            end = min(ts) - 1
        if start >= end:
            reached = True
            break
    seen, res = set(), []
    for f in out:
        k = (f.get("tid"), f.get("oid"), f.get("time"))
        if k in seen:
            continue
        seen.add(k)
        if f.get("coin") in COINS:
            res.append(f)
    return res, reached


def position_path(fl: list, coin: str, idx: pd.DatetimeIndex) -> pd.Series:
    """Posición firmada (en monedas) de la cuenta al final de cada hora."""
    f = sorted([x for x in fl if x["coin"] == coin], key=lambda x: int(x["time"]))
    if not f:
        return pd.Series(0.0, index=idx)
    t = pd.to_datetime([int(x["time"]) for x in f], unit="ms", utc=True)
    after = []
    for x in f:
        sz = float(x["sz"]) * (1 if x["side"] == "B" else -1)
        after.append(float(x["startPosition"]) + sz)
    s = pd.Series(after, index=t)
    s = s[~s.index.duplicated(keep="last")]
    start_pos = float(f[0]["startPosition"])
    p = s.resample("1h").last().reindex(idx, method=None)
    first = p.first_valid_index()
    if first is not None:
        p.loc[:first] = p.loc[:first].fillna(start_pos)
    return p.ffill().fillna(start_pos)


def copy_equity(sig: dict[str, pd.Series], px: dict[str, pd.Series]) -> tuple[pd.Series, int]:
    """Copia a nuestra manera: dirección de la cuenta con 1 h de retraso, 75 % de la parte, costes reales."""
    eqs, changes = [], 0
    for coin, w in COINS.items():
        s = sig[coin].shift(1).fillna(0).astype(int).values
        p = px[coin].values
        cash, side, qty = w, 0, 0.0
        e = np.empty(len(p))
        hr = BORROW / (365 * 24)
        for i in range(len(p)):
            if s[i] != side:
                if side:
                    c = qty * p[i] * (COST + (SHORT_EXTRA if side == -1 else 0))
                    cash += (qty * p[i] if side == 1 else -qty * p[i]) - c
                    side, qty = 0, 0.0
                if s[i]:
                    usd = cash * F
                    c = usd * (COST + (SHORT_EXTRA if s[i] == -1 else 0))
                    qty = usd / p[i]
                    cash += (-usd if s[i] == 1 else usd) - c
                    side = s[i]
                changes += 1
            if side == -1:
                cash -= qty * p[i] * hr
            e[i] = cash + side * qty * p[i] if side else cash
        eqs.append(pd.Series(e, index=px[coin].index))
    return pd.concat(eqs, axis=1).sum(axis=1), changes


def m(eq: pd.Series) -> dict:
    d = eq.resample("1D").last().dropna()
    r = d.pct_change().dropna()
    return dict(ret=float(eq.iloc[-1] / eq.iloc[0] - 1), dd=float((d / d.cummax() - 1).min()),
                sharpe=float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else 0.0)


def our_system(h: dict, start, end) -> pd.Series:
    import research_2026_11k as k11  # noqa: E402
    eqs = []
    for coin, w in COINS.items():
        hh = h[coin][(h[coin].index >= start) & (h[coin].index < end)]
        e, _ = k11.simulate(hh, base.daily_from_hourly(h[coin]), k11.REFS[2], w * 1000, k11.COST[coin], k11.APR[coin])
        eqs.append(e)
    return pd.concat(eqs, axis=1).ffill().bfill().sum(axis=1)


def main():
    say("# Investigación dic-2026 (2ª parte) — copiar cuentas rentables de Hyperliquid (segundo bot)")
    now = pd.Timestamp.now(tz="UTC").floor("h")
    t0 = now - pd.Timedelta(days=DAYS)
    mid = t0 + (now - t0) / 2
    say(f"Ventana {t0.date()} -> {now.date()} · elegir hasta {mid.date()} · probar después")
    h = {c: base.load_hourly(c, False) for c in COINS}
    idx = pd.date_range(t0, now, freq="1h")
    px = {c: h[c]["close"].reindex(idx).ffill().bfill() for c in COINS}

    load_cache()
    lb = leaderboard()
    say(f"Ranking: {len(lb)} cuentas")
    pool = lb[(lb.value >= 25_000) & (lb.vlm_month >= 5e5) & (lb.vlm_month <= 3e8)]
    say(f"Grupo (valor >= 25 k$, volumen mensual 0.5-300 M$): {len(pool)} cuentas")
    pool = pool.sample(n=min(POOL_MAX, len(pool)), random_state=SEED)

    rows, ok = [], 0
    ms0, ms1 = int(t0.timestamp() * 1000), int(now.timestamp() * 1000)
    for n, addr in enumerate(pool.addr, 1):
        fl, reached = fills(addr, ms0, ms1)
        if not reached or len(fl) < 4:
            rows.append(dict(addr=addr, estado="sin historial completo" if not reached else "casi sin BTC/ETH"))
            continue
        sig = {}
        for c in COINS:
            p = position_path(fl, c, idx)
            big = p.abs().max()
            sig[c] = pd.Series(np.where(p.abs() >= MIN_FRAC * big, np.sign(p), 0) if big > 0 else 0, index=idx)
        eq, ch = copy_equity(sig, px)
        tr = eq[eq.index < mid]
        te = eq[eq.index >= mid]
        a, b = m(tr), m(te / te.iloc[0])
        ch_tr = int((pd.concat([sig[c][sig[c].index < mid].diff().abs() > 0 for c in COINS], axis=1)).sum().sum())
        rows.append(dict(addr=addr, estado="ok", cambios_eleccion=ch_tr, ret_e=a["ret"], dd_e=a["dd"], sh_e=a["sharpe"],
                         ret_p=b["ret"], dd_p=b["dd"], sh_p=b["sharpe"], _eq=eq))
        ok += 1
        if n % 20 == 0:
            say(f"  ... {n}/{len(pool)} cuentas leídas ({ok} con historial útil)")
    df = pd.DataFrame(rows)
    say(f"Cuentas con historial útil: {ok} de {len(pool)}")
    if ok == 0:
        (OUT / "research_2026_12b.txt").write_text("\n".join(lines) + "\n")
        return
    good = df[df.estado == "ok"].copy()
    elig = good[(good.cambios_eleccion >= MIN_CHANGES) & (good.dd_e > MAX_DD) & (good.ret_e > 0)]
    sel = elig.sort_values("sh_e", ascending=False).head(TOP)
    say(f"Pasan el filtro de elección: {len(elig)} · elegidas: {len(sel)}")

    say("\n## Las elegidas (con datos de la 1ª mitad) y lo que hicieron después")
    say(f"{'cuenta':14s} {'cambios':>7s} {'ret elegir':>10s} {'Sharpe':>6s} | {'ret probar':>10s} {'caída':>7s} {'Sharpe':>6s}")
    for r in sel.itertuples():
        say(f"{r.addr[:6]}…{r.addr[-4:]}   {int(r.cambios_eleccion):7d} {r.ret_e:+10.1%} {r.sh_e:6.2f} | {r.ret_p:+10.1%} "
            f"{r.dd_p:+7.1%} {r.sh_p:6.2f}")

    say("\n## Contraste: ¿la 1ª mitad predice la 2ª? (todas las cuentas útiles)")
    if len(good) > 5:
        say(f"Correlación de rangos Sharpe elegir vs probar: {good.sh_e.astype(float).rank().corr(good.sh_p.astype(float).rank()):+.2f} "
            "(0 = la historia no dice nada)")
        q = good.sh_e.rank(pct=True)
        say(f"Retorno medio al probar · mejor cuarto en elegir: {good[q >= 0.75].ret_p.mean():+.1%} · "
            f"peor cuarto: {good[q <= 0.25].ret_p.mean():+.1%} · todas: {good.ret_p.mean():+.1%}")

    if len(sel):
        cp = pd.concat([x[x.index >= mid] / x[x.index >= mid].iloc[0] for x in sel._eq], axis=1).mean(axis=1)
        ours = our_system(h, mid, now + pd.Timedelta(hours=1))
        ours = ours / ours.iloc[0]
        hold = sum(w * px[c][px[c].index >= mid] / px[c][px[c].index >= mid].iloc[0] for c, w in COINS.items())
        q2 = mid + (now - mid) / 2
        say("\n## Periodo de prueba (fuera de muestra)")
        say(f"{'':28s} {'retorno':>8s} {'caída':>7s} {'Sharpe':>6s} | 1er cuarto | 2º cuarto")
        res = {}
        for name, e in (("cartera copiadora (10)", cp), ("nuestro sistema BTC/ETH", ours), ("comprar y mantener", hold)):
            a = m(e)
            c1, c2 = m(e[e.index < q2] / e[e.index < q2].iloc[0]), m(e[e.index >= q2] / e[e.index >= q2].iloc[0])
            res[name] = (a, c1, c2)
            say(f"{name:28s} {a['ret']:+8.1%} {a['dd']:+7.1%} {a['sharpe']:6.2f} | {c1['ret']:+7.1%} {c1['sharpe']:5.2f}"
                f" | {c2['ret']:+7.1%} {c2['sharpe']:5.2f}")
        dr = pd.concat([cp.resample("1D").last().pct_change(), ours.resample("1D").last().pct_change()], axis=1).dropna()
        corr = float(dr.corr().iloc[0, 1]) if len(dr) > 10 else float("nan")
        say(f"Correlación diaria copiadora vs nuestro sistema: {corr:+.2f}")
        cpy, our = res["cartera copiadora (10)"], res["nuestro sistema BTC/ETH"]
        def cond(i):
            return cpy[i]["ret"] > 0 and (cpy[i]["sharpe"] > our[i]["sharpe"] or (corr < 0.3 and cpy[i]["sharpe"] > 0.5))
        verdict = cond(0) and cond(1) and cond(2)
        say(f"\nVEREDICTO: {'PASA' if verdict else 'NO PASA'} (completo {'sí' if cond(0) else 'no'}, "
            f"1er cuarto {'sí' if cond(1) else 'no'}, 2º cuarto {'sí' if cond(2) else 'no'})")
    OUT.mkdir(exist_ok=True)
    df.drop(columns=["_eq"], errors="ignore").to_csv(OUT / "research_2026_12b.csv", index=False)
    (OUT / "research_2026_12b.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    try:
        main()
    finally:
        save_cache()
        OUT.mkdir(exist_ok=True)
        (OUT / "research_2026_12b.txt").write_text("\n".join(lines) + "\n")
