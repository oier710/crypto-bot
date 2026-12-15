"""Investigación dic-2026 (3ª parte): POLYMARKET — ¿hay reglas sencillas con ventaja? (estrategia secundaria aparte)

Idea de Oier (2026-12-15): buscar otras formas de generar, p. ej. Polymarket, como estrategia secundaria sin relación
con el bot de cripto. Para Oier (residente en EE. UU.) la vía legal es Polymarket US (regulado, con verificación,
API para bots). Aquí solo se LEEN datos públicos del Polymarket internacional (mismo tipo de mercados) para estudiar.

Diseño (fijado ANTES de ver resultados):
  Mercados: binarios (2 resultados) cerrados y resueltos (precio final 1/0), con volumen >= 50 k$, que se cerraron en
  los últimos ~2 años. Precio: historial (velas de 3 h) de la data-api v2 del resultado 0 (el otro = 1 - p; ignora el diferencial).
  1) CALIBRACIÓN: a 24 h y a 7 días del cierre, por tramos de precio, ¿con qué frecuencia gana de verdad el resultado?
     (si los favoritos ganan más de lo que dice su precio, hay ventaja en comprarlos; los improbables al revés).
  2) REGLAS (cada mercado, ambos resultados; se compra el que cumple; se mantiene hasta la resolución):
     R1 favorito a 24 h: precio entre 0.85 y 0.97.
     R2 favorito a 7 días: precio entre 0.80 y 0.95.
     R3 favorito claro a 7 días: precio entre 0.90 y 0.97 (= vender el improbable a 0.03-0.10).
     R4 control: el resultado que esté entre 0.40 y 0.60 a 7 días (debería dar ~0 menos costes).
  Costes: dos escenarios. "Tomador": comisión de Polymarket US 0.11·p·(1-p) por contrato (2.75 ¢ a 50 ¢) + 0.5 ¢
  de deslizamiento. "Creador" (orden límite): sin comisión ni deslizamiento (optimista: supone que siempre se llena).
Criterio (fijado antes): una regla PASA si con costes de TOMADOR su retorno medio por operación es > 0 en las dos
mitades del tiempo y en >= 2 de 3 tercios, con t > 2 en el total, y la peor racha (con apuestas fijas de 10 $) no se
come más de 50 apuestas.
Salida: results/research_2026_12c.txt y .csv (+ caché de precios research_2026_12c_cache.csv)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = Path(__file__).resolve().parent.parent / "results"
GAMMA = "https://gamma-api.polymarket.com/markets"
HIST = "https://data-api.polymarket.com/v2/prices-history"
MIN_VOL, DAYS_BACK, MAX_MARKETS = 50_000, 730, 2000
CACHE_FILE = OUT / "research_2026_12c_cache.csv"
RULES = {
    "R1 favorito a 24 h (0.85-0.97)": (24, 0.85, 0.97),
    "R2 favorito a 7 días (0.80-0.95)": (168, 0.80, 0.95),
    "R3 favorito claro a 7 días (0.90-0.97)": (168, 0.90, 0.97),
    "R4 control a 7 días (0.40-0.60)": (168, 0.40, 0.60),
}
UA = {"User-Agent": "Mozilla/5.0"}
lines: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    lines.append(s)


def get(url, params, tries=4):
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=60)
            if r.status_code == 429:
                time.sleep(5 * (k + 1))
                continue
            if 400 <= r.status_code < 500:
                say(f"  {r.status_code} en {url}: {r.text[:200]}")
                return None
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (k + 1))
    say(f"  fallo en {url}: {last}")
    return None


def jl(x):
    if isinstance(x, list):
        return x
    try:
        return json.loads(x)
    except Exception:  # noqa: BLE001
        return []


def list_markets() -> pd.DataFrame:
    since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=DAYS_BACK)).strftime("%Y-%m-%d")
    rows, offset = [], 0
    while len(rows) < 20000:
        j = get(GAMMA, {"closed": "true", "limit": 500, "offset": offset, "order": "volumeNum", "ascending": "false",
                        "end_date_min": since, "volume_num_min": MIN_VOL})
        if not j or not isinstance(j, list):
            break
        if offset == 0:
            say(f"Ejemplo de mercado (claves): {sorted(j[0].keys())[:40]}")
        for m in j:
            outs, prices, toks = jl(m.get("outcomes")), jl(m.get("outcomePrices")), jl(m.get("clobTokenIds"))
            if len(outs) != 2 or len(prices) != 2 or len(toks) != 2:
                continue
            try:
                p = [float(x) for x in prices]
            except Exception:  # noqa: BLE001
                continue
            if sorted(p) != [0.0, 1.0]:
                continue                                     # no resuelto limpio
            end = m.get("closedTime") or m.get("endDate")
            vol = float(m.get("volumeNum") or m.get("volume") or 0)
            if vol < MIN_VOL or not end:
                continue
            cat = m.get("category") or ""
            if not cat:
                ev = m.get("events") or []
                if ev and isinstance(ev, list):
                    cat = ev[0].get("category") or ev[0].get("seriesSlug") or ""
            rows.append(dict(id=m.get("id"), q=(m.get("question") or "")[:80], end=pd.to_datetime(end, utc=True),
                             vol=vol, tok0=toks[0], tok1=toks[1], win0=int(p[0] == 1.0), cat=str(cat)[:20]))
        offset += len(j)
        time.sleep(0.3)
    df = pd.DataFrame(rows).drop_duplicates("id")
    return df


def load_cache() -> dict:
    if not CACHE_FILE.exists():
        return {}
    c = pd.read_csv(CACHE_FILE, dtype={"tok": str})
    return {(r.tok, int(r.h)): (None if pd.isna(r.p) else float(r.p)) for r in c.itertuples()}


def prices(tok: str, end: pd.Timestamp, cache: dict) -> dict:
    """Precio del resultado 0 a 168 h y a 24 h del cierre, con una sola consulta (el resultado 1 = 1 - p)."""
    if (tok, 24) in cache and (tok, 168) in cache:
        return {h: cache[(tok, h)] for h in (24, 168)}
    t24, t168 = (int((end - pd.Timedelta(hours=h)).timestamp()) for h in (24, 168))
    j = get(HIST, {"token_id": tok, "start": t168 - 12 * 3600, "end": t24 + 1, "bucket_seconds": 10800})
    time.sleep(0.1)
    hist = [(int(x["timestamp"]), float(x["price"])) for x in ((j or {}).get("data") or [])]
    out = {}
    for h, t in ((24, t24), (168, t168)):
        pts = [pp for tt, pp in hist if t - 12 * 3600 <= tt <= t]
        out[h] = pts[-1] if pts else None
        cache[(tok, h)] = out[h]
    return out


def save_cache(cache: dict):
    OUT.mkdir(exist_ok=True)
    pd.DataFrame([dict(tok=k[0], h=k[1], p=v) for k, v in cache.items()]).to_csv(CACHE_FILE, index=False)


def net_return(p: float, win: int, taker: bool) -> float:
    cost = p + (0.11 * p * (1 - p) + 0.005 if taker else 0.0)
    return (win - cost) / cost


def evaluate(name: str, tr: pd.DataFrame, rows: list):
    if tr.empty:
        say(f"\n### {name}: sin operaciones")
        return
    tr = tr.sort_values("end")
    say(f"\n### {name}: {len(tr)} operaciones · aciertos {tr.win.mean():.1%} · precio medio {tr.p.mean():.3f}")
    for cost in ("tomador", "creador"):
        r = tr[f"r_{cost}"]
        t = r.mean() / (r.std() / np.sqrt(len(r))) if r.std() > 0 else 0.0
        pnl = (10 * r).cumsum()
        worst = float((pnl - pnl.cummax()).min()) / 10
        n = len(tr)
        halves = [r.iloc[: n // 2].mean(), r.iloc[n // 2:].mean()]
        thirds = [r.iloc[k * n // 3:(k + 1) * n // 3].mean() for k in range(3)]
        ok = all(h > 0 for h in halves) and sum(x > 0 for x in thirds) >= 2 and t > 2 and worst > -50
        say(f"  {cost:8s}: retorno medio {r.mean():+.2%} por operación (t {t:+.1f}) · mitades {halves[0]:+.2%} / "
            f"{halves[1]:+.2%} · tercios {' / '.join(f'{x:+.2%}' for x in thirds)} · peor racha {worst:.1f} apuestas"
            + (f" -> {'PASA' if ok else 'no pasa'}" if cost == "tomador" else ""))
        rows.append(dict(regla=name, costes=cost, n=n, aciertos=tr.win.mean(), ret_medio=r.mean(), t=t,
                         mitad1=halves[0], mitad2=halves[1], peor_racha=worst, pasa=ok if cost == "tomador" else None))
    by = tr.groupby("cat")["r_tomador"].agg(["count", "mean"]).sort_values("count", ascending=False).head(6)
    if len(by) > 1:
        say("  por categoría (tomador): " + " · ".join(f"{c or '?'} {int(n)} ops {m:+.2%}" for c, (n, m) in by.iterrows()))


def main():
    say("# Investigación dic-2026 (3ª parte) — Polymarket: ¿reglas sencillas con ventaja?")
    mk = list_markets()
    say(f"Mercados binarios resueltos con volumen >= {MIN_VOL:,} $ (últimos {DAYS_BACK} días): {len(mk)}")
    if mk.empty:
        return
    mk = mk.sort_values("vol", ascending=False).head(MAX_MARKETS)
    say(f"Se usan los {len(mk)} de más volumen · {mk.end.min().date()} -> {mk.end.max().date()}")
    cache = load_cache()
    obs = []
    try:
        for n, m in enumerate(mk.itertuples(), 1):
            pr = prices(str(m.tok0), m.end, cache)
            for hours in (24, 168):
                p0 = pr[hours]
                if p0 is None or not (0.0 < p0 < 1.0):
                    continue
                for side, p in ((0, p0), (1, 1.0 - p0)):
                    win = m.win0 if side == 0 else 1 - m.win0
                    obs.append(dict(id=m.id, end=m.end, cat=m.cat, h=hours, p=p, win=win))
            if n == 25 and not obs:
                say("Ningún precio en los primeros 25 mercados: se aborta para revisar la API.")
                break
            if n % 250 == 0:
                say(f"  ... {n}/{len(mk)} mercados")
                save_cache(cache)
    finally:
        save_cache(cache)
    ob = pd.DataFrame(obs)
    say(f"Observaciones de precio útiles: {len(ob)}")
    if ob.empty:
        return
    ob["r_tomador"] = [net_return(p, w, True) for p, w in zip(ob.p, ob.win)]
    ob["r_creador"] = [net_return(p, w, False) for p, w in zip(ob.p, ob.win)]

    say("\n## 1. Calibración: precio frente a frecuencia real de acierto")
    bins = [0, .05, .10, .20, .30, .40, .50, .60, .70, .80, .85, .90, .95, .97, 1.0]
    for hours in (24, 168):
        o = ob[ob.h == hours].copy()
        o["tramo"] = pd.cut(o.p, bins)
        g = o.groupby("tramo", observed=True).agg(n=("win", "size"), precio=("p", "mean"), gana=("win", "mean"))
        say(f"\nA {hours // 24 if hours >= 48 else hours} {'días' if hours >= 48 else 'h'} del cierre:")
        say(f"{'tramo':14s} {'n':>6s} {'precio medio':>12s} {'gana de verdad':>15s} {'diferencia':>10s}")
        for idx, r in g.iterrows():
            say(f"{str(idx):14s} {int(r.n):6d} {r.precio:12.3f} {r.gana:15.3f} {r.gana - r.precio:+10.3f}")

    say("\n## 2. Reglas (se mantiene hasta la resolución)")
    rows: list = []
    for name, (hours, lo, hi) in RULES.items():
        tr = ob[(ob.h == hours) & (ob.p >= lo) & (ob.p <= hi)].drop_duplicates("id")
        evaluate(name, tr, rows)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "research_2026_12c.csv", index=False)


if __name__ == "__main__":
    try:
        main()
    finally:
        OUT.mkdir(exist_ok=True)
        (OUT / "research_2026_12c.txt").write_text("\n".join(lines) + "\n")
