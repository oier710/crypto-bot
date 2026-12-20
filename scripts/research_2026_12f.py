"""Comprobación (2026-12-20): ¿responden Kraken y Bitstamp desde GitHub Actions para BTC/ETH/ARB?
Motivo: el 19-dic Coinbase dio 503 durante una hora y el bot falló 5 veces seguidas. Se va a añadir respaldo de precios
(Coinbase -> Kraken -> Bitstamp). Aquí solo se leen los precios de los tres para ver que los formatos y pares funcionan.
Salida: results/research_2026_12f.txt"""
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "results"
KR = {"BTC": "XBTUSD", "ETH": "ETHUSD", "ARB": "ARBUSD"}
lines = []
for c in ("BTC", "ETH", "ARB"):
    row = [c]
    try:
        row.append(f"Coinbase {float(requests.get(f'https://api.exchange.coinbase.com/products/{c}-USD/ticker', timeout=15, headers={'User-Agent': 'crypto-bot/0.2'}).json()['price']):.4f}")
    except Exception as e:  # noqa: BLE001
        row.append(f"Coinbase ERROR {e}")
    try:
        j = requests.get("https://api.kraken.com/0/public/Ticker", params={"pair": KR[c]}, timeout=15).json()
        row.append(f"Kraken {float(next(iter(j['result'].values()))['c'][0]):.4f}" if not j.get("error") else f"Kraken ERROR {j['error']}")
    except Exception as e:  # noqa: BLE001
        row.append(f"Kraken ERROR {e}")
    try:
        r = requests.get(f"https://www.bitstamp.net/api/v2/ticker/{c.lower()}usd/", timeout=15)
        row.append(f"Bitstamp {float(r.json()['last']):.4f}" if r.ok else f"Bitstamp ERROR {r.status_code}")
    except Exception as e:  # noqa: BLE001
        row.append(f"Bitstamp ERROR {e}")
    lines.append(" | ".join(row))
    print(lines[-1])
OUT.mkdir(exist_ok=True)
(OUT / "research_2026_12f.txt").write_text("\n".join(lines) + "\n")
