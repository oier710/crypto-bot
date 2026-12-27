"""Prueba de la v3 (parciales + reentrada en máximo nuevo) con una cadena FALSA.

No toca la red ni firma nada: sustituye Chain, precios y señales por versiones simuladas y recorre
escenarios completos (adopción de las posiciones abiertas de la v2, parciales, stop a entrada,
reentrada, stop, cambio de señal, cortos con recorte parcial).

    python tests/test_onchain_v3.py
"""
from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from bot import onchain as oc  # noqa: E402
_PROD_TRAIL = oc.TRAIL_ATR
_PROD_WEIGHTS, _PROD_FRACTION, _PROD_SYMBOLS = dict(oc.WEIGHTS), oc.POSITION_FRACTION, oc.SYMBOLS
oc.POSITION_FRACTION = 0.75  # los bloques 1-35 están calculados con 0.75 (producción: ver bloque 36)
oc.TRAIL_ATR = 3.0  # las pruebas del mecanismo están calculadas con 3 ATR (producción: ver bloque 32)
import logging  # noqa: E402

for h in list(logging.getLogger().handlers):  # no escribir en logs/onchain.log real
    if isinstance(h, logging.FileHandler):
        logging.getLogger().removeHandler(h)

P = {"ETH": 2495.0, "BTC": 82774.0, "ARB": 0.30}
SIG = {"ETH": 1, "BTC": 1, "ARB": 0}
ATR = {"ETH": 90.0, "BTC": 2264.0, "ARB": 0.02}
COST = 0.001
PRICE = {oc.USDC: lambda: 1.0, oc.WETH: lambda: P["ETH"], oc.WBTC: lambda: P["BTC"], oc.ARB: lambda: P["ARB"]}
DEBTKEY = {oc.WETH: "debt_ETH", oc.WBTC: "debt_BTC", oc.ARB: "debt_ARB"}


class FakeChain:
    address = "0xFAKE"
    dolo_available = True      # simula Dolomite caído
    dolo_blind = 0.0           # simula Dolomite ilegible con USDC en espera (modo solo stops)
    withdraw_fails = False     # simula que Dolomite no deja retirar USDC (liquidez al 100 % / pausa)
    closing = ()               # monedas cuyo mercado de Dolomite se está cerrando

    def __init__(self, dry_run=False):
        self.dry_run = False
        self.b = FakeChain.state
        self.b.setdefault("dUSDC", 0.0)
        self.dolo_ok = FakeChain.dolo_available
        self.dolo_blind = FakeChain.dolo_blind
        self.dolo_closing = set(FakeChain.closing)
        self.dolo_margin_ratio = 0.15
        self.dolo_min_borrow_usd = 0.0

    def balances(self):
        return dict(self.b)

    def bal(self, token, who=None):
        return self.b[token]

    dex_factor = {}            # {moneda: factor} para simular que Uniswap cotiza distinto que Coinbase

    def dex_price(self, coin, ref_px):
        return ref_px * FakeChain.dex_factor.get(coin, 0.999)

    def _debt(self, venue):
        return sum(self.b[f"debt_{c}"] * P[c] for c in ("ETH", "BTC", "ARB") if oc.SHORT_VENUE.get(c, "aave") == venue)

    def health_factor(self):
        debt = self._debt("aave")
        return 1e9 if debt <= 0 else self.b["aUSDC"] * oc.LIQ_THRESHOLD / debt

    # ---- Dolomite simulado (cuenta aislada: dUSDC garantía; deudas de las monedas con venue dolomite) ----
    def dolo_health(self):
        debt = self._debt("dolomite")
        return 1e9 if debt <= 0 else self.b["dUSDC"] / (debt * (1 + self.dolo_margin_ratio))

    def dolo_deposit_usdc(self, usd):
        assert self.dolo_ok, "Dolomite caído"
        assert usd <= self.b[oc.USDC] + 1e-9, f"Dolomite revierte: depósito {usd:.2f} > wallet {self.b[oc.USDC]:.2f}"
        self.b[oc.USDC] -= usd
        self.b["dUSDC"] += usd

    def dolo_withdraw_usdc(self, usd):
        assert self.dolo_ok, "Dolomite caído"
        if FakeChain.withdraw_fails:
            raise RuntimeError("Dolomite revierte: sin liquidez de USDC")
        usd = self.b["dUSDC"] if usd is None else min(usd, self.b["dUSDC"])
        debt = self._debt("dolomite")
        if debt > 0 and (self.b["dUSDC"] - usd) < debt * (1 + self.dolo_margin_ratio):
            raise RuntimeError(f"Dolomite revierte: retiro {usd:.2f} dejaría la cuenta liquidable")
        self.b["dUSDC"] -= usd
        self.b[oc.USDC] += usd

    def dolo_borrow(self, token, amount):
        assert self.dolo_ok
        k = DEBTKEY[token]
        assert oc.SHORT_VENUE.get(k[5:], "aave") == "dolomite", f"{k} no va por Dolomite"
        q = amount / 10 ** oc.DECIMALS[token]
        if self.b["dUSDC"] < (self._debt("dolomite") + q * PRICE[token]()) * (1 + self.dolo_margin_ratio):
            raise RuntimeError("Dolomite revierte: garantía insuficiente para el préstamo")
        self.b[k] += q
        self.b[token] += q

    def dolo_repay(self, token, amount):
        k = DEBTKEY[token]
        q = min(amount / 10 ** oc.DECIMALS[token], self.b[k], self.b[token])
        self.b[k] -= q
        self.b[token] -= q

    def dolo_repay_all(self, token):
        k = DEBTKEY[token]
        q = min(self.b[k], self.b[token])
        self.b[k] -= q
        self.b[token] -= q

    def _move(self, tin, tout, amt_in_tokens):
        assert self.b[tin] >= amt_in_tokens - 1e-12, f"saldo insuficiente {tin[:6]} {self.b[tin]} < {amt_in_tokens}"
        usd = amt_in_tokens * PRICE[tin]()
        out = usd * (1 - COST) / PRICE[tout]()
        self.b[tin] -= amt_in_tokens
        self.b[tout] += out
        return out

    gas_fails = False

    def buy_gas_eth(self, usd):
        if FakeChain.gas_fails:
            raise RuntimeError("swap de gas revertido (simulado)")
        assert self.b[oc.USDC] >= usd - 1e-9, "sin USDC para el gas"
        self.b[oc.USDC] -= usd
        eth = usd * (1 - COST) / P["ETH"]
        self.b["ETH_native"] += eth
        return int(eth * 1e18)

    def swap_exact_in(self, hops, amount_in):
        tin, tout = hops[0][0], hops[-1][2]
        out = self._move(tin, tout, amount_in / 10 ** oc.DECIMALS[tin])
        return int(out * 10 ** oc.DECIMALS[tout])

    def swap_exact_out(self, hops, amount_out):
        tin, tout = hops[0][0], hops[-1][2]
        want = amount_out / 10 ** oc.DECIMALS[tout]
        need = want * PRICE[tout]() / (1 - COST) / PRICE[tin]()
        self._move(tin, tout, need)
        return int(need * 10 ** oc.DECIMALS[tin])

    def aave_supply_usdc(self, usd):
        usd = min(usd, self.b[oc.USDC])
        self.b[oc.USDC] -= usd
        self.b["aUSDC"] += usd

    def aave_withdraw_usdc(self, usd):
        usd = self.b["aUSDC"] if usd is None else min(usd, self.b["aUSDC"])
        debt = self._debt("aave")
        if debt > 0 and (self.b["aUSDC"] - usd) * oc.LIQ_THRESHOLD / debt < 1.0:
            raise RuntimeError(f"Aave revierte: retiro {usd:.2f} dejaría HF < 1")
        self.b["aUSDC"] -= usd
        self.b[oc.USDC] += usd

    def aave_borrow(self, token, amount):
        k = DEBTKEY[token]
        assert oc.SHORT_VENUE.get(k[5:], "aave") == "aave", f"{k} no va por Aave"
        q = amount / 10 ** oc.DECIMALS[token]
        self.b[k] += q
        self.b[token] += q

    def aave_repay(self, token, amount):
        k = DEBTKEY[token]
        q = min(amount / 10 ** oc.DECIMALS[token], self.b[k], self.b[token])
        self.b[k] -= q
        self.b[token] -= q

    def aave_repay_all(self, token):
        k = DEBTKEY[token]
        q = min(self.b[k], self.b[token])
        self.b[k] -= q
        self.b[token] -= q


def fake_daily(c):
    return pd.DataFrame({"close": [P[c]] * 5})


oc.Chain = FakeChain
oc.SYMBOLS = ("BTC", "ETH")       # los bloques 1-16 son de la v3 con dos monedas; ARB se prueba en 17 y 21-23
oc.WEIGHTS = {}                   # partes iguales (como antes); los pesos reales se prueban en el bloque 21
REAL_VENUE = dict(oc.SHORT_VENUE)
oc.SHORT_VENUE = {"BTC": "aave", "ETH": "aave", "ARB": "dolomite"}   # bloques 1-24: camino Aave (respaldo) + ARB en Dolomite
_REAL_SPOT = oc.spot   # la función real, para probar el respaldo de precios (bloque 35)
oc.spot = lambda s: P[s]
oc.PX_RETRY_SECONDS = 0
oc.coinbase_daily = fake_daily
oc.trend_ema = types.SimpleNamespace(signals=lambda df, **k: pd.Series([SIG[c] for c in SIG if P[c] == df.close.iloc[-1]][:1] * len(df)))
oc.indicators = types.SimpleNamespace(atr=lambda df, n: pd.Series([[ATR[c] for c in ATR if P[c] == df.close.iloc[-1]][0]] * len(df)))

tmp = Path(tempfile.mkdtemp())
oc.STATE_FILE, oc.TRADES_FILE, oc.EQUITY_FILE = tmp / "state.json", tmp / "trades.csv", tmp / "equity.csv"
oc.ACCUM_FILE = tmp / "accum.csv"
oc.PNL_FILE = tmp / "pnl.csv"


def pnl_rows():
    if not oc.PNL_FILE.exists():
        return []
    import csv
    return list(csv.DictReader(oc.PNL_FILE.open()))
oc.TRADES_FILE.write_text("time,coin,side,usd,price,reason\n"
                          "2026-09-26T21:47:46+00:00,BTC,BUY,43.39,84136.07,señal +1\n"
                          "2026-10-08T15:26:05+00:00,ETH,SELL,39.72,2461.76,stop\n"
                          "2026-10-09T00:06:33+00:00,ETH,BUY,41.47,2477.55,señal +1\n")
today = pd.Timestamp.now(tz="UTC").date().isoformat()
oc.save_state({"peak_equity": 117.9, "day": today, "day_start_equity": 111.2, "halted": False, "halt_reason": "",
               "stops": {"BTC": 79109.64303059799, "ETH": 2290.9282014921605}, "last_signal_day": today,
               "gaps": 4, "stopped_today": {}})
FakeChain.state = {"ETH_native": 0.0015, oc.USDC: 27.07, oc.WETH: 0.016754, oc.WBTC: 0.000515, oc.ARB: 0.0,
                   "aUSDC": 0.0, "debt_ETH": 0.0, "debt_BTC": 0.0, "debt_ARB": 0.0, "dUSDC": 0.0}

fails = []


def check(cond, msg):
    print(("  OK  " if cond else "  FALLO ") + msg)
    if not cond:
        fails.append(msg)


def run(eth=None, btc=None, daily=False):
    if eth is not None:
        P["ETH"] = eth
    if btc is not None:
        P["BTC"] = btc
    oc.run_cycle(dry_run=False, signals=daily)
    return oc.load_state()


def eth_qty():
    return FakeChain.state[oc.WETH]


print("\n== 1. Adopción de las posiciones abiertas (v2 -> v3)")
st = run()
pe = st["pos"]["ETH"]
check(abs(pe["entry"] - 2477.55) < 0.01, f"ETH entrada adoptada 2477.55 (es {pe['entry']:.2f})")
check(abs(pe["atr"] - (2477.55 - 2290.928) / 2) < 0.01, f"ETH ATR reconstruido {pe['atr']:.2f}")
check(abs(st["pos"]["BTC"]["entry"] - 84136.07) < 0.01, "BTC entrada adoptada 84136.07")
q0 = eth_qty()
lvl1 = pe["ref"] + 1.5 * pe["atr"]
lvl2 = pe["ref"] + 3.0 * pe["atr"]
print(f"  niveles ETH: parcial1 {lvl1:.2f}  parcial2 {lvl2:.2f}")

print("\n== 2. Precio sube sin llegar al nivel: nada")
st = run(eth=lvl1 - 5)
check(abs(eth_qty() - q0) < 1e-9, "sin operaciones")

print("\n== 3. Parcial 1 + stop a entrada")
st = run(eth=lvl1 + 1)
check(abs(eth_qty() - q0 * 2 / 3) / q0 < 0.01, f"queda 2/3 de ETH ({eth_qty():.6f} de {q0:.6f})")
be = 2477.55 * 1.002
check(abs(st["stops"]["ETH"] - be) < 0.01, f"stop ETH sube a entrada {be:.2f} (es {st['stops']['ETH']:.2f})")
check(st["pos"]["ETH"]["pt_done"] == 1, "pt_done = 1")
r = pnl_rows()
exp = q0 / 3 * (lvl1 + 1 - 2477.55)
check(len(r) == 1 and r[0]["evento"] == "parcial 1" and abs(float(r[0]["bruto_usd"]) - exp) < 0.02,
      f"P&L apuntado: parcial 1 bruto {r[0]['bruto_usd'] if r else '-'} (esperado {exp:.2f})")
check(float(r[0]["neto_usd"]) < float(r[0]["bruto_usd"]), "neto descuenta costes")

print("\n== 4. Ciclo diario con señal +1: NO recompra lo vendido (no redimensiona)")
st = run(daily=True)
check(abs(eth_qty() - q0 * 2 / 3) / q0 < 0.01, "sigue en 2/3 tras el ciclo diario")
check(st["pos"]["ETH"]["atr_today"] == ATR["ETH"], "ATR del día guardado para la reentrada")

print("\n== 5. Parcial 2")
st = run(eth=lvl2 + 1)
check(abs(eth_qty() - q0 / 3) / q0 < 0.01, f"queda 1/3 ({eth_qty():.6f})")
peak = lvl2 + 1

print("\n== 6. Corrección < 1 ATR y máximo nuevo: NO recompra")
run(eth=peak - 0.5 * pe["atr"])
st = run(eth=peak + 5)
check(abs(eth_qty() - q0 / 3) / q0 < 0.01, "sin recompra (corrección insuficiente)")
peak = peak + 5

print("\n== 7. Corrección >= 1 ATR y máximo nuevo: RECOMPRA y stop sube")
run(eth=peak - 1.1 * pe["atr"])
check(abs(eth_qty() - q0 / 3) / q0 < 0.01, "en la corrección no hace nada")
px = peak + 2
st = run(eth=px)
check(abs(eth_qty() - q0) / q0 < 0.01, f"posición completa otra vez ({eth_qty():.6f})")
exp_stop = px - 1.5 * ATR["ETH"]
check(abs(st["stops"]["ETH"] - exp_stop) < 0.01, f"stop = precio - 1.5 ATR = {exp_stop:.2f} (es {st['stops']['ETH']:.2f})")
check(st["pos"]["ETH"]["ref"] == px and st["pos"]["ETH"]["pt_done"] == 0, "parciales recalculados desde la recompra")

print("\n== 8. Stop: cierra todo, no reentra el mismo día, sí al día siguiente")
st = run(eth=exp_stop - 1)
check(eth_qty() * P["ETH"] < 1, "ETH vendido")
check("ETH" not in st["stops"] and "ETH" not in st.get("pos", {}), "stop y posición borrados")
st = run(daily=True)
check(eth_qty() * P["ETH"] < 1, "mismo día: no reentra")
s = oc.load_state()
s["stopped_today"] = {}
s["last_signal_day"] = None
oc.save_state(s)
st = run(daily=True)
check(eth_qty() * P["ETH"] > 30, f"día siguiente: reentra ({eth_qty() * P['ETH']:.2f}$)")
check(st["pos"]["ETH"]["entry"] == P["ETH"] and st["pos"]["ETH"]["pt_done"] == 0, "nueva operación con datos v3")

r = pnl_rows()
check(r[-1]["evento"] == "stop" and abs(float(r[-1]["total_usd"]) - sum(float(x["neto_usd"]) for x in r)) < 0.02,
      f"stop apuntado y total acumulado cuadra ({r[-1]['total_usd']})")
check(abs(float(r[-1]["operacion_usd"]) - sum(float(x["neto_usd"]) for x in r)) < 0.02,
      "resultado de la operación completa = parciales + recompra + stop")

print("\n== 9. Cambio de señal a -1 en ETH: cierra el largo y abre corto")
SIG["ETH"] = -1
st = run(daily=True)
check(FakeChain.state["debt_ETH"] > 0, f"corto abierto (deuda {FakeChain.state['debt_ETH']:.5f} ETH)")
ps = st["pos"]["ETH"]
check(ps["side"] == -1, "posición v3 corta")
check(st["stops"]["ETH"] > P["ETH"], "stop del corto por encima")
d0 = FakeChain.state["debt_ETH"]

print("\n== 10. Corto: parcial al bajar 1.5 ATR, stop a entrada, y cierre en el stop")
st = run(eth=ps["ref"] - 1.5 * ps["atr"] - 1)
check(abs(FakeChain.state["debt_ETH"] - d0 * 2 / 3) / d0 < 0.02, f"deuda baja a 2/3 ({FakeChain.state['debt_ETH']:.5f})")
check(abs(st["stops"]["ETH"] - ps["entry"] * 0.998) < 0.01, "stop del corto baja a entrada")
r = pnl_rows()
check(r[-1]["lado"] == "corto" and r[-1]["evento"] == "parcial 1" and float(r[-1]["bruto_usd"]) > 0,
      f"parcial del corto apuntada con ganancia bruta {r[-1]['bruto_usd']}")
st = run(eth=ps["entry"] * 0.998 + 1)
check(FakeChain.state["debt_ETH"] < 1e-9, "corto cerrado en el stop a entrada")
check("ETH" not in st.get("pos", {}), "posición borrada")

print("\n== 11. BTC sigue intacto durante todo")
check(abs(FakeChain.state[oc.WBTC] - 0.000515) < 1e-9, "BTC sin tocar")

print("\n== 11b. Corto de tamaño máximo (HF 1.5): el cierre por stop funciona (por tramos)")
SIG["ETH"] = -1
P["ETH"] = 2500.0
FakeChain.state.update({oc.USDC: 27.0, oc.WETH: 0.0, "aUSDC": 0.0, "debt_ETH": 0.0})
eq0, _ = oc.portfolio(FakeChain(), P)
s = oc.load_state()
s.update(stopped_today={}, last_signal_day=None, peak_equity=eq0, day_start_equity=eq0, halted=False)
s["stops"].pop("ETH", None); s.get("pos", {}).pop("ETH", None)
oc.save_state(s)
st = run(daily=True)
hf0 = FakeChain().health_factor()
d0 = FakeChain.state["debt_ETH"]
print(f"  corto abierto {d0 * P['ETH']:.2f}$ con HF {hf0:.2f}")
check(d0 > 0 and hf0 < 1.6, "corto al máximo que permite la garantía")
st = run(eth=st["stops"]["ETH"] + 1)
check(FakeChain.state["debt_ETH"] < 1e-9, f"deuda saldada (queda {FakeChain.state['debt_ETH']:.8f})")
check(FakeChain.state["aUSDC"] < 0.01 and FakeChain.state[oc.USDC] + FakeChain.state["dUSDC"] > 10, f"USDC recuperado {FakeChain.state[oc.USDC] + FakeChain.state['dUSDC']:.2f} (wallet + en espera en Dolomite)")
SIG["ETH"] = 1

print("\n== 12. Si la gestión v3 falla, los stops de siempre siguen funcionando")
eq0, _ = oc.portfolio(FakeChain(), P)
s = oc.load_state(); s.update(peak_equity=eq0, day_start_equity=eq0, halted=False); oc.save_state(s)
real = oc.manage_positions
oc.manage_positions = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fallo simulado"))
st = run(btc=st["stops"]["BTC"] - 10)
check(FakeChain.state[oc.WBTC] * P["BTC"] < 1, "BTC vendido por el stop de respaldo")
check("BTC" not in st["stops"], "stop BTC borrado")
oc.manage_positions = real

def fresh(state_chain, pos=None, stops=None):
    FakeChain.state = {"ETH_native": 0.0015, oc.USDC: 0.0, oc.WETH: 0.0, oc.WBTC: 0.0, oc.ARB: 0.0,
                       "aUSDC": 0.0, "debt_ETH": 0.0, "debt_BTC": 0.0, "debt_ARB": 0.0, "dUSDC": 0.0} | state_chain
    e, _ = oc.portfolio(FakeChain(), P)
    oc.save_state({"peak_equity": e, "day": today, "day_start_equity": e, "halted": False, "halt_reason": "",
                   "stops": stops or {}, "pos": pos or {}, "last_signal_day": today, "stopped_today": {}})


print("\n== 13. Parcial idempotente: estado viejo (pt_done=0) con la posición ya recortada -> no vende otra vez")
P.update(ETH=2700.0, BTC=80000.0); SIG.update(ETH=1, BTC=1)
pos = oc.new_pos(1, 2500.0, 100.0, 0.018, 1)
fresh({oc.WETH: 0.012, oc.USDC: 20.0}, {"ETH": pos}, {"ETH": 2300.0})
st = run(eth=2660.0)
check(abs(FakeChain.state[oc.WETH] - 0.012) < 1e-9, "no vende de más")
check(st["pos"]["ETH"]["pt_done"] == 1 and st["stops"]["ETH"] > 2500, "marca la parcial 1 y sube el stop a entrada")

print("\n== 14. Reentrada sin USDC -> no toca el estado")
pos = oc.new_pos(1, 2500.0, 100.0, 0.018, 1)
pos.update(pt_done=1, extreme=2700.0, pb=1.2)
fresh({oc.WETH: 0.012, oc.USDC: 0.0}, {"ETH": pos}, {"ETH": 2505.0})
st = run(eth=2710.0)
pe = st["pos"]["ETH"]
check(abs(FakeChain.state[oc.WETH] - 0.012) < 1e-9, "no compra (no hay USDC)")
check(pe["pt_done"] == 1 and pe["ref"] == 2500.0 and st["stops"]["ETH"] == 2505.0, "estado intacto")

print("\n== 15. Reentrada no se hace en la primera ejecución del día (manda la señal nueva)")
pos = oc.new_pos(1, 2500.0, 100.0, 0.018, 1)
pos.update(pt_done=1, extreme=2700.0, pb=1.2)
fresh({oc.WETH: 0.012, oc.USDC: 20.0}, {"ETH": pos}, {"ETH": 2505.0})
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
SIG["ETH"] = 0
st = run(eth=2710.0, daily=True)
check(FakeChain.state[oc.WETH] * P["ETH"] < 1, "señal 0: vende el resto sin haber recomprado antes")
SIG["ETH"] = 1

print("\n== 16. Si el corto no se puede cerrar (HF al límite), mantiene stop y posición para reintentar")
P["ETH"] = 2500.0
pos = oc.new_pos(-1, 2400.0, 50.0, 0.04, -1)
fresh({"aUSDC": 0.04 * 2500 / oc.LIQ_THRESHOLD * 1.005, "debt_ETH": 0.04}, {"ETH": pos}, {"ETH": 2499.0})
st = run(eth=2500.0)
check(FakeChain.state["debt_ETH"] > 0.039, "deuda sigue (Aave no deja retirar)")
check("ETH" in st["stops"] and "ETH" in st["pos"], "stop y posición se mantienen")

print("\n== 17. ARB con partes iguales: abre largo 1/3 y luego corto en Dolomite (garantía aislada)")
oc.SYMBOLS = ("BTC", "ETH", "ARB")
P.update(ETH=2500.0, BTC=80000.0, ARB=0.30); SIG.update(ETH=0, BTC=0, ARB=1)
fresh({oc.USDC: 90.0})
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
arb_usd = FakeChain.state[oc.ARB] * P["ARB"]
check(abs(arb_usd - 90 * 0.75 / 3) / 22.5 < 0.03, f"ARB largo ≈ 22.5$ (es {arb_usd:.2f}$)")
check("ARB" in st["stops"] and "ARB" in st["pos"], "stop y posición v3 de ARB")
SIG["ARB"] = -1
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state[oc.ARB] * P["ARB"] < 1 and FakeChain.state["debt_ARB"] > 0, f"ARB corto abierto (deuda {FakeChain.state['debt_ARB']:.2f} ARB)")
check(FakeChain.state["dUSDC"] > 20 and FakeChain.state["aUSDC"] < 0.01, f"garantía en Dolomite ({FakeChain.state['dUSDC']:.2f}$), nada en Aave")
check(FakeChain().dolo_health() >= oc.HF_TARGET_MIN * 0.98, f"salud Dolomite {FakeChain().dolo_health():.2f} >= {oc.HF_TARGET_MIN}")
SIG["ARB"] = 0
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state["debt_ARB"] < 1e-9, "corto ARB cerrado por señal 0")
check(FakeChain.state["dUSDC"] > 1 and FakeChain.state[oc.USDC] < oc.PARK_MIN_USD, "sin deuda: el USDC se queda en espera en Dolomite (cobra interés)")
oc.SYMBOLS = ("BTC", "ETH")

print("\n== 18. Acumulación: 30 % de la ganancia realizada nueva compra BTC y ETH y se aparta")
SIG.update(ETH=0, BTC=0, ARB=0)
fresh({oc.USDC: 150.0})
import csv as _csv
oc.PNL_FILE.write_text("time,coin,lado,evento,cantidad,entrada,salida,bruto_usd,costes_usd,neto_usd,neto_pct,operacion_usd,total_usd\n"
                       "2026-11-01T00:00:00+00:00,ETH,largo,señal +0,0.01,2000,2500,5.00,0.10,4.90,24.5,4.90,4.90\n")
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
acc = st["accum"]
check(abs(acc["pending_usd"] - 4.90 * 0.30) < 0.01 and not acc["qty"], f"ganancia 4.90$ -> 1.47$ pendientes, aún sin comprar (<1$ por moneda)")
check(abs(acc["hwm"] - 4.90) < 0.01, "máximo realizado = 4.90")
oc.PNL_FILE.write_text(oc.PNL_FILE.read_text() + "2026-11-02T00:00:00+00:00,BTC,largo,señal +0,0.001,80000,120000,40.00,0.20,39.80,49.7,39.80,44.70\n")
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
usdc0 = FakeChain.state[oc.USDC] + FakeChain.state["dUSDC"]
st = run(daily=True)
acc = st["accum"]
exp_pend = 44.70 * 0.30
check(acc["qty"].get("BTC", 0) > 0 and acc["qty"].get("ETH", 0) > 0, f"compra BTC y ETH ({acc['qty']})")
check(abs(acc["cost_usd"] - 2 * (exp_pend / 2)) < 0.05 and acc["pending_usd"] < 0.05, f"gastados {acc['cost_usd']:.2f}$ (esperado {exp_pend:.2f}$), pendiente {acc['pending_usd']:.2f}$")
check(abs(usdc0 - FakeChain.state[oc.USDC] - FakeChain.state["dUSDC"] - acc["cost_usd"]) < 0.05, "el USDC (wallet + en espera) bajó justo lo gastado")
eq_tr, pf = oc.portfolio(FakeChain(), P)
check(abs(pf["accum_usd"] - acc["cost_usd"] * (1 - COST)) < 0.1 and abs(pf["val"]["BTC"]) < 0.01 and abs(pf["val"]["ETH"]) < 0.01,
      f"las monedas acumuladas no cuentan como posición (val BTC {pf['val']['BTC']:.2f}, ETH {pf['val']['ETH']:.2f}; acumulado {pf['accum_usd']:.2f}$)")
check(abs(eq_tr + pf["accum_usd"] - 150 * (1 - 0) + acc["cost_usd"] * COST) < 0.2, f"equity trading {eq_tr:.2f} + acumulado = total")
# pérdida posterior: no se vende lo acumulado y no se acumula más hasta superar el máximo
oc.PNL_FILE.write_text(oc.PNL_FILE.read_text() + "2026-11-03T00:00:00+00:00,ETH,largo,stop,0.01,2500,2000,-5.00,0.10,-5.10,-20,-5.10,39.60\n")
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
q_before = dict(acc["qty"])
st = run(daily=True)
check(st["accum"]["qty"] == q_before and abs(st["accum"]["hwm"] - 44.70) < 0.01, "tras una pérdida: nada nuevo, máximo se mantiene en 44.70")
# señal +1 en ETH con monedas acumuladas: la posición se abre aparte y un stop no toca lo acumulado
SIG["ETH"] = 1
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
tr_eth = st["pos"]["ETH"]["qty_now"]
check(abs(FakeChain.state[oc.WETH] - (tr_eth + st["accum"]["qty"]["ETH"])) < 1e-6, "WETH en wallet = posición de trading + acumulado")
st = run(eth=st["stops"]["ETH"] - 1)
check(abs(FakeChain.state[oc.WETH] - st["accum"]["qty"]["ETH"]) < 1e-6, "el stop vende solo la parte de trading; lo acumulado se queda")

print("\n== 19. Con un corto abierto se acumula SOLO con USDC libre de la wallet; nunca se toca la garantía")
SIG.update(ETH=-1, BTC=0, ARB=0); P.update(ETH=2500.0)
fresh({oc.USDC: 60.0})
oc.PNL_FILE.write_text("time,coin,lado,evento,cantidad,entrada,salida,bruto_usd,costes_usd,neto_usd,neto_pct,operacion_usd,total_usd\n"
                       "2026-11-01T00:00:00+00:00,ETH,largo,señal +0,0.01,2000,2500,40.00,0.10,39.90,24.5,39.90,39.90\n")
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state["debt_ETH"] > 0, "corto ETH abierto")
b19 = FakeChain.state
coll = b19["aUSDC"] + b19["dUSDC"]
print(f"  wallet USDC {b19[oc.USDC]:.2f}$ | garantía {coll:.2f}$ | pendiente {st['accum']['pending_usd']:.2f}$ | comprado {st['accum']['qty']}")
check(FakeChain().health_factor() >= oc.HF_TARGET_MIN * 0.98 and FakeChain().dolo_health() >= oc.HF_TARGET_MIN * 0.98, "la garantía no se ha tocado (salud >= 1.5)")
if b19[oc.USDC] >= st["accum"]["pending_usd"] + 0.5 or st["accum"]["qty"]:
    check(bool(st["accum"]["qty"]), "había USDC libre: compra con él")
else:
    check(not st["accum"]["qty"], "sin USDC libre suficiente: espera")
SIG["ETH"] = 0
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state["debt_ETH"] < 1e-9 and st["accum"]["qty"] and st["accum"]["pending_usd"] < 0.05, f"corto cerrado: comprado todo lo pendiente ({st['accum']['qty']})")

print("\n== 19b. Primera acumulación con poca ganancia (mínimo 1 $ por moneda)")
SIG.update(ETH=0, BTC=0, ARB=0)
fresh({oc.USDC: 100.0})
oc.PNL_FILE.write_text("time,coin,lado,evento,cantidad,entrada,salida,bruto_usd,costes_usd,neto_usd,neto_pct,operacion_usd,total_usd\n"
                       "2026-11-01T00:00:00+00:00,BTC,largo,parcial 1,0.0001,77000,80000,7.00,0.10,6.90,4,6.90,6.90\n")
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(st["accum"]["qty"].get("BTC", 0) > 0 and st["accum"]["qty"].get("ETH", 0) > 0,
      f"+6.90$ realizados -> 2.07$ -> compra ~1.04$ de BTC y de ETH ({st['accum']['qty']}, coste {st['accum']['cost_usd']:.2f}$)")

print("\n== 20. Acumular no altera los límites de riesgo (% desde máximo y % del día)")
SIG.update(ETH=0, BTC=0)
fresh({oc.USDC: 100.0})
s = oc.load_state(); s.update(peak_equity=110.0, day_start_equity=104.0, last_signal_day=None); oc.save_state(s)
oc.PNL_FILE.write_text(oc.PNL_FILE.read_text().splitlines()[0] + "\n2026-11-05T00:00:00+00:00,BTC,largo,señal +0,0.001,1,2,50.00,0.00,50.00,1,50.00,50.00\n")
dd0, day0 = 100 / 110 - 1, 100 / 104 - 1
st = run(daily=True)
eq_tr, _ = oc.portfolio(FakeChain(), P)
dd1, day1 = eq_tr / st["peak_equity"] - 1, eq_tr / st["day_start_equity"] - 1
check(abs(dd1 - dd0) < 0.002 and abs(day1 - day0) < 0.002, f"caída {dd0:+.3%} -> {dd1:+.3%}; día {day0:+.3%} -> {day1:+.3%}")
check(not st["halted"], "no se para")

print("\n== 21. Pesos reales (BTC 42.5 / ETH 42.5 / ARB 15): tamaño de cada posición")
oc.SYMBOLS = ("BTC", "ETH", "ARB"); oc.WEIGHTS = {"BTC": 0.425, "ETH": 0.425, "ARB": 0.15}
P.update(ETH=2500.0, BTC=80000.0, ARB=0.30); SIG.update(ETH=1, BTC=1, ARB=-1)
fresh({oc.USDC: 100.0})
oc.PNL_FILE.write_text("time,coin,lado,evento,cantidad,entrada,salida,bruto_usd,costes_usd,neto_usd,neto_pct,operacion_usd,total_usd\n")
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
b = FakeChain.state
check(abs(b[oc.WETH] * P["ETH"] - 100 * 0.425 * 0.75) < 1.5, f"ETH largo ≈ {100*0.425*0.75:.2f}$ (es {b[oc.WETH]*P['ETH']:.2f}$)")
check(abs(b[oc.WBTC] * P["BTC"] - 100 * 0.425 * 0.75) < 1.5, f"BTC largo ≈ {100*0.425*0.75:.2f}$ (es {b[oc.WBTC]*P['BTC']:.2f}$)")
check(abs(b["debt_ARB"] * P["ARB"] - 100 * 0.15 * 0.75) < 1.5, f"ARB corto ≈ {100*0.15*0.75:.2f}$ (es {b['debt_ARB']*P['ARB']:.2f}$)")
check(b["dUSDC"] >= b["debt_ARB"] * P["ARB"] * 1.15 * oc.HF_TARGET_MIN * 0.98, f"garantía Dolomite {b['dUSDC']:.2f}$ cubre la deuda con salud >= 1.5")

print("\n== 22. Corto de ARB con parciales y stop (Dolomite), cortos de ETH en Aave intactos")
pos = oc.new_pos(-1, 0.30, 0.02, 37.5, -1)
fresh({oc.USDC: 20.0, "dUSDC": 30.0, "debt_ARB": 37.5, "aUSDC": 40.0, "debt_ETH": 0.008}, {"ARB": pos}, {"ARB": 0.34, "ETH": 2600.0})
SIG.update(ETH=-1, BTC=0, ARB=-1)
st = run()                                   # sin movimiento: nada
check(abs(FakeChain.state["debt_ARB"] - 37.5) < 1e-9, "sin cambios con el precio quieto")
P["ARB"] = 0.30 - 1.5 * 0.02 - 0.001         # -1.5 ATR -> parcial 1 del corto
st = run()
check(abs(FakeChain.state["debt_ARB"] - 25.0) / 25 < 0.02, f"parcial 1: queda 2/3 de la deuda ({FakeChain.state['debt_ARB']:.2f} ARB)")
check(st["stops"]["ARB"] < 0.30, f"stop del corto baja a entrada ({st['stops']['ARB']:.4f})")
check(abs(FakeChain.state["debt_ETH"] - 0.008) < 1e-12 and FakeChain.state["aUSDC"] > 39, "corto ETH en Aave sin tocar")
P["ARB"] = st["stops"]["ARB"] + 0.001       # stop
st = run()
check(FakeChain.state["debt_ARB"] < 1e-9 and "ARB" not in st["pos"], "stop: corto ARB cerrado del todo")
check(FakeChain.state[oc.USDC] < oc.PARK_MIN_USD and FakeChain.state["dUSDC"] > 1, f"sin deuda: USDC en espera en Dolomite ({FakeChain.state['dUSDC']:.2f}$), no suelto en la wallet")
rows = [r for r in pnl_rows() if r["coin"] == "ARB"]
check(len(rows) == 2 and rows[-1]["lado"] == "corto", f"pnl.csv apunta parcial y stop de ARB ({len(rows)} filas)")

print("\n== 23. Dolomite caído: ARB no abre cortos (largos sí); salud baja en Dolomite cierra solo ARB")
FakeChain.dolo_available = False
SIG.update(ETH=0, BTC=0, ARB=-1); P.update(ARB=0.30)
fresh({oc.USDC: 100.0})
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state["debt_ARB"] < 1e-9 and "ARB" not in st["pos"], "sin Dolomite no se abre el corto de ARB")
SIG["ARB"] = 1
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state[oc.ARB] * P["ARB"] > 5, "el largo de ARB sí se abre")
FakeChain.dolo_available = True
pos = oc.new_pos(-1, 0.30, 0.02, 37.5, -1)
fresh({oc.USDC: 30.0, "dUSDC": 13.5, "debt_ARB": 37.5, "aUSDC": 40.0, "debt_ETH": 0.008}, {"ARB": pos}, {"ARB": 0.34, "ETH": 2600.0})
st = run()                                   # salud Dolomite = 13.5/(11.25*1.15) = 1.04 < 1.25 -> cierra ARB
check(FakeChain.state["debt_ARB"] < 1e-9, "salud Dolomite baja: corto ARB cerrado")
check(abs(FakeChain.state["debt_ETH"] - 0.008) < 1e-12, "corto ETH (Aave, sano) se mantiene")

print("\n== 24. Apertura de ARB que falla a medias (préstamo hecho, venta falla): se deshace y el ciclo sigue")
SIG.update(ETH=1, BTC=0, ARB=-1); P.update(ARB=0.30, ETH=2500.0)
fresh({oc.USDC: 100.0})
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
_swap = FakeChain.swap_exact_in
def _swap_fail(self, hops, amount_in):
    if hops[0][0] == oc.ARB:
        raise RuntimeError("swap revertido (simulado)")
    return _swap(self, hops, amount_in)
FakeChain.swap_exact_in = _swap_fail
st = run(daily=True)
FakeChain.swap_exact_in = _swap
b = FakeChain.state
check(b["debt_ARB"] < 1e-9 and b[oc.USDC] < oc.PARK_MIN_USD and b["dUSDC"] > 1 and b[oc.ARB] < 1e-9, f"sin deuda, USDC en espera en Dolomite y sin ARB suelto (deuda {b['debt_ARB']:.4f}, dUSDC {b['dUSDC']:.2f}, ARB {b[oc.ARB]:.4f})")
check(b[oc.WETH] * P["ETH"] > 25 and "ETH" in st["stops"], "el largo de ETH se abrió y tiene stop pese al fallo de ARB")
_, pf24 = oc.portfolio(FakeChain(), P)
check(abs(pf24["equity_total"] - 100) < 1.0, f"capital intacto (total {pf24['equity_total']:.2f}$)")

print("\n== 25. v6: TODOS los cortos en Dolomite (Aave puso el LTV del USDC a 0): ETH, BTC y ARB a la vez")
oc.SHORT_VENUE = dict(REAL_VENUE)
check(all(v == "dolomite" for v in oc.SHORT_VENUE.values()), f"configuración real: todos los cortos en Dolomite ({oc.SHORT_VENUE})")
oc.SYMBOLS = ("BTC", "ETH", "ARB"); oc.WEIGHTS = {"BTC": 0.425, "ETH": 0.425, "ARB": 0.15}
P.update(ETH=2500.0, BTC=80000.0, ARB=0.30); SIG.update(ETH=-1, BTC=-1, ARB=-1)
fresh({oc.USDC: 110.0})
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
b = FakeChain.state
d_eth, d_btc, d_arb = b["debt_ETH"] * P["ETH"], b["debt_BTC"] * P["BTC"], b["debt_ARB"] * P["ARB"]
print(f"  cortos: ETH {d_eth:.2f}$ BTC {d_btc:.2f}$ ARB {d_arb:.2f}$ | garantía Dolomite {b['dUSDC']:.2f}$ | Aave {b['aUSDC']:.2f}$")
check(d_eth > 20 and d_btc > 20 and d_arb > 5, "los tres cortos abiertos en Dolomite")
check(b["aUSDC"] < 0.01, "nada en Aave")
check(FakeChain().dolo_health() >= oc.HF_TARGET_MIN * 0.95, f"salud Dolomite {FakeChain().dolo_health():.2f} >= {oc.HF_TARGET_MIN}")
check(all(c in st["stops"] and c in st["pos"] for c in ("ETH", "BTC", "ARB")), "stops y posiciones v3 de las tres")
eq0 = oc.portfolio(FakeChain(), P)[1]["equity_total"]
check(abs(eq0 - 110) < 1.5, f"equity ≈ 110 tras abrir (costes) ({eq0:.2f})")
P["ETH"] = 2500.0 - 1.5 * ATR["ETH"] - 1   # parcial 1 del corto de ETH
st = run()
check(abs(FakeChain.state["debt_ETH"] * P["ETH"] - d_eth * P["ETH"] / 2500 * 2 / 3) / (d_eth * 2 / 3) < 0.05, "parcial 1 de ETH: queda 2/3 de su deuda")
check(FakeChain.state["debt_BTC"] * P["BTC"] > 20, "BTC sin tocar")
P["BTC"] = st["stops"]["BTC"] + 50         # stop del corto de BTC
st = run()
check(FakeChain.state["debt_BTC"] < 1e-12 and "BTC" not in st["pos"], "stop del corto de BTC: cerrado")
check(FakeChain.state["debt_ETH"] > 0 and FakeChain.state["debt_ARB"] > 0, "ETH y ARB siguen abiertos")
check(FakeChain().dolo_health() >= oc.HF_MIN, f"salud tras cerrar BTC {FakeChain().dolo_health():.2f}")
SIG.update(ETH=0, BTC=0, ARB=0)
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
b = FakeChain.state
check(b["debt_ETH"] < 1e-12 and b["debt_ARB"] < 1e-12 and b[oc.USDC] < oc.PARK_MIN_USD and b["dUSDC"] > 1, "señal 0: todo cerrado y el USDC en espera en Dolomite")

print("\n== 26. v6: corto grande de ETH con poca holgura se cierra por tramos en Dolomite")
pos = oc.new_pos(-1, 2500.0, 90.0, 0.03, -1)
P["ETH"] = 2601.0
fresh({oc.USDC: 0.0, "dUSDC": 0.03 * 2601 * 1.15 * 1.30, "debt_ETH": 0.03}, {"ETH": pos}, {"ETH": 2600.0})
st = run()
check(FakeChain.state["debt_ETH"] < 1e-9 and "ETH" not in st["pos"], f"stop: cerrado del todo por tramos (deuda {FakeChain.state['debt_ETH']:.6f})")
check(FakeChain.state[oc.USDC] < oc.PARK_MIN_USD and FakeChain.state["dUSDC"] > 1, f"cerrado: USDC en espera en Dolomite ({FakeChain.state['dUSDC']:.2f}$)")

print("\n== 27. Límite de riesgo con un corto que no se puede cerrar: NO se olvida la posición ni se para el bot")
pos = oc.new_pos(-1, 2500.0, 90.0, 0.03, -1)
P["ETH"] = 2500.0
fresh({oc.USDC: 0.0, "dUSDC": 0.03 * 2500 * 1.15 * 1.2, "debt_ETH": 0.03}, {"ETH": pos}, {"ETH": 2700.0})
s = oc.load_state(); s.update(peak_equity=200.0); oc.save_state(s)   # fuerza el límite de caída
_mw = oc._max_withdraw_dolo
oc._max_withdraw_dolo = lambda *a, **k: 0.0                        # simula que no se puede sacar garantía
st = run()
oc._max_withdraw_dolo = _mw
check(FakeChain.state["debt_ETH"] > 0.029, "la deuda sigue (no se pudo recomprar)")
check("ETH" in st["pos"] and "ETH" in st["stops"], "posición y stop de ETH se mantienen")
check(not st["halted"], "el bot NO se para con un corto abierto")
st = run()                                                          # siguiente ejecución: ya puede
check(FakeChain.state["debt_ETH"] < 1e-9 and st["halted"], "en la siguiente ejecución cierra y entonces sí se para")
oc.SYMBOLS = ("BTC", "ETH"); oc.WEIGHTS = {}; oc.SHORT_VENUE = {"BTC": "aave", "ETH": "aave", "ARB": "dolomite"}

print("\n== 28. Stop ejecutado y fallo posterior (red): el estado ya está guardado; no recompra el mismo día")
SIG.update(ETH=1, BTC=0, ARB=0); P.update(ETH=2500.0, BTC=80000.0)
pos = oc.new_pos(1, 2500.0, 100.0, 0.016, 1)
fresh({oc.WETH: 0.016, oc.USDC: 60.0}, {"ETH": pos}, {"ETH": 2300.0})
_tidy = oc.tidy_aave
def _boom(*a, **k):
    raise ConnectionError("red caída (simulado)")
oc.tidy_aave = _boom
P["ETH"] = 2290.0
try:
    run()
    check(False, "debía fallar la ejecución")
except ConnectionError:
    pass
oc.tidy_aave = _tidy
st = oc.load_state()
check(FakeChain.state[oc.WETH] < 1e-9, "el stop se ejecutó")
check("ETH" not in st["stops"] and "ETH" not in st.get("pos", {}), "estado guardado: sin stop ni posición de ETH")
check(st.get("stopped_today", {}).get("ETH") == today, "queda apuntado 'parado hoy'")
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state[oc.WETH] < 1e-9, "ciclo diario del mismo día: NO recompra ETH")

print("\n== 29. Stop huérfano (sin posición) se retira y no lo hereda una compra nueva")
SIG.update(ETH=1, BTC=0); P["ETH"] = 2500.0
fresh({oc.USDC: 100.0}, {}, {"ETH": 2490.0})
st = run()
check("ETH" not in st["stops"], "stop huérfano retirado")
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state[oc.WETH] > 0.01 and abs(st["stops"]["ETH"] - (2500.0 - 2 * ATR["ETH"])) < 1.0,
      f"compra nueva con stop propio a 2 ATR ({st['stops'].get('ETH', 0):.2f}), no el heredado 2490")

print("\n== 30. Precio dudoso: Coinbase marca stop pero Uniswap no coincide -> no se opera; a la 3ª sigue")
pos = oc.new_pos(1, 2500.0, 100.0, 0.016, 1)
fresh({oc.WETH: 0.016, oc.USDC: 60.0}, {"ETH": pos}, {"ETH": 2300.0})
P["ETH"] = 2000.0                         # tick erróneo de Coinbase (−20 %)
FakeChain.dex_factor = {"ETH": 1.25}      # Uniswap sigue en ~2500
st = run()
check(abs(FakeChain.state[oc.WETH] - 0.016) < 1e-9 and st.get("px_mismatch") == 1, "1ª: no vende, apunta la discrepancia")
P["ETH"] = 2500.0; FakeChain.dex_factor = {}
st = run()
check(abs(FakeChain.state[oc.WETH] - 0.016) < 1e-9 and st.get("px_mismatch") == 0, "precio corregido: sigue normal, contador a 0")
P["ETH"] = 2000.0; FakeChain.dex_factor = {"ETH": 1.25}
run(); run()
check(abs(FakeChain.state[oc.WETH] - 0.016) < 1e-9, "dos discrepancias seguidas: sigue sin vender")
st = run()
check(FakeChain.state[oc.WETH] < 1e-9, "3ª seguida: actúa con el precio de Coinbase (no se queda bloqueado para siempre)")
FakeChain.dex_factor = {}; P["ETH"] = 2500.0

print("\n== 31. Dolomite caído: solo aborta si puede haber un corto abierto allí")
oc.SHORT_VENUE = dict(REAL_VENUE)
check(oc.dolomite_shorts_in_state({"pos": {"ETH": {"side": 1}}, "stops": {"ETH": 2300}}) == [], "solo un largo: no aborta (se gestionan sus stops)")
check(oc.dolomite_shorts_in_state({"pos": {"BTC": {"side": -1}}, "stops": {"BTC": 80000}}) == ["BTC"], "corto abierto: aborta")
check(oc.dolomite_shorts_in_state({"pos": {}, "stops": {"ARB": 0.2}}) == ["ARB"], "stop sin posición registrada: prudencia, aborta")
check(oc.dolomite_shorts_in_state({"pos": {}, "stops": {}}) == [], "sin posiciones: no aborta")
oc.SHORT_VENUE = {"BTC": "aave", "ETH": "aave", "ARB": "dolomite"}
FakeChain.dolo_available = False
pos = oc.new_pos(1, 2500.0, 100.0, 0.016, 1)
fresh({oc.WETH: 0.016, oc.USDC: 60.0}, {"ETH": pos}, {"ETH": 2300.0})
st = run(eth=2290.0)
check(FakeChain.state[oc.WETH] < 1e-9, "con Dolomite caído el stop del largo se ejecuta")
FakeChain.dolo_available = True; P["ETH"] = 2500.0

print("\n== 32. Stop que persigue (3 ATR desde la parcial 1): solo se aprieta, cobra beneficio y no actúa antes de la parcial")
oc.SHORT_VENUE = dict(REAL_VENUE)
check(_PROD_TRAIL == 3.0 and oc.TRAIL_AFTER_PT == 1, "parámetros de producción: 3 ATR desde la parcial 1")
# a) largo sin parciales: el stop inicial no se mueve aunque el precio suba (sin llegar a la parcial)
P.update(ETH=2500.0, BTC=80000.0, ARB=0.30)
pos = oc.new_pos(1, 2500.0, 100.0, 0.018, 1)
fresh({oc.WETH: 0.018, oc.USDC: 20.0}, {"ETH": pos}, {"ETH": 2300.0})
st = run(eth=2640.0)
check(st["stops"]["ETH"] == 2300.0 and st["pos"]["ETH"]["pt_done"] == 0, "antes de la parcial 1 el stop no persigue")
# b) parcial 1 a +1.5 ATR: stop a entrada (2505); 3 ATR bajo el máximo (2651-300) queda por debajo -> manda la entrada
st = run(eth=2651.0)
check(abs(st["stops"]["ETH"] - 2505.0) < 0.01, f"tras la parcial 1 manda el stop a entrada ({st['stops']['ETH']:.2f})")
# c) sube a 2900 (parcial 2) -> stop a 2900 - 300 = 2600
st = run(eth=2900.0)
check(st["pos"]["ETH"]["pt_done"] == 2 and abs(st["stops"]["ETH"] - 2600.0) < 0.01, f"stop persigue a 2600 ({st['stops']['ETH']:.2f})")
# d) corrige a 2750: el stop NO se afloja
st = run(eth=2750.0)
check(abs(st["stops"]["ETH"] - 2600.0) < 0.01, "en la corrección el stop no baja")
# e) nuevo máximo 3000 sin corrección suficiente para reentrar (1.5 ATR >= 1 -> hay reentrada): comprobamos el stop tras ella
st = run(eth=3000.0)
check(st["stops"]["ETH"] >= 2700.0 - 0.01, f"con el máximo nuevo el stop sube al menos a 2700 ({st['stops']['ETH']:.2f})")
sp32 = st["stops"]["ETH"]
n0 = len(pnl_rows())
# f) cae por debajo del stop: cierra todo con beneficio
st = run(eth=sp32 - 1)
r = pnl_rows()
check(FakeChain.state[oc.WETH] < 1e-9 and "ETH" not in st["pos"] and "ETH" not in st["stops"], "stop que persigue: cierra todo")
check(len(r) == n0 + 1 and r[-1]["evento"] == "stop" and float(r[-1]["bruto_usd"]) > 0,
      f"cierre apuntado como stop con ganancia bruta {r[-1]['bruto_usd']}")
# g) corto con 2 parciales hechas (como los reales): el stop baja con el mínimo y cierra con beneficio al rebotar
P.update(ETH=1800.0)
pos = oc.new_pos(-1, 2236.82, 98.0, 0.0156, -1)
pos.update(pt_done=2, extreme=1731.0)
fresh({oc.USDC: 0.2, "dUSDC": 137.0, "debt_ETH": 0.0052}, {"ETH": pos}, {"ETH": 2232.35})
st = run(eth=1800.0)
check(abs(st["stops"]["ETH"] - (1731.0 + 294.0)) < 0.01, f"corto: stop baja de 2232 a 2025 al desplegar ({st['stops']['ETH']:.2f})")
check(abs(FakeChain.state["debt_ETH"] - 0.0052) < 1e-9, "sin operar: solo mueve el stop")
st = run(eth=1700.0)
check(abs(st["stops"]["ETH"] - 1994.0) < 0.01, f"mínimo nuevo 1700 -> stop 1994 ({st['stops']['ETH']:.2f})")
st = run(eth=1900.0)
check(abs(st["stops"]["ETH"] - 1994.0) < 0.01 and abs(FakeChain.state["debt_ETH"] - 0.0052) < 1e-9, "rebote sin tocar el stop: no se afloja ni cierra")
n0 = len(pnl_rows())
st = run(eth=1995.0)
r = pnl_rows()
check(FakeChain.state["debt_ETH"] < 1e-9 and "ETH" not in st["pos"], "corto cerrado en el stop que persigue")
check(len(r) == n0 + 1 and float(r[-1]["bruto_usd"]) > 0, f"con ganancia bruta {r[-1]['bruto_usd']} (antes: 0 en la entrada)")
check(FakeChain.state[oc.USDC] < oc.PARK_MIN_USD and FakeChain.state["dUSDC"] > 1, f"cerrado: USDC en espera en Dolomite ({FakeChain.state['dUSDC']:.2f}$)")
# h) un stop ya más ajustado (p. ej. tras una reentrada) no se afloja
pos = oc.new_pos(1, 2500.0, 100.0, 0.018, 1)
pos.update(pt_done=1, extreme=2900.0)
fresh({oc.WETH: 0.012, oc.USDC: 20.0}, {"ETH": pos}, {"ETH": 2800.0})
st = run(eth=2850.0)
check(st["stops"]["ETH"] == 2800.0, "stop previo más ajustado (2800) se respeta frente al de 3 ATR (2600)")
# i) el ciclo diario con la misma señal no reinicia el stop que persigue
SIG.update(ETH=1, BTC=0, ARB=0)
pos = oc.new_pos(1, 2500.0, 100.0, 0.018, 1)
pos.update(pt_done=2, extreme=3000.0)
fresh({oc.WETH: 0.006, oc.USDC: 60.0}, {"ETH": pos}, {"ETH": 2505.0})
st = run(eth=2950.0, daily=True)
check(abs(st["stops"]["ETH"] - 2700.0) < 0.01 and abs(FakeChain.state[oc.WETH] - 0.006) < 1e-9,
      f"ciclo diario: stop sigue en 2700 y no redimensiona ({st['stops']['ETH']:.2f})")
# j) tras una reentrada (pt_done vuelve a 0) el stop deja de perseguir hasta la siguiente parcial
pos = oc.new_pos(1, 2500.0, 100.0, 0.018, 1)
pos.update(pt_done=0, extreme=3000.0, ref=3000.0)
fresh({oc.WETH: 0.018, oc.USDC: 20.0}, {"ETH": pos}, {"ETH": 2850.0})
st = run(eth=3100.0)
check(st["stops"]["ETH"] == 2850.0 and st["pos"]["ETH"]["pt_done"] == 0, "sin parcial desde la reentrada: el stop no persigue")
st = run(eth=3151.0)
check(st["pos"]["ETH"]["pt_done"] == 1 and abs(st["stops"]["ETH"] - 2851.0) < 0.01, f"tras la nueva parcial 1 vuelve a perseguir ({st['stops']['ETH']:.2f})")
# k) TRAIL_ATR = 0 lo desactiva; sin stop guardado no falla
oc.TRAIL_ATR = 0.0
pos = oc.new_pos(1, 2500.0, 100.0, 0.018, 1)
pos.update(pt_done=2, extreme=3000.0)
fresh({oc.WETH: 0.006, oc.USDC: 60.0}, {"ETH": pos}, {"ETH": 2505.0})
st = run(eth=2950.0)
check(st["stops"]["ETH"] == 2505.0, "TRAIL_ATR = 0: stop fijo como antes")
oc.TRAIL_ATR = 3.0
fresh({oc.WETH: 0.006, oc.USDC: 60.0}, {"ETH": pos}, {})
st = run(eth=2950.0)
check("ETH" not in st["stops"] and abs(FakeChain.state[oc.WETH] - 0.006) < 1e-9, "sin stop guardado: no falla ni inventa uno")
oc.SHORT_VENUE = {"BTC": "aave", "ETH": "aave", "ARB": "dolomite"}
P["ETH"] = 2500.0

print("\n== 33. USDC en espera: el dinero fuera de mercado queda en Dolomite cobrando interés y se usa al entrar")
oc.SHORT_VENUE = dict(REAL_VENUE)
oc.SYMBOLS = ("BTC", "ETH", "ARB")
oc.WEIGHTS = {"BTC": 0.425, "ETH": 0.425, "ARB": 0.15}
SIG.update(ETH=0, BTC=0, ARB=0); P.update(ETH=2500.0, BTC=80000.0, ARB=0.30)
check(oc.PARK_USDC and oc.PARK_MIN_USD == 10.0, "activado; se deposita a partir de 10 $")
# a) sin posiciones y 100 $ en la wallet: al terminar la ejecución se depositan (queda 0.5 $)
fresh({oc.USDC: 100.0})
e0, _ = oc.portfolio(FakeChain(), P)
st = run()
b = FakeChain.state
check(abs(b[oc.USDC] - oc.PARK_KEEP_USD) < 1e-6 and abs(b["dUSDC"] - 99.5) < 1e-6, f"depositados 99.50 $ en Dolomite (wallet {b[oc.USDC]:.2f}, Dolomite {b['dUSDC']:.2f})")
e1, _ = oc.portfolio(FakeChain(), P)
check(abs(e1 - e0) < 1e-6, "la equity no cambia al depositar")
check(abs(st.get("dolo_usdc", 0) - 99.5) < 0.01, "el estado apunta lo depositado (si Dolomite no responde: modo solo stops)")
# b) poco USDC suelto (< 10 $): no se mueve (el gas no compensa)
fresh({oc.USDC: 6.0, "dUSDC": 50.0})
st = run()
check(abs(FakeChain.state[oc.USDC] - 6.0) < 1e-9 and abs(FakeChain.state["dUSDC"] - 50.0) < 1e-9, "6 $ sueltos se quedan en la wallet")
# c) señal +1 con todo el USDC en Dolomite: retira lo justo y compra el tamaño normal
fresh({oc.USDC: 0.5, "dUSDC": 120.0})
SIG.update(ETH=1)
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
e0, _ = oc.portfolio(FakeChain(), P)
st = run(daily=True)
eth_usd = FakeChain.state[oc.WETH] * P["ETH"]
want = e0 * 0.425 * oc.POSITION_FRACTION
check(abs(eth_usd - want * (1 - COST)) < 0.5, f"compra ETH {eth_usd:.2f}$ (esperado ~{want:.2f}$) sacando el USDC de Dolomite")
check(FakeChain.state[oc.USDC] < oc.PARK_MIN_USD and FakeChain.state["dUSDC"] > 70, f"el resto sigue en espera (wallet {FakeChain.state[oc.USDC]:.2f}, Dolomite {FakeChain.state['dUSDC']:.2f})")
check(st["pos"]["ETH"]["side"] == 1 and "ETH" in st["stops"], "posición y stop normales")
# d) señal 0: vende y lo cobrado vuelve a Dolomite en la misma ejecución
SIG.update(ETH=0)
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state[oc.WETH] < 1e-9 and FakeChain.state[oc.USDC] < oc.PARK_MIN_USD and FakeChain.state["dUSDC"] > 115,
      f"vendido; el USDC vuelve a Dolomite ({FakeChain.state['dUSDC']:.2f}$)")
# e) corto con el USDC en espera: se usa como garantía sin moverlo; salud >= 1.5
SIG.update(BTC=-1)
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
d_before = FakeChain.state["dUSDC"]
st = run(daily=True)
check(FakeChain.state["debt_BTC"] > 0 and FakeChain().dolo_health() >= oc.HF_TARGET_MIN, f"corto BTC abierto; salud {FakeChain().dolo_health():.2f}")
check(FakeChain.state[oc.USDC] < oc.PARK_MIN_USD, "lo vendido en corto también queda depositado")
# f) parcial de un largo: lo cobrado se deposita en la ejecución de 15 min
SIG.update(BTC=0, ETH=1)
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
lvl = st["pos"]["ETH"]["ref"] + oc.PT_LEVELS[0] * st["pos"]["ETH"]["atr"]
st = run(eth=lvl + 1)
check(st["pos"]["ETH"]["pt_done"] == 1 and FakeChain.state[oc.USDC] < oc.PARK_MIN_USD,
      f"parcial cobrada y depositada (wallet {FakeChain.state[oc.USDC]:.2f})")
P["ETH"] = 2500.0
# g) acumulación con un corto abierto: usa lo depositado por encima de salud 2.0, nunca la garantía necesaria
SIG.update(ETH=-1, BTC=0, ARB=0)
fresh({oc.USDC: 0.5, "dUSDC": 100.0})
oc.PNL_FILE.write_text("time,coin,lado,evento,cantidad,entrada,salida,bruto_usd,costes_usd,neto_usd,neto_pct,operacion_usd,total_usd\n"
                       "2026-11-01T00:00:00+00:00,ETH,largo,señal +0,0.01,2000,2500,20.00,0.10,19.90,24.5,19.90,19.90\n")
s = oc.load_state(); s["last_signal_day"] = None; s.pop("accum", None); oc.save_state(s)
st = run(daily=True)
check(FakeChain.state["debt_ETH"] > 0 and st["accum"]["qty"], f"con corto abierto compra lo pendiente con USDC en espera ({st['accum']['qty']})")
check(FakeChain().dolo_health() >= oc.ACCUM_HF_MIN - 1e-6, f"salud Dolomite tras acumular {FakeChain().dolo_health():.2f} >= 2.0")
oc.PNL_FILE.write_text("time,coin,lado,evento,cantidad,entrada,salida,bruto_usd,costes_usd,neto_usd,neto_pct,operacion_usd,total_usd\n")
# g2) acumulación con la cuenta cerca de salud 2.0: no la baja de 2.0 (compra solo lo que cabe o espera)
P["ETH"] = 2500.0
fresh({oc.USDC: 0.5, "debt_ETH": 0.0074, "dUSDC": 0.0074 * 2500.0 * 1.15 * 2.3},   # corto de 18.5$ con salud 2.3
      {"ETH": oc.new_pos(-1, 2500.0, 90.0, 0.0074, -1)}, {"ETH": 2700.0})
s = oc.load_state(); s["last_signal_day"] = None; s.pop("accum", None); oc.save_state(s)
oc.PNL_FILE.write_text("time,coin,lado,evento,cantidad,entrada,salida,bruto_usd,costes_usd,neto_usd,neto_pct,operacion_usd,total_usd\n"
                       "2026-11-01T00:00:00+00:00,BTC,largo,señal +0,0.01,2000,2500,40.00,0.10,39.90,24.5,39.90,39.90\n")
st = run(daily=True)
check(FakeChain().dolo_health() >= oc.ACCUM_HF_MIN - 1e-6, f"salud tras acumular {FakeChain().dolo_health():.2f} >= 2.0 (la garantía necesaria no se toca)")
check(st["accum"]["pending_usd"] > 1, f"lo que no cabe queda pendiente ({st['accum']['pending_usd']:.2f}$)")
oc.PNL_FILE.write_text("time,coin,lado,evento,cantidad,entrada,salida,bruto_usd,costes_usd,neto_usd,neto_pct,operacion_usd,total_usd\n")
# g3) Dolomite no deja retirar USDC con un corto en su stop: el error no bloquea el stop de un largo POSTERIOR
#     (orden BTC, ETH, ARB: el corto de BTC falla primero; el largo de ETH va después)
SIG.update(ETH=1, BTC=-1, ARB=0); P.update(ETH=2500.0, BTC=80000.0)
fresh({oc.USDC: 0.5, "dUSDC": 200.0, oc.WETH: 0.016, "debt_BTC": 0.0009},      # recomprar el corto (~75$) exige sacar USDC
      {"BTC": oc.new_pos(-1, 79000.0, 2000.0, 0.0009, -1), "ETH": oc.new_pos(1, 2600.0, 90.0, 0.016, 1)},
      {"BTC": 79500.0, "ETH": 2450.0})
FakeChain.withdraw_fails = True
st = run(eth=2440.0, btc=80000.0)
FakeChain.withdraw_fails = False
check(FakeChain.state[oc.WETH] < 1e-9 and "ETH" not in st["stops"], "el stop del largo ETH se ejecuta aunque antes falle el corto de BTC")
check(FakeChain.state["debt_BTC"] > 0 and "BTC" in st["stops"], "el corto de BTC sigue con su stop para reintentar en 15 min")
st = run(btc=80000.0)
check(FakeChain.state["debt_BTC"] < 1e-9, "cuando Dolomite vuelve a dejar retirar, el corto se cierra")
# g3b) salud baja + Dolomite sin liquidez: el error no impide los stops de esta ejecución
fresh({oc.USDC: 0.5, "dUSDC": 0.0009 * 80000.0 * 1.15 * 1.2, oc.WETH: 0.016, "debt_BTC": 0.0009},   # salud 1.2 < 1.25
      {"BTC": oc.new_pos(-1, 79000.0, 2000.0, 0.0009, -1), "ETH": oc.new_pos(1, 2600.0, 90.0, 0.016, 1)},
      {"BTC": 85000.0, "ETH": 2450.0})
FakeChain.withdraw_fails = True
st = run(eth=2440.0, btc=80000.0)
FakeChain.withdraw_fails = False
check(FakeChain.state[oc.WETH] < 1e-9, "salud baja con Dolomite sin liquidez: el stop del largo ETH se ejecuta igual")
# g3c) con un corto abierto, el USDC de la wallet necesario para recomprarlo NO se deposita (solo el resto)
fresh({oc.USDC: 100.0, "dUSDC": 200.0, "debt_BTC": 0.0009}, {"BTC": oc.new_pos(-1, 80000.0, 2000.0, 0.0009, -1)}, {"BTC": 85000.0})
st = run(btc=80000.0)
res = 0.0009 * 80000.0 * 1.03
check(abs(FakeChain.state[oc.USDC] - res - oc.PARK_KEEP_USD) < 0.01, f"queda en la wallet lo de recomprar el corto ({FakeChain.state[oc.USDC]:.2f}$ ≈ {res:.2f}$ + 0.5)")
# g3d) mercado de una moneda cerrándose en Dolomite: no abre cortos de esa moneda; el resto sigue normal
SIG.update(ETH=-1, BTC=-1, ARB=0); FakeChain.closing = ("ETH",)
fresh({oc.USDC: 0.5, "dUSDC": 150.0})
s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
FakeChain.closing = ()
check(FakeChain.state["debt_ETH"] < 1e-12 and FakeChain.state["debt_BTC"] > 0, "mercado de ETH cerrándose: sin corto de ETH; BTC sí abre")
SIG.update(ETH=0, BTC=0, ARB=0)
# g4) Dolomite ilegible con USDC en espera: modo solo stops (no se para; sin señales, sin registrar equity)
SIG.update(ETH=1, BTC=0, ARB=0)
fresh({oc.USDC: 0.5, oc.WETH: 0.016}, {"ETH": oc.new_pos(1, 2500.0, 100.0, 0.016, 1)}, {"ETH": 2300.0})
s = oc.load_state(); s["last_signal_day"] = None; peak0 = s["peak_equity"]; oc.save_state(s)
FakeChain.dolo_available, FakeChain.dolo_blind = False, 80.0
n_eq = len(oc.EQUITY_FILE.read_text().splitlines()) if oc.EQUITY_FILE.exists() else 0
st = run(eth=2290.0, daily=True)
FakeChain.dolo_available, FakeChain.dolo_blind = True, 0.0
check(FakeChain.state[oc.WETH] < 1e-9, "modo solo stops: el stop del largo se ejecuta")
check(st["last_signal_day"] is None and st["peak_equity"] == peak0, "sin ciclo diario y sin tocar máximos")
check((len(oc.EQUITY_FILE.read_text().splitlines()) if oc.EQUITY_FILE.exists() else 0) == n_eq, "no se registra una equity incompleta")
P["ETH"] = 2500.0
# g5) límite de riesgo: se cierra todo y el USDC vuelve a la wallet antes de parar el bot
SIG.update(ETH=0, BTC=0, ARB=0)
fresh({oc.USDC: 0.5, "dUSDC": 60.0, oc.WETH: 0.016})
s = oc.load_state(); s["peak_equity"] = 200.0; s["pos"] = {"ETH": oc.new_pos(1, 2500.0, 100.0, 0.016, 1)}; s["stops"] = {"ETH": 2000.0}; oc.save_state(s)
st = run(eth=2500.0)
check(st["halted"] and FakeChain.state["dUSDC"] < 0.01 and FakeChain.state[oc.USDC] > 90, f"bot parado con el dinero en la wallet ({FakeChain.state[oc.USDC]:.2f}$)")
check(st.get("dolo_usdc", 0) < 0.01, "el estado apunta 0 en Dolomite (un fallo de Dolomite no afecta al bot parado)")
fresh({oc.USDC: 0.5, "dUSDC": 60.0, oc.WETH: 0.016})
s = oc.load_state(); s["peak_equity"] = 200.0; s["pos"] = {"ETH": oc.new_pos(1, 2500.0, 100.0, 0.016, 1)}; s["stops"] = {"ETH": 2000.0}; oc.save_state(s)
FakeChain.withdraw_fails = True
st = run(eth=2500.0)
FakeChain.withdraw_fails = False
check(st["halted"] and not st["pos"] and FakeChain.state[oc.WETH] < 1e-9, "si Dolomite no deja retirar al parar, se para igual y guarda el estado")
# h) Dolomite no responde con USDC depositado: la ejecución falla (no se calcula una equity falsa)
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("bot._onchain_real", str(Path(oc.__file__)))
oc_real = _ilu.module_from_spec(_spec); _spec.loader.exec_module(oc_real)
for h in list(logging.getLogger().handlers):
    if isinstance(h, logging.FileHandler):
        logging.getLogger().removeHandler(h)
oc_real.STATE_FILE = tmp / "state_real.json"
_down = types.SimpleNamespace(w3=types.SimpleNamespace(eth=types.SimpleNamespace(contract=lambda **k: (_ for _ in ()).throw(RuntimeError("rpc caída")))))
oc_real.STATE_FILE.write_text('{"stops": {}, "pos": {}, "dolo_usdc": 80.0}')
oc_real.Chain._init_dolomite(_down)
check(_down.dolo_ok is False and _down.dolo_blind == 80.0, "Dolomite ilegible con USDC en espera: no se para, pasa a modo solo stops")
oc_real.STATE_FILE.write_text('{"stops": {}, "pos": {"ETH": {"side": -1}}, "dolo_usdc": 80.0}')
try:
    oc_real.Chain._init_dolomite(_down)
    check(False, "con un corto abierto y Dolomite caído debería fallar")
except RuntimeError:
    check(True, "con un corto abierto en Dolomite la ejecución sigue fallando (como antes)")
oc_real.STATE_FILE.write_text('{"stops": {}, "pos": {}, "dolo_usdc": 0.0}')
oc_real.Chain._init_dolomite(_down)
check(_down.dolo_ok is False, "sin nada depositado: sigue sin Dolomite (como antes)")
# i) PARK_USDC = False: comportamiento anterior (sin deuda se retira todo de Dolomite)
oc.PARK_USDC = False
fresh({oc.USDC: 0.5, "dUSDC": 50.0})
st = run()
check(FakeChain.state["dUSDC"] < 0.01 and FakeChain.state[oc.USDC] > 50, "PARK_USDC = False: se retira como antes")
oc.PARK_USDC = True
oc.SYMBOLS = ("BTC", "ETH"); oc.WEIGHTS = {}
oc.SHORT_VENUE = {"BTC": "aave", "ETH": "aave", "ARB": "dolomite"}
SIG.update(ETH=0, BTC=0, ARB=0)

print("\n== 34. Recarga automática de gas: con poco ETH nativo compra el justo con USDC, una vez al día")
oc.SHORT_VENUE = dict(REAL_VENUE)
SIG.update(ETH=0, BTC=0, ARB=0); P.update(ETH=2500.0, BTC=80000.0)
check(oc.GAS_AUTO and oc.GAS_MIN_ETH < oc.GAS_TARGET_ETH < oc.GAS_RESERVE_ETH, "objetivo de recarga por debajo de la reserva (el gas no cuenta como posición)")
fresh({oc.USDC: 0.5, "dUSDC": 100.0, "ETH_native": 0.0008})
s = oc.load_state(); s["day_start_equity"] = s["peak_equity"]; oc.save_state(s)
e0, _ = oc.portfolio(FakeChain(), P)
st = run()
nat = FakeChain.state["ETH_native"]
usd = (oc.GAS_TARGET_ETH - 0.0008) * 2500.0
check(abs(nat - oc.GAS_TARGET_ETH) < 0.00002, f"ETH nativo recargado a {nat:.5f} (objetivo {oc.GAS_TARGET_ETH})")
e1, pf1 = oc.portfolio(FakeChain(), P)
check(abs((e0 - e1) - usd) < 0.05 and abs(pf1["val"]["ETH"]) < 1e-9, f"cuesta {e0 - e1:.2f}$ de USDC y no aparece como posición de ETH")
check(not st["halted"] and abs(st["peak_equity"] / e1 - e0 / e0) < 0.01, "el máximo se reescala: la recarga no cuenta como pérdida")
check(st.get("gas_topup_day") == today, "apunta el día de la recarga")
# segunda bajada el mismo día: no recarga otra vez (un intento al día)
FakeChain.state["ETH_native"] = 0.0005
st = run()
check(abs(FakeChain.state["ETH_native"] - 0.0005) < 1e-12, "como mucho una recarga al día")
# con gas suficiente no hace nada
fresh({oc.USDC: 0.5, "dUSDC": 100.0, "ETH_native": 0.002})
st = run()
check(abs(FakeChain.state["ETH_native"] - 0.002) < 1e-12 and "gas_topup_day" not in st, "con gas suficiente no recarga")
# si la recarga falla, los stops siguen funcionando
pos = oc.new_pos(1, 2600.0, 90.0, 0.016, 1)
fresh({oc.USDC: 0.5, "dUSDC": 100.0, "ETH_native": 0.0008, oc.WETH: 0.016}, {"ETH": pos}, {"ETH": 2450.0})
FakeChain.gas_fails = True
st = run(eth=2440.0)
FakeChain.gas_fails = False
check(FakeChain.state[oc.WETH] < 1e-9 and "ETH" not in st["stops"], "recarga fallida: el stop del largo se ejecuta igual")
# recarga minada pero con error al confirmar: se detecta por el saldo y se reescala igual (no cuenta como pérdida)
fresh({oc.USDC: 0.5, "dUSDC": 100.0, "ETH_native": 0.0008})
s = oc.load_state(); s["day_start_equity"] = s["peak_equity"]; oc.save_state(s)
_orig = FakeChain.buy_gas_eth
def _mined_then_error(self, usd):
    _orig(self, usd)
    raise RuntimeError("timeout esperando el recibo (simulado)")
FakeChain.buy_gas_eth = _mined_then_error
st = run()
FakeChain.buy_gas_eth = _orig
e1, _ = oc.portfolio(FakeChain(), P)
check(FakeChain.state["ETH_native"] > 0.0025 and abs(st["day_start_equity"] - e1) < 0.05, "recarga hecha pese al error: se reescala el arranque del día")
# con cortos abiertos usa USDC por encima de la salud de 1.5 (nunca la garantía necesaria)
fresh({oc.USDC: 0.5, "dUSDC": 0.0009 * 80000.0 * 1.15 * 1.6, "debt_BTC": 0.0009, "ETH_native": 0.0008},
      {"BTC": oc.new_pos(-1, 80000.0, 2000.0, 0.0009, -1)}, {"BTC": 85000.0})
st = run(btc=80000.0)
check(FakeChain().dolo_health() >= oc.HF_TARGET_MIN - 1e-6, f"con corto abierto: salud {FakeChain().dolo_health():.2f} >= 1.5 tras recargar")
oc.SHORT_VENUE = {"BTC": "aave", "ETH": "aave", "ARB": "dolomite"}
P["ETH"] = 2500.0

eq, _ = oc.portfolio(FakeChain(), P)
print("\n== 35. Precio: si Coinbase falla se usa Kraken y luego Bitstamp; si fallan todos, error")
import requests as _rq
_real_get = _rq.get
class _R:
    def __init__(self, code, js):
        self.status_code, self._js = code, js
    def raise_for_status(self):
        if self.status_code >= 400:
            raise _rq.HTTPError(f"{self.status_code}")
    def json(self):
        return self._js
def _fake_get(down):
    def g(url, params=None, timeout=None, headers=None):
        if "coinbase" in url:
            return _R(503, {}) if "coinbase" in down else _R(200, {"price": "100.0"})
        if "kraken" in url:
            return _R(503, {}) if "kraken" in down else _R(200, {"error": [], "result": {"XXBTZUSD": {"c": ["101.5", "1"]}}})
        if "bitstamp" in url:
            return _R(503, {}) if "bitstamp" in down else _R(200, {"last": "102.25"})
        raise AssertionError(url)
    return g
_spot_fn = _REAL_SPOT
try:
    _rq.get = _fake_get(set());                 check(_spot_fn("BTC") == 100.0, "Coinbase funciona: precio de Coinbase")
    _rq.get = _fake_get({"coinbase"});          check(_spot_fn("BTC") == 101.5, "Coinbase caído: precio de Kraken")
    _rq.get = _fake_get({"coinbase", "kraken"}); check(_spot_fn("ETH") == 102.25, "Coinbase y Kraken caídos: Bitstamp")
    _rq.get = _fake_get({"coinbase", "kraken", "bitstamp"})
    try:
        _spot_fn("ARB"); check(False, "los tres caídos: debe fallar")
    except RuntimeError:
        check(True, "los tres caídos: falla (como antes) y la ejecución se reintenta")
finally:
    _rq.get = _real_get

print("\n== 36. Producción 27-dic: tamaño 50 %, ARB a peso 0 (no abre; lo abierto se gestiona) y lo abierto no se redimensiona")
check(_PROD_WEIGHTS == {"BTC": 0.5, "ETH": 0.5, "ARB": 0.0} and _PROD_FRACTION == 0.5 and "ARB" in _PROD_SYMBOLS, "parámetros de producción")
oc.SYMBOLS, oc.WEIGHTS, oc.POSITION_FRACTION, oc.SHORT_VENUE = _PROD_SYMBOLS, _PROD_WEIGHTS, _PROD_FRACTION, dict(REAL_VENUE)
FakeChain.closing = ()


def dia():
    s = oc.load_state(); s["last_signal_day"] = None; oc.save_state(s)


P.update(ETH=2500.0, BTC=80000.0, ARB=0.30)
for sg, k in ((1, "larga"), (-1, "corta")):
    SIG.update(ETH=sg, BTC=sg, ARB=sg)
    fresh({"dUSDC": 120.0}); dia()
    st = run(daily=True); b = FakeChain.state
    eth = b[oc.WETH] * P["ETH"] if sg == 1 else b["debt_ETH"] * P["ETH"]
    btc = b[oc.WBTC] * P["BTC"] if sg == 1 else b["debt_BTC"] * P["BTC"]
    check(abs(eth - 30) < 0.6 and abs(btc - 30) < 0.6, f"señal {k}: ETH y BTC al 25 % de 120$ (ETH {eth:.2f}$, BTC {btc:.2f}$)")
    check(b[oc.ARB] < 1e-9 and b["debt_ARB"] < 1e-9 and "ARB" not in st["pos"] and "ARB" not in st["stops"], f"señal {k} en ARB: no abre nada")
# caso real de hoy: cortos de ETH y BTC abiertos con el tamaño antiguo -> ni se tocan ni se recortan
SIG.update(ETH=-1, BTC=-1, ARB=0)
pe, pb = oc.new_pos(-1, 2450.0, 105.0, 0.018, -1), oc.new_pos(-1, 79000.0, 3000.0, 0.0005, -1)
fresh({"dUSDC": 207.0, "debt_ETH": 0.018, "debt_BTC": 0.0005}, {"ETH": pe, "BTC": pb}, {"ETH": 2700.0, "BTC": 85000.0}); dia()
st = run(daily=True); b = FakeChain.state
check(abs(b["debt_ETH"] - 0.018) < 1e-9 and abs(b["debt_BTC"] - 0.0005) < 1e-9, "cortos abiertos: mismo tamaño tras el ciclo diario")
check(st["stops"]["ETH"] == 2700.0 and st["stops"]["BTC"] == 85000.0, "sus stops no cambian")
# al saltar el stop, la operación siguiente ya usa el tamaño nuevo
st = run(eth=2701.0)
check(FakeChain.state["debt_ETH"] < 1e-9, "ETH: el stop cierra el corto antiguo entero")
s = oc.load_state(); s["stopped_today"] = {}; s["last_signal_day"] = None; oc.save_state(s)
e0, _ = oc.portfolio(FakeChain(), P)
st = run(daily=True)
check(abs(FakeChain.state["debt_ETH"] * P["ETH"] - e0 * 0.25) < 0.6, f"la reentrada usa el 25 % ({FakeChain.state['debt_ETH'] * P['ETH']:.2f}$ de {e0:.2f}$)")
# si hubiera un corto de ARB abierto al desplegar: se mantiene, respeta su stop y no vuelve a abrirse
SIG.update(ETH=0, BTC=0, ARB=-1); P.update(ETH=2500.0, BTC=80000.0, ARB=0.30)
pa = oc.new_pos(-1, 0.30, 0.02, 45.0, -1)
fresh({"dUSDC": 130.0, "debt_ARB": 45.0}, {"ARB": pa}, {"ARB": 0.34}); dia()
st = run(daily=True)
check(abs(FakeChain.state["debt_ARB"] - 45.0) < 1e-6 and st["stops"].get("ARB") == 0.34, "corto de ARB ya abierto: sigue con su stop")
P["ARB"] = 0.345
st = run()
check(FakeChain.state["debt_ARB"] < 1e-9 and "ARB" not in st["pos"], "su stop lo cierra")
s = oc.load_state(); s["stopped_today"] = {}; s["last_signal_day"] = None; oc.save_state(s)
st = run(daily=True)
check(FakeChain.state["debt_ARB"] < 1e-9 and "ARB" not in st["pos"], "y al día siguiente no se reabre")

print(f"\nEquity final simulada: {eq:.2f} $")
print(f"\n{'TODO OK' if not fails else f'{len(fails)} FALLOS'}")
sys.exit(1 if fails else 0)
