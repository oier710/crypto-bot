"""Comprobación del ORO AUTOMÁTICO contra los contratos reales (solo lectura: eth_call con saldos simulados; sin claves, no envía
nada). Las direcciones y funciones son las mismas que usa el módulo del oro. Salida: results/research_oro_check.txt
"""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import requests
from web3 import Web3

OUT = []
ME = "0x44Cc8F4417C5353686D93000431b240e9d187923"
RPCS = [u for u in (os.getenv("ETH_RPC_URL"), "https://ethereum-rpc.publicnode.com", "https://eth.drpc.org") if u]
ETH_CHAIN, ARB_CHAIN = 1, 42161
PAXG = "0x45804880De22913dAFE09f4980848ECE6EcbAf78"
USDC_ETH = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48"
USDC_ARB = "0xaf88d065e77c8cC2239327C5EDb3A432268e5831"
ROUTER = "0x68b3465833fb72A70ecDF485E0e4C7bD8665Fc45"          # SwapRouter02 (misma dirección en Ethereum)
QUOTER = "0x61fFE014bA17989E743c5F6cB21bF9697530B21e"
POOL_FEE = 500
TOKEN_MESSENGER = "0x28b5a0e9C621a5BadaA536219b3a228C8168cf5d"      # CCTP V2, igual en todas las redes (developers.circle.com)
MESSAGE_TRANSMITTER = "0x81D40F21F12A8F0E3252Bccb954D722d4c464B64"
DOMAIN = {ETH_CHAIN: 0, ARB_CHAIN: 3}
IRIS = "https://iris-api.circle.com"
FINALITY_STANDARD = 2000

ERC20 = json.loads('[{"name":"balanceOf","type":"function","stateMutability":"view","inputs":[{"name":"a","type":"address"}],"outputs":[{"type":"uint256"}]},'
                   '{"name":"allowance","type":"function","stateMutability":"view","inputs":[{"name":"o","type":"address"},{"name":"s","type":"address"}],"outputs":[{"type":"uint256"}]},'
                   '{"name":"approve","type":"function","stateMutability":"nonpayable","inputs":[{"name":"s","type":"address"},{"name":"v","type":"uint256"}],"outputs":[{"type":"bool"}]}]')
ROUTER_ABI = json.loads('[{"name":"exactInput","type":"function","stateMutability":"payable","inputs":[{"name":"params","type":"tuple","components":[{"name":"path","type":"bytes"},{"name":"recipient","type":"address"},{"name":"amountIn","type":"uint256"},{"name":"amountOutMinimum","type":"uint256"}]}],"outputs":[{"name":"amountOut","type":"uint256"}]}]')
QUOTER_ABI = json.loads('[{"name":"quoteExactInput","type":"function","stateMutability":"nonpayable","inputs":[{"name":"path","type":"bytes"},{"name":"amountIn","type":"uint256"}],"outputs":[{"name":"amountOut","type":"uint256"},{"name":"a","type":"uint160[]"},{"name":"b","type":"uint32[]"},{"name":"g","type":"uint256"}]}]')
MESSENGER_ABI = json.loads('[{"name":"depositForBurn","type":"function","stateMutability":"nonpayable","inputs":[{"name":"amount","type":"uint256"},{"name":"destinationDomain","type":"uint32"},{"name":"mintRecipient","type":"bytes32"},{"name":"burnToken","type":"address"},{"name":"destinationCaller","type":"bytes32"},{"name":"maxFee","type":"uint256"},{"name":"minFinalityThreshold","type":"uint32"}],"outputs":[]}]')
TRANSMITTER_ABI = json.loads('[{"name":"receiveMessage","type":"function","stateMutability":"nonpayable","inputs":[{"name":"message","type":"bytes"},{"name":"attestation","type":"bytes"}],"outputs":[{"type":"bool"}]},'
                             '{"name":"localDomain","type":"function","stateMutability":"view","inputs":[],"outputs":[{"type":"uint32"}]}]')


def path(a: str, b: str) -> bytes:
    return bytes.fromhex(a[2:]) + POOL_FEE.to_bytes(3, "big") + bytes.fromhex(b[2:])




def say(x=""):
    print(x, flush=True)
    OUT.append(str(x))


def slot(w, token, probe, key):
    """Posición de un mapping (saldo o permiso) en el almacenamiento del token, probando."""
    big = "0x" + (10 ** 24).to_bytes(32, "big").hex()
    for i in range(0, 60):
        k = key(i)
        try:
            if int.from_bytes(w.eth.call(probe, "latest", {token: {"stateDiff": {k: big}}}), "big") >= 10 ** 24:
                return k, big
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError(f"no encuentro el almacenamiento de {token}")


def overrides(w, token, spender):
    c = w.eth.contract(address=token, abi=ERC20)
    pad = lambda a: bytes(12) + bytes.fromhex(a[2:])  # noqa: E731
    m = lambda a, i: Web3.keccak(pad(a) + i.to_bytes(32, "big"))  # noqa: E731
    hx = lambda b: "0x" + bytes(b).hex()  # noqa: E731
    d = {}
    for name, args, key in (("balanceOf", (ME,), lambda i: hx(m(ME, i))), ("allowance", (ME, spender), lambda i: hx(Web3.keccak(pad(spender) + bytes(m(ME, i)))))):
        f = getattr(c.functions, name)(*args)
        k, v = slot(w, token, {"to": token, "data": f._encode_transaction_data()}, key)
        d[k] = "0x" + (10 ** 21).to_bytes(32, "big").hex()
    return {token: {"stateDiff": d}, ME: {"balance": hex(10 ** 18)}}


def sim(w, name, to, fn, ov):
    tx = {"from": ME, "to": to, "data": fn._encode_transaction_data()}
    try:
        r = w.eth.call(tx, "latest", ov)
        gas = w.eth.estimate_gas(tx, "latest", ov)
        say(f"OK   {name}: gas {gas:,} · devuelve {int.from_bytes(r[:32], 'big') if r else '-'}")
        return r
    except Exception as e:  # noqa: BLE001
        say(f"FALLA {name}: {str(e)[:200]}")


def main():
    eth = next(w for w in (Web3(Web3.HTTPProvider(u, request_kwargs={"timeout": 40})) for u in RPCS) if w.is_connected())
    arb = Web3(Web3.HTTPProvider(os.getenv("ARB_RPC_URL", "https://arb1.arbitrum.io/rpc"), request_kwargs={"timeout": 40}))
    say(f"Ethereum bloque {eth.eth.block_number} · Arbitrum bloque {arb.eth.block_number}")
    bal = lambda t: eth.eth.contract(address=t, abi=ERC20).functions.balanceOf(ME).call()  # noqa: E731
    say(f"Cartera en Ethereum: ETH {eth.eth.get_balance(ME) / 1e18:.6f} · USDC {bal(USDC_ETH) / 1e6:.2f} · PAXG {bal(PAXG) / 1e18:.6f}")
    for n, w, c in (("Ethereum", eth, ETH_CHAIN), ("Arbitrum", arb, ARB_CHAIN)):
        d = w.eth.contract(address=MESSAGE_TRANSMITTER, abi=TRANSMITTER_ABI).functions.localDomain().call()
        say(f"{'OK  ' if d == DOMAIN[c] else 'FALLA'} CCTP en {n}: dominio {d}")
    me32 = bytes(12) + bytes.fromhex(ME[2:])
    for n, w, src, dst, tok in (("Arbitrum -> Ethereum", arb, ARB_CHAIN, ETH_CHAIN, USDC_ARB), ("Ethereum -> Arbitrum", eth, ETH_CHAIN, ARB_CHAIN, USDC_ETH)):
        j = requests.get(f"{IRIS}/v2/burn/USDC/fees/{DOMAIN[src]}/{DOMAIN[dst]}", timeout=20).json()
        say(f"Comisiones CCTP {n}: {j}")
        bps = max(float(x["minimumFee"]) for x in j if int(x["finalityThreshold"]) == FINALITY_STANDARD)
        fee = int(30e6 * bps / 10_000 * 1.05) + (1 if bps else 0)
        f = w.eth.contract(address=TOKEN_MESSENGER, abi=MESSENGER_ABI).functions.depositForBurn(30_000_000, DOMAIN[dst], me32, tok, me32, fee, FINALITY_STANDARD)
        sim(w, f"enviar 30 USDC {n}", TOKEN_MESSENGER, f, overrides(w, tok, TOKEN_MESSENGER))
    q = eth.eth.contract(address=QUOTER, abi=QUOTER_ABI)
    r = eth.eth.contract(address=ROUTER, abi=ROUTER_ABI)
    a = q.functions.quoteExactInput(path(USDC_ETH, PAXG), 30_000_000).call()[0]
    sim(eth, f"comprar 30 $ de PAXG (cotizado {a / 1e18:.6f})", ROUTER, r.functions.exactInput((path(USDC_ETH, PAXG), ME, 30_000_000, int(a * .995))), overrides(eth, USDC_ETH, ROUTER))
    b = q.functions.quoteExactInput(path(PAXG, USDC_ETH), a).call()[0]
    sim(eth, f"vender ese PAXG (cotizado {b / 1e6:.4f} $)", ROUTER, r.functions.exactInput((path(PAXG, USDC_ETH), ME, a, int(b * .995))), overrides(eth, PAXG, ROUTER))
    # entrega real de CCTP: un envío reciente Arbitrum -> Ethereum de otra persona
    topic = "0x" + Web3.keccak(text="DepositForBurn(address,uint256,address,bytes32,uint32,bytes32,bytes32,uint256,uint32,bytes)").hex().removeprefix("0x")
    n = arb.eth.block_number
    done = 0
    for back in range(12_000, 400_000, 8_000):
        for lg in arb.eth.get_logs({"address": TOKEN_MESSENGER, "fromBlock": n - back - 2_000, "toBlock": n - back, "topics": [topic]}):
            tx = "0x" + lg["transactionHash"].hex().removeprefix("0x")
            m = (requests.get(f"{IRIS}/v2/messages/{DOMAIN[ARB_CHAIN]}", params={"transactionHash": tx}, timeout=20).json().get("messages") or [{}])[0]
            if m.get("status") != "complete" or int.from_bytes(bytes.fromhex(m["message"][2:])[8:12], "big") != 0:
                continue
            f = eth.eth.contract(address=MESSAGE_TRANSMITTER, abi=TRANSMITTER_ABI).functions.receiveMessage(bytes.fromhex(m["message"][2:]), bytes.fromhex(m["attestation"][2:]))
            caller = "0x" + bytes.fromhex(m["message"][2:])[120:140].hex()
            who = ME if int(caller, 16) == 0 else Web3.to_checksum_address(caller)
            try:
                eth.eth.call({"from": who, "to": MESSAGE_TRANSMITTER, "data": f._encode_transaction_data()})
                say("OK   recoger un envío real de CCTP: se entregaría")
            except Exception as e:  # noqa: BLE001
                say(f"{'OK  ' if 'nonce already used' in str(e).lower() else 'FALLA'} recoger un envío real de CCTP (ya entregado): {str(e)[:120]}")
            done += 1
            if done >= 2:
                break
        if done >= 2:
            break
    z = "0x" + "0" * 40
    j = requests.get("https://li.quest/v1/quote", timeout=30, params=dict(fromChain=ARB_CHAIN, toChain=ETH_CHAIN, fromToken=z, toToken=z, fromAmount=str(int(.0017e18)), fromAddress=ME, toAddress=ME, slippage="0.02")).json()
    if "estimate" not in j:
        say(f"FALLA ETH para gas (LI.FI): {str(j)[:200]}")
    else:
        t = j["transactionRequest"]
        v = int(t["value"], 16)
        say(f"ETH para gas (LI.FI, {j.get('tool')}): envío {v / 1e18:.6f}, llega al menos {int(j['estimate']['toAmountMin']) / 1e18:.6f} ETH en ~{j['estimate'].get('executionDuration')} s")
        try:
            arb.eth.call({"from": ME, "to": Web3.to_checksum_address(t["to"]), "data": t["data"], "value": v}, "latest", {ME: {"balance": hex(10 ** 18)}})
            say("OK   simulación del envío de ETH para gas")
        except Exception as e:  # noqa: BLE001
            say(f"FALLA simulación del envío de ETH: {str(e)[:200]}")
    gp = eth.eth.gas_price
    say(f"Gas de Ethereum ahora: {gp / 1e9:.3f} gwei")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        say("ERROR " + traceback.format_exc()[-700:])
    (Path(__file__).resolve().parent.parent / "results" / "research_oro_check.txt").write_text("\n".join(OUT) + "\n")
