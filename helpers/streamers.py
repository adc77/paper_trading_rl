import asyncio
import websockets
import json
import time
from typing import Dict, Callable, Set
import numpy as np


class BinanceStreamer:
    def __init__(self, assets: list[str]):
        self.assets = assets
        self.prices: Dict[str, float] = {}
        self.running = False
        self.ws = None
        self.subscribed = False

    async def stream(self):
        streams = [f"{asset.lower()}usdt@trade" for asset in self.assets]
        uri = f"wss://stream.binance.com:9443/ws/{'/'.join(streams)}"

        while self.running:
            try:
                async with websockets.connect(uri) as ws:
                    self.ws = ws
                    print(f"[Binance] Connected")
                    self.subscribed = True

                    async for message in ws:
                        if not self.running:
                            break

                        data = json.loads(message)
                        if data.get('e') == 'trade':
                            asset = data['s'][:-4].upper()
                            price = float(data['p'])
                            self.prices[asset] = price

            except Exception as e:
                if self.running:
                    print(f"[Binance] Error: {e}, reconnecting...")
                    await asyncio.sleep(5)

    def get_price(self, asset: str) -> float:
        return self.prices.get(asset, 0.0)

    def stop(self):
        self.running = False
        if self.ws:
            asyncio.create_task(self.ws.close())
        self.subscribed = False


class OrderbookStreamer:
    def __init__(self):
        self.orderbooks: Dict[str, 'Orderbook'] = {}
        self.subscriptions: Dict[str, tuple] = {}
        self.running = False
        self.ws = None
        self.subscribed = False

    def subscribe(self, condition_id: str, token_up: str, token_down: str):
        self.subscriptions[condition_id] = (token_up, token_down)

    def clear_stale(self, active_cids: Set[str]):
        for cid in list(self.orderbooks.keys()):
            if cid not in active_cids:
                del self.orderbooks[cid]

    async def stream(self):
        uri = "wss://clob.polymarket.com/ws"

        while self.running:
            try:
                async with websockets.connect(uri) as ws:
                    self.ws = ws
                    print(f"[Polymarket CLOB] Connected")
                    self.subscribed = True

                    await self._send_subscriptions(ws)

                    async for message in ws:
                        if not self.running:
                            break

                        data = json.loads(message)
                        self._handle_message(data)

            except Exception as e:
                if self.running:
                    print(f"[Polymarket CLOB] Error: {e}, reconnecting...")
                    await asyncio.sleep(5)

    async def _send_subscriptions(self, ws):
        for cid, (token_up, token_down) in self.subscriptions.items():
            await ws.send(json.dumps({
                "type": "subscribe",
                "channels": [f"l2_book.{token_up}", f"l2_book.{token_down}"]
            }))

    def _handle_message(self, data):
        if data.get('type') == 'l2_book':
            book_data = data['payload']
            for cid, (token_up, token_down) in self.subscriptions.items():
                if book_data.get('token_id') in (token_up, token_down):
                    if cid not in self.orderbooks:
                        self.orderbooks[cid] = Orderbook()
                    self.orderbooks[cid].update(book_data)
                    break

    def get_orderbook(self, condition_id: str, side: str) -> 'Orderbook':
        return self.orderbooks.get(condition_id)

    def stop(self):
        self.running = False
        if self.ws:
            asyncio.create_task(self.ws.close())
        self.subscribed = False


class Orderbook:
    def __init__(self):
        self.bids: list = []
        self.asks: list = []
        self.best_bid: float = 0.0
        self.best_ask: float = 0.0
        self.spread: float = 0.0
        self.mid_price: float = 0.0

    def update(self, data: dict):
        self.bids = data.get('bids', [])
        self.asks = data.get('asks', [])

        if self.bids:
            self.best_bid = float(self.bids[0][0])
        if self.asks:
            self.best_ask = float(self.asks[0][0])

        if self.best_bid > 0 and self.best_ask > 0:
            self.spread = self.best_ask - self.best_bid
            self.mid_price = (self.best_bid + self.best_ask) / 2


class FuturesStreamer:
    def __init__(self, assets: list[str]):
        self.assets = assets
        self.states: Dict[str, 'FuturesState'] = {}
        self.running = False
        self.ws = None
        self.subscribed = False

    async def stream(self):
        streams = [f"{asset.lower()}usdt@aggTrade" for asset in self.assets]
        uri = f"wss://fstream.binance.com/ws/{'/'.join(streams)}"

        while self.running:
            try:
                async with websockets.connect(uri) as ws:
                    self.ws = ws
                    print(f"[Binance Futures] Connected")
                    self.subscribed = True

                    async for message in ws:
                        if not self.running:
                            break

                        data = json.loads(message)
                        if data.get('e') == 'aggTrade':
                            asset = data['s'][:-4].upper()
                            price = float(data['p'])
                            qty = float(data['q'])

                            if asset not in self.states:
                                self.states[asset] = FuturesState()

                            self.states[asset].update_trade(price, qty)

            except Exception as e:
                if self.running:
                    print(f"[Binance Futures] Error: {e}, reconnecting...")
                    await asyncio.sleep(5)

    def get_state(self, asset: str) -> 'FuturesState':
        return self.states.get(asset, FuturesState())

    def stop(self):
        self.running = False
        if self.ws:
            asyncio.create_task(self.ws.close())
        self.subscribed = False


class FuturesState:
    def __init__(self):
        self.trade_prices: list = []
        self.trade_volumes: list = []
        self.cvd = 0.0
        self.trade_flow_imbalance = 0.0
        self.returns_1m = 0.0
        self.returns_5m = 0.0
        self.returns_10m = 0.0
        self.realized_vol_1h = 0.0
        self.vol_ratio = 1.0
        self.trade_intensity = 0.0
        self.large_trade_flag = 0.0
        self.returns_1h = 0.0

    def update_trade(self, price: float, qty: float):
        self.trade_prices.append(price)
        self.trade_volumes.append(qty)

        if len(self.trade_prices) > 1000:
            self.trade_prices = self.trade_prices[-1000:]
            self.trade_volumes = self.trade_volumes[-1000:]

        direction = 1 if len(self.trade_prices) < 2 else (1 if price > self.trade_prices[-2] else -1)
        self.cvd += qty * direction

        self._compute_features()

    def _compute_features(self):
        if len(self.trade_prices) < 2:
            return

        if len(self.trade_prices) >= 50:
            recent = list(zip(self.trade_prices[-50:], self.trade_volumes[-50:]))
        else:
            recent = list(zip(self.trade_prices, self.trade_volumes))

        if len(recent) >= 2:
            buy_vol = sum(v for i, (p, v) in enumerate(recent) if i == 0 or p > recent[i-1][0])
            sell_vol = sum(v for i, (p, v) in enumerate(recent) if i == 0 or p <= recent[i-1][0])
            total = buy_vol + sell_vol
            self.trade_flow_imbalance = (buy_vol - sell_vol) / total if total > 0 else 0.0

        if len(self.trade_prices) >= 200:
            prices = self.trade_prices[-200:]
            self.returns_1m = (prices[-1] - prices[-20]) / prices[-20] if len(prices) >= 20 else 0.0
            self.returns_5m = (prices[-1] - prices[-100]) / prices[-100] if len(prices) >= 100 else 0.0
            self.returns_10m = (prices[-1] - prices[0]) / prices[0] if len(prices) >= 1 else 0.0

            returns = [prices[i] / prices[i-1] - 1 for i in range(1, len(prices))]
            self.realized_vol_1h = float(np.std(returns)) if returns else 0.0
            self.returns_1h = (prices[-1] - prices[0]) / prices[0] if len(prices) >= 1 else 0.0
        else:
            self.returns_1m = 0.0
            self.returns_5m = 0.0
            self.returns_10m = 0.0
            self.realized_vol_1h = 0.0
            self.returns_1h = 0.0

        self.vol_ratio = self.realized_vol_1h / 0.01 if self.realized_vol_1h > 0.001 else 1.0

        recent_qty = self.trade_volumes[-20:] if len(self.trade_volumes) >= 20 else self.trade_volumes
        avg_qty = np.mean(recent_qty) if recent_qty else 0
        self.trade_intensity = len(self.trade_volumes[-10:]) / 10.0 if len(self.trade_volumes) >= 10 else 0.0
        self.large_trade_flag = 1.0 if recent_qty and self.trade_volumes[-1] > avg_qty * 2 else 0.0
