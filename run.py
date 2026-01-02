import asyncio
import argparse
import copy
import sys
import csv
import os
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Dict, Optional

sys.path.insert(0, ".")
from helpers import get_15m_markets, BinanceStreamer, OrderbookStreamer, Market, FuturesStreamer
from strategies import Strategy, MarketState, Action, create_strategy, AVAILABLE_STRATEGIES, RLStrategy


@dataclass
class Position:
    asset: str
    side: Optional[str] = None
    size: float = 0.0
    entry_price: float = 0.0
    entry_time: Optional[datetime] = None
    entry_prob: float = 0.0
    time_remaining_at_entry: float = 0.0


class TradingLogger:
    def __init__(self):
        os.makedirs("logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.trades_file = f"logs/trades_{timestamp}.csv"
        self.updates_file = f"logs/updates_{timestamp}.csv"

        with open(self.trades_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'asset', 'action', 'side', 'entry_price', 'exit_price',
                'size', 'pnl', 'duration_sec', 'time_remaining',
                'prob_at_entry', 'prob_at_exit', 'binance_change'
            ])

        with open(self.updates_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'update_num', 'policy_loss', 'value_loss',
                'entropy', 'approx_kl', 'clip_fraction', 'explained_variance',
                'cumulative_pnl', 'cumulative_trades', 'cumulative_wins'
            ])

    def log_trade(self, asset, action, side, entry_price, exit_price, size, pnl,
                 duration_sec, time_remaining, prob_at_entry, prob_at_exit, binance_change, condition_id):
        with open(self.trades_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now(timezone.utc).isoformat(),
                asset, action, side, entry_price, exit_price,
                size, pnl, duration_sec, time_remaining,
                prob_at_entry, prob_at_exit, binance_change
            ])

    def log_update(self, metrics, buffer_rewards, cumulative_pnl, cumulative_trades, cumulative_wins):
        with open(self.updates_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now(timezone.utc).isoformat(),
                metrics.get('update_num', 0),
                metrics.get('policy_loss', 0),
                metrics.get('value_loss', 0),
                metrics.get('entropy', 0),
                metrics.get('approx_kl', 0),
                metrics.get('clip_fraction', 0),
                metrics.get('explained_variance', 0),
                cumulative_pnl,
                cumulative_trades,
                cumulative_wins
            ])


class TradingEngine:
    def __init__(self, strategy: Strategy, trade_size: float = 10.0):
        self.strategy = strategy
        self.trade_size = trade_size

        self.price_streamer = BinanceStreamer(["BTC", "ETH", "SOL", "XRP"])
        self.orderbook_streamer = OrderbookStreamer()
        self.futures_streamer = FuturesStreamer(["BTC", "ETH", "SOL", "XRP"])

        self.markets: Dict[str, Market] = {}
        self.positions: Dict[str, Position] = {}
        self.states: Dict[str, MarketState] = {}
        self.prev_states: Dict[str, MarketState] = {}
        self.open_prices: Dict[str, float] = {}
        self.running = False

        self.total_pnl = 0.0
        self.trade_count = 0
        self.win_count = 0
        self.update_count = 0

        self.pending_rewards: Dict[str, float] = {}

        self.logger = TradingLogger() if isinstance(strategy, RLStrategy) else None

    async def refresh_markets(self):
        print("\n" + "=" * 60)
        print(f"STRATEGY: {self.strategy.name.upper()}")
        print("=" * 60)

        markets = get_15m_markets(["BTC", "ETH", "SOL", "XRP"])
        now = datetime.now(timezone.utc)

        self.markets.clear()
        self.states.clear()

        for m in markets:
            mins_left = (m.end_time - now).total_seconds() / 60
            if mins_left < 0.5:
                continue

            print(f"\n{m.asset} 15m | {mins_left:.1f}m left")
            print(f"  UP: {m.price_up:.3f} | DOWN: {m.price_down:.3f}")

            self.markets[m.condition_id] = m
            self.orderbook_streamer.subscribe(m.condition_id, m.token_up, m.token_down)

            self.states[m.condition_id] = MarketState(
                asset=m.asset,
                prob=m.price_up,
                time_remaining=mins_left / 15.0,
            )

            if m.condition_id not in self.positions:
                self.positions[m.condition_id] = Position(asset=m.asset)

            current_price = self.price_streamer.get_price(m.asset)
            if current_price > 0:
                self.open_prices[m.condition_id] = current_price

        if not self.markets:
            print("\nNo active markets!")
        else:
            active_cids = set(self.markets.keys())
            self.orderbook_streamer.clear_stale(active_cids)

    def execute_action(self, cid: str, action: Action, state: MarketState):
        if action == Action.HOLD:
            return

        pos = self.positions.get(cid)
        if not pos:
            return

        price = state.prob
        trade_amount = self.trade_size * action.size_multiplier

        if pos.size > 0:
            if action.is_sell and pos.side == "UP":
                shares = pos.size / pos.entry_price
                pnl = (price - pos.entry_price) * shares
                self._record_trade(pos, price, pnl, "CLOSE UP", cid=cid)
                self.pending_rewards[cid] = pnl
                pos.size = 0
                pos.side = None
                return

            elif action.is_buy and pos.side == "DOWN":
                exit_down_price = 1 - price
                shares = pos.size / pos.entry_price
                pnl = (exit_down_price - pos.entry_price) * shares
                self._record_trade(pos, price, pnl, "CLOSE DOWN", cid=cid)
                self.pending_rewards[cid] = pnl
                pos.size = 0
                pos.side = None
                return

        if pos.size == 0:
            if action.is_buy:
                pos.side = "UP"
                pos.size = trade_amount
                pos.entry_price = price
                pos.entry_time = datetime.now(timezone.utc)
                pos.entry_prob = price
                pos.time_remaining_at_entry = state.time_remaining
                print(f"    OPEN {pos.asset} UP ${trade_amount:.0f} @ {price:.3f}")

            elif action.is_sell:
                pos.side = "DOWN"
                pos.size = trade_amount
                pos.entry_price = 1 - price
                pos.entry_time = datetime.now(timezone.utc)
                pos.entry_prob = price
                pos.time_remaining_at_entry = state.time_remaining
                print(f"    OPEN {pos.asset} DOWN ${trade_amount:.0f} @ {1 - price:.3f}")

    def _record_trade(self, pos: Position, price: float, pnl: float, action: str, cid: str = None):
        self.total_pnl += pnl
        self.trade_count += 1
        if pnl > 0:
            self.win_count += 1

        print(f"    {action} {pos.asset} @ {price:.3f} | PnL: ${pnl:+.2f}")

        if self.logger and pos.entry_time:
            duration = (datetime.now(timezone.utc) - pos.entry_time).total_seconds()
            binance_change = 0.0
            if cid and cid in self.open_prices:
                current = self.price_streamer.get_price(pos.asset)
                if current > 0 and self.open_prices[cid] > 0:
                    binance_change = (current - self.open_prices[cid]) / self.open_prices[cid]

            self.logger.log_trade(
                asset=pos.asset,
                action=action.split()[0],
                side=pos.side or "UNKNOWN",
                entry_price=pos.entry_price,
                exit_price=price,
                size=pos.size,
                pnl=pnl,
                duration_sec=duration,
                time_remaining=pos.time_remaining_at_entry,
                prob_at_entry=pos.entry_prob,
                prob_at_exit=price,
                binance_change=binance_change,
                condition_id=cid
            )

    def _compute_step_reward(self, cid: str, state: MarketState, action: Action, pos: Position) -> float:
        return self.pending_rewards.pop(cid, 0.0)

    def close_all_positions(self):
        for cid, pos in self.positions.items():
            if pos.size > 0:
                state = self.states.get(cid)
                if state:
                    price = state.prob
                    shares = pos.size / pos.entry_price
                    if pos.side == "UP":
                        pnl = (price - pos.entry_price) * shares
                    else:
                        exit_down_price = 1 - price
                        pnl = (exit_down_price - pos.entry_price) * shares

                    self._record_trade(pos, price, pnl, f"FORCE CLOSE {pos.side}", cid=cid)
                    self.pending_rewards[cid] = pnl
                    pos.size = 0
                    pos.side = None

    async def decision_loop(self):
        tick = 0
        tick_interval = 0.5

        while self.running:
            await asyncio.sleep(tick_interval)
            tick += 1
            now = datetime.now(timezone.utc)

            expired = [cid for cid, m in self.markets.items() if m.end_time <= now]
            for cid in expired:
                print(f"\n  EXPIRED: {self.markets[cid].asset}")

                if isinstance(self.strategy, RLStrategy) and self.strategy.training:
                    state = self.states.get(cid)
                    prev_state = self.prev_states.get(cid)
                    pos = self.positions.get(cid)
                    if state and prev_state:
                        terminal_reward = state.position_pnl if pos and pos.size > 0 else 0.0
                        self.strategy.store(prev_state, Action.HOLD, terminal_reward, state, done=True)

                    if cid in self.prev_states:
                        del self.prev_states[cid]

                del self.markets[cid]

            if not self.markets:
                print("\nAll markets expired. Refreshing...")
                self.close_all_positions()
                await self.refresh_markets()
                if not self.markets:
                    print("No new markets. Waiting...")
                    await asyncio.sleep(30)
                continue

            for cid, m in self.markets.items():
                state = self.states.get(cid)
                if not state:
                    continue

                ob = self.orderbook_streamer.get_orderbook(cid, "UP")
                if ob:
                    state.prob = ob.mid_price
                    state.prob_history.append(ob.mid_price)
                    if len(state.prob_history) > 100:
                        state.prob_history = state.prob_history[-100:]
                    state.best_bid = ob.best_bid or 0.0
                    state.best_ask = ob.best_ask or 0.0
                    state.spread = ob.spread or 0.0

                    if ob.bids and ob.asks:
                        bid_vol_l1 = ob.bids[0][1] if ob.bids else 0
                        ask_vol_l1 = ob.asks[0][1] if ob.asks else 0
                        total_l1 = bid_vol_l1 + ask_vol_l1
                        state.order_book_imbalance_l1 = (bid_vol_l1 - ask_vol_l1) / total_l1 if total_l1 > 0 else 0.0

                        bid_vol_l5 = sum(size for _, size in ob.bids[:5])
                        ask_vol_l5 = sum(size for _, size in ob.asks[:5])
                        total_l5 = bid_vol_l5 + ask_vol_l5
                        state.order_book_imbalance_l5 = (bid_vol_l5 - ask_vol_l5) / total_l5 if total_l5 > 0 else 0.0

                binance_price = self.price_streamer.get_price(m.asset)
                state.binance_price = binance_price
                open_price = self.open_prices.get(cid, binance_price)
                if open_price > 0:
                    state.binance_change = (binance_price - open_price) / open_price

                futures = self.futures_streamer.get_state(m.asset)
                if futures:
                    old_cvd = state.cvd
                    state.cvd = futures.cvd
                    state.cvd_acceleration = (futures.cvd - old_cvd) / 1e6 if old_cvd != 0 else 0.0
                    state.trade_flow_imbalance = futures.trade_flow_imbalance

                    state.returns_1m = futures.returns_1m
                    state.returns_5m = futures.returns_5m
                    state.returns_10m = futures.returns_10m

                    state.trade_intensity = futures.trade_intensity
                    state.large_trade_flag = futures.large_trade_flag

                    state.realized_vol_5m = futures.realized_vol_1h / 3.5 if futures.realized_vol_1h > 0 else 0.0
                    state.vol_expansion = futures.vol_ratio - 1.0

                    state.vol_regime = 1.0 if futures.realized_vol_1h > 0.01 else 0.0
                    state.trend_regime = 1.0 if abs(futures.returns_1h) > 0.005 else 0.0

                state.time_remaining = (m.end_time - now).total_seconds() / 900

                pos = self.positions.get(cid)
                if pos and pos.size > 0:
                    state.has_position = True
                    state.position_side = pos.side
                    shares = pos.size / pos.entry_price
                    if pos.side == "UP":
                        state.position_pnl = (state.prob - pos.entry_price) * shares
                    else:
                        current_down_price = 1 - state.prob
                        state.position_pnl = (current_down_price - pos.entry_price) * shares
                else:
                    state.has_position = False
                    state.position_side = None
                    state.position_pnl = 0.0

                if pos and pos.size > 0 and state.very_near_expiry:
                    if not isinstance(self.strategy, RLStrategy):
                        print(f"    EARLY CLOSE: {pos.asset}")
                        close_action = Action.SELL if pos.side == "UP" else Action.BUY
                        self.execute_action(cid, close_action, state)
                        continue

                action = self.strategy.act(state)

                if isinstance(self.strategy, RLStrategy) and self.strategy.training:
                    prev_state = self.prev_states.get(cid)
                    if prev_state:
                        step_reward = self._compute_step_reward(cid, state, action, pos)
                        self.strategy.store(prev_state, action, step_reward, state, done=False)

                    self.prev_states[cid] = copy.deepcopy(state)

                if action != Action.HOLD:
                    self.execute_action(cid, action, state)

            if tick % 10 == 0:
                self.print_status()

            if isinstance(self.strategy, RLStrategy) and self.strategy.training:
                buffer_size = len(self.strategy.experiences)
                if buffer_size >= self.strategy.buffer_size:
                    buffer_rewards = [exp.reward for exp in self.strategy.experiences]
                    metrics = self.strategy.update()
                    self.update_count += 1

                    if metrics:
                        print(f"  [RL] Update #{self.update_count}")
                        print(f"    loss={metrics['policy_loss']:.4f} "
                              f"v_loss={metrics['value_loss']:.4f} "
                              f"ent={metrics['entropy']:.3f} "
                              f"kl={metrics['approx_kl']:.4f} "
                              f"ev={metrics['explained_variance']:.2f}")
                        metrics['update_num'] = self.update_count

                        if self.logger:
                            self.logger.log_update(
                                metrics=metrics,
                                buffer_rewards=buffer_rewards,
                                cumulative_pnl=self.total_pnl,
                                cumulative_trades=self.trade_count,
                                cumulative_wins=self.win_count
                            )

    def _update_dashboard_only(self):
        pass

    def print_status(self):
        now = datetime.now(timezone.utc)
        win_rate = self.win_count / max(1, self.trade_count) * 100

        print(f"\n[{now.strftime('%H:%M:%S')}] {self.strategy.name.upper()}")
        print(f"  PnL: ${self.total_pnl:+.2f} | Trades: {self.trade_count} | Win: {win_rate:.0f}%")

        for cid, m in self.markets.items():
            state = self.states.get(cid)
            pos = self.positions.get(cid)
            if state:
                mins_left = (m.end_time - now).total_seconds() / 60
                vel = state._velocity(3)
                pos_str = f"{pos.side} ${pos.size:.0f}" if pos and pos.size > 0 else "FLAT"
                print(f"  {m.asset}: prob={state.prob:.3f} vel={vel:+.3f} | {pos_str} | {mins_left:.1f}m")

    def print_final_stats(self):
        print("\n" + "=" * 60)
        print("FINAL RESULTS")
        print("=" * 60)
        print(f"Strategy: {self.strategy.name}")
        print(f"Total PnL: ${self.total_pnl:+.2f}")
        print(f"Trades: {self.trade_count}")
        print(f"Win Rate: {self.win_count / max(1, self.trade_count) * 100:.1f}%")

    async def run(self):
        self.running = True
        await self.refresh_markets()

        if not self.markets:
            print("No markets to trade!")
            return

        tasks = [
            self.price_streamer.stream(),
            self.orderbook_streamer.stream(),
            self.futures_streamer.stream(),
            self.decision_loop(),
        ]

        try:
            await asyncio.gather(*tasks)
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            print("\n\nShutting down...")
            self.running = False
            self.price_streamer.stop()
            self.orderbook_streamer.stop()
            self.futures_streamer.stop()
            self.close_all_positions()
            self.print_final_stats()

            if isinstance(self.strategy, RLStrategy) and self.strategy.training:
                self.strategy.save("rl_model")
                print("  [RL] Model saved to rl_model.safetensors")


async def main():
    parser = argparse.ArgumentParser(description="Polymarket Trading")
    parser.add_argument(
        "strategy",
        nargs="?",
        choices=AVAILABLE_STRATEGIES,
        help="Strategy to run"
    )
    parser.add_argument("--train", action="store_true", help="Enable training mode for RL")
    parser.add_argument("--size", type=float, default=10.0, help="Trade size in $")
    parser.add_argument("--load", type=str, help="Load RL model from file")

    args = parser.parse_args()

    if not args.strategy:
        print("Available strategies:")
        for name in AVAILABLE_STRATEGIES:
            print(f"  - {name}")
        print("\nUsage: python run.py <strategy>")
        print("       python run.py rl --train")
        print("       python run.py rl --train --size 500")
        return

    strategy = create_strategy(args.strategy)

    if isinstance(strategy, RLStrategy):
        if args.load:
            strategy.load(args.load)
            print(f"Loaded RL model from {args.load}")
        if args.train:
            strategy.train()
            print("RL training mode enabled")
        else:
            strategy.eval()

    engine = TradingEngine(strategy, trade_size=args.size)
    await engine.run()


if __name__ == "__main__":
    asyncio.run(main())
