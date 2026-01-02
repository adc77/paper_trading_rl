"""
Base classes for trading strategies.
"""
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum


class Action(Enum):
    HOLD = 0
    BUY = 1
    SELL = 2

    @property
    def is_buy(self) -> bool:
        return self == Action.BUY

    @property
    def is_sell(self) -> bool:
        return self == Action.SELL

    @property
    def size_multiplier(self) -> float:
        return 0.5 if self in (Action.BUY, Action.SELL) else 0.0


@dataclass
class MarketState:
    asset: str
    prob: float
    time_remaining: float

    best_bid: float = 0.0
    best_ask: float = 0.0
    spread: float = 0.0
    order_book_imbalance_l1: float = 0.0
    order_book_imbalance_l5: float = 0.0

    binance_price: float = 0.0
    binance_change: float = 0.0

    prob_history: List[float] = field(default_factory=list)

    has_position: bool = False
    position_side: Optional[str] = None
    position_pnl: float = 0.0

    returns_1m: float = 0.0
    returns_5m: float = 0.0
    returns_10m: float = 0.0

    trade_flow_imbalance: float = 0.0
    cvd: float = 0.0
    cvd_acceleration: float = 0.0
    prev_cvd: float = 0.0

    trade_intensity: float = 0.0
    large_trade_flag: float = 0.0
    trade_count: int = 0
    last_trade_time: float = 0.0

    realized_vol_5m: float = 0.0
    vol_expansion: float = 0.0

    vol_regime: float = 0.0
    trend_regime: float = 0.0

    def to_features(self) -> np.ndarray:
        velocity = self._velocity(3)
        vol_5m = self._volatility(30)

        spread_pct = self.spread / max(0.01, self.prob) if self.prob > 0 else 0.0

        def clamp(x, min_val=-1.0, max_val=1.0):
            return max(min_val, min(max_val, x))

        return np.array([
            clamp(self.returns_1m * 50),
            clamp(self.returns_5m * 50),
            clamp(self.returns_10m * 50),
            clamp(self.order_book_imbalance_l1),
            clamp(self.order_book_imbalance_l5),
            clamp(self.trade_flow_imbalance),
            clamp(self.cvd_acceleration * 10),
            clamp(spread_pct * 20),
            clamp(self.trade_intensity / 10),
            self.large_trade_flag,
            clamp(vol_5m * 20),
            clamp(self.vol_expansion),
            float(self.has_position),
            1.0 if self.position_side == "UP" else (-1.0 if self.position_side == "DOWN" else 0.0),
            clamp(self.position_pnl / 50),
            self.time_remaining,
            self.vol_regime,
            self.trend_regime,
        ], dtype=np.float32)

    def _velocity(self, window: int = 5) -> float:
        if len(self.prob_history) < window:
            return 0.0
        return self.prob - self.prob_history[-window]

    def _volatility(self, window: int = 10) -> float:
        if len(self.prob_history) < window:
            return 0.0
        recent = self.prob_history[-window:]
        return float(np.std(recent))

    def _momentum(self, window: int = 20) -> float:
        if len(self.prob_history) < window:
            return 0.0
        return self.prob - self.prob_history[-window]

    @property
    def near_expiry(self) -> bool:
        return self.time_remaining < 0.133

    @property
    def very_near_expiry(self) -> bool:
        return self.time_remaining < 0.033


class Strategy(ABC):
    def __init__(self, name: str):
        self.name = name
        self.training = False

    @abstractmethod
    def act(self, state: MarketState) -> Action:
        pass

    def reset(self):
        pass

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def save(self, path: str):
        pass

    def load(self, path: str):
        pass
