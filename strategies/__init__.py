from .base import Strategy, MarketState, Action
from .rl_mlx import RLStrategy

AVAILABLE_STRATEGIES = ["rl", "momentum", "mean_revert", "random"]


def create_strategy(name: str) -> Strategy:
    if name == "rl":
        return RLStrategy()
    elif name == "momentum":
        return MomentumStrategy()
    elif name == "mean_revert":
        return MeanRevertStrategy()
    elif name == "random":
        return RandomStrategy()
    else:
        raise ValueError(f"Unknown strategy: {name}")


class MomentumStrategy(Strategy):
    def __init__(self):
        super().__init__("momentum")

    def act(self, state: MarketState) -> Action:
        velocity = state._velocity(3)
        if velocity > 0.02:
            return Action.BUY
        elif velocity < -0.02:
            return Action.SELL
        else:
            return Action.HOLD


class MeanRevertStrategy(Strategy):
    def __init__(self):
        super().__init__("mean_revert")

    def act(self, state: MarketState) -> Action:
        if state.prob > 0.60:
            return Action.SELL
        elif state.prob < 0.40:
            return Action.BUY
        else:
            return Action.HOLD


class RandomStrategy(Strategy):
    def __init__(self):
        super().__init__("random")
        import random
        self.random = random

    def act(self, state: MarketState) -> Action:
        return Action(self.random.choice([0, 1, 2]))
