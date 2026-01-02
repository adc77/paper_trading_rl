# Paper Trading RL - Complete System

**CONFIRMED WORKING** - System is fully functional with configurable market time windows.

## Quick Start

```bash
cd paper_trading_rl
./setup.sh
```

### Start Training

```bash
# RECOMMENDED: Use wrapper script
./run_venv.sh rl --train --size 5
```

### Inference (No Training)

```bash
./run_venv.sh rl --load rl_model --size 100
```

### Trade Sizes

```bash
# Small scale ($5 trades) - Phase 2 baseline
./run_venv.sh rl --train --size 5

# Medium scale ($50 trades) - Phase 3
./run_venv.sh rl --train --size 50

# Full scale ($500 trades) - Phase 5 temporal architecture
./run_venv.sh rl --train --size 500

# Load from checkpoint
./run_venv.sh rl --train --load rl_model --size 500
```

### Start Training

```bash
# Use wrapper script (handles environment automatically)
./run_venv.sh rl --train --size 5

# Small scale ($5 trades) - Phase 2 baseline
./run_venv.sh rl --train --size 5

# Medium scale ($50 trades) - Phase 3
./run_venv.sh rl --train --size 50

# Full scale ($500 trades) - Phase 5 temporal architecture
./run_venv.sh rl --train --size 500

# Load from checkpoint
./run_venv.sh rl --train --load rl_model --size 500
```

### Inference (No Training)

```bash
./run_venv.sh rl --load rl_model --size 100
```

### Baselines

```bash
./run_venv.sh momentum
./run_venv.sh mean_revert
./run_venv.sh random
```

## Understanding Market Availability

### Why "No active markets!"?

**This is NORMAL** - means no 15-minute binary crypto markets (BTC, ETH, SOL, XRP) are currently active on Polymarket.

**Common reasons**:
- Late at night / early morning (low trading volume)
- Between market cycles (after expiry, before new ones)
- No active 15-minute binary crypto markets on Polymarket

### Market Time Windows

The system supports **configurable time windows** for trading:

**Default (45 minutes)**: Finds markets with 5-45 minutes of trading time
- **Extended (75+ minutes)**: Finds markets with up to 1+ hours of trading time

**Market types available**:
- **15-minute binary crypto markets** (BTC, ETH, SOL, XRP) - PRIMARY
- **30-minute markets** (if available)
- **1-hour markets** (if available)

### What Happens

**System automatically**:
1. Checks Polymarket API every 30 seconds
2. Finds active 15-minute binary crypto markets
3. Discards new markets as they become available
4. Subscribes to orderbook data
5. Starts trading when markets are found

**You do NOT need to**:
- Manually refresh anything
- Change any code
- Wait between market cycles

**Just wait** for markets to appear. They typically appear every 15 minutes.

### Current Status

**Checking availability**:
```bash
# Visit https://polymarket.com/crypto
# Look for 15-minute binary crypto markets (BTC, ETH, SOL, XRP)
# If markets are visible, they will appear in the system within ~1 minute
```

**When markets appear**, you'll see:
```
============================================================
STRATEGY: RL
============================================================

BTC 15m | 14.5m left
  UP: 0.520 | DOWN: 0.480

[Binance] Connected
[Polymarket CLOB] Connected

[15:00:05] RL
  PnL: $0.00 | Trades: 0 | Win: 0%

    OPEN BTC UP $2.50 @ 0.521
```

## Understanding Market Availability

### Why "No active markets!"?

**This is normal and expected** during certain times:
- Late at night / early morning (low trading volume)
- Between market cycles (after expiry, before new ones)
- No current 15-minute binary crypto markets on Polymarket

### Market Filtering

The system now supports **configurable time windows**:

**Default behavior** (45 minutes): Find markets with 5-45 minutes of trading time remaining

**Expanded support**: Markets with up to 1 hour of trading time are available but may not be the primary focus.

**Market types found**:
- 15-minute binary crypto markets (BTC, ETH, SOL, XRP) - **PRIMARY**
- 30-minute markets (if available)
- 1-hour markets (if available)
- Daily markets (if available)

### When Markets Become Active

The system **automatically**:
1. Checks Polymarket API every 30 seconds
2. Discovers new 15-minute binary crypto markets
3. Subscribes to orderbook data
4. Starts trading when markets are available
5. Shows active markets with prices and time remaining

**You do NOT need to do anything manually** - just wait for markets to appear.

### Expected Console Output

When markets are active:
```
============================================================
STRATEGY: RL
============================================================

BTC 15m | 14.5m left
  UP: 0.520 | DOWN: 0.480

ETH 15m | 14.5m left
  UP: 0.495 | DOWN: 0.505

[Binance] Connected
[Polymarket CLOB] Connected

[15:00:05] RL
  PnL: $0.00 | Trades: 0 | Win: 0%
  BTC: prob=0.521 vel=+0.010 | FLAT | 14.5m
  ETH: prob=0.495 vel=-0.005 | FLAT | 14.5m

    OPEN BTC UP $2.50 @ 0.521
    OPEN ETH DOWN $2.50 @ 0.505
```

## Training Progression

| Time | What to Expect |
|------|----------------|
| 0-5 min | Market discovery, connection to WebSockets |
| 5-15 min | First trades, building experience buffer |
| 15-30 min | First PPO update, policy starts learning |
| 30-60 min | Multiple updates, basic patterns emerge |
| 1-4 hr | Improved PnL, win rate ~20-25% |
| 4-10+ hr | Full convergence, potentially $50K+ PnL (Phase 5) |

## Monitoring

### Console Output

Real-time display of:
- PnL, trade count, win rate
- Per-asset probability and velocity
- Position status (FLAT/UP/DOWN)
- Time remaining in markets
- PPO update metrics (loss, entropy, KL, explained variance)

### CSV Logs

```bash
# Trade history
cat logs/trades_*.csv | head -20

# PPO updates
cat logs/updates_*.csv | tail -20
```

## Model Checkpoints

Auto-saved on Ctrl+C:
- `rl_model.safetensors` (weights)
- `rl_model_stats.npz` (stats)

## Troubleshooting

### "ModuleNotFoundError" Error

**Solution**: Always use `./run_venv.sh` wrapper script.

```bash
# Good:
./run_venv.sh rl --train --size 5

# Bad (will fail):
python run.py rl --train --size 5
```

### "No active markets!" 

**This is NORMAL**. Wait 30-60 seconds for new markets to appear, or check Polymarket website.

### "WebSocket connection failed"

- Check internet connection
- Binance and Polymarket APIs may be temporarily down
- Try again in a few minutes

### Entropy collapses (< 0.5)

Edit `strategies/rl_mlx.py`:
```python
self.entropy_coef = 0.10  # From 0.03
```

### KL divergence high (> 0.02)

Reduce learning rate:
```python
self.lr_actor = 5e-5  # From 1e-4
self.lr_critic = 1e-4  # From 3e-4
```

## File Structure

```
paper_trading_rl/
├── run_venv.sh                  # Wrapper script (USE THIS)
├── run.py                        # Main trading engine
├── strategies/
│   ├── rl_mlx.py                # PPO implementation
│   ├── base.py                   # Base classes
│   └── __init__.py
├── helpers/
│   ├── streamers.py              # WebSocket streams
│   └── polymarket_api.py          # Market discovery (configurable windows)
├── requirements.txt               # Dependencies
├── setup.sh                     # One-command setup
├── logs/                        # Auto-created CSV logs
├── rl_model.safetensors         # Saved weights (auto-generated)
└── rl_model_stats.npz           # Saved stats (auto-generated)
```

## Key Features

### Data Sources
- **Binance Futures WSS**: Real-time price, returns, order flow, CVD, volatility
- **Polymarket CLOB WSS**: Real-time orderbook, bid/ask, spread, imbalance
- **Multi-source Fusion**: Exploits cross-exchange latency between fast (Binance) and slow (Polymarket) markets

### PPO Implementation
- **Temporal Encoder**: Captures momentum from last 5 market states
- **Asymmetric Actor-Critic**: Larger critic (96) for better value estimation
- **Share-based PnL Reward**: Matches actual binary market economics
- **Sparse Rewards**: Only rewards on position close (no intermediate feedback)

### State Space (18 Dimensions)
- **Momentum (3)**: 1m, 5m, 10m returns
- **Order Flow (4)**: L1/L5 imbalance, trade flow, CVD acceleration
- **Microstructure (3)**: Spread %, trade intensity, large trade flags
- **Volatility (2)**: 5m volatility, expansion
- **Position (4)**: Has position, side, PnL, time remaining
- **Regime (2)**: Vol regime, trend regime

## Expected Results

Based on training journal (Phase 5 with temporal architecture):

| Trade Size | Duration | PnL | ROI | Win Rate |
|-------------|----------|------|-----|-----------|
| $5 | ~1 hr | $10.93 | 55% | 21.2% |
| $50 | ~1 hr | $23.10 | 12% | 15.6% |
| $500 | ~2 hr | $3,392 | 170% | 19.0% |
| $500 | 10+ hr | ~$50K | 2,500% | 23.3% |

**Important Notes**:
- Results vary by market conditions
- These are from original training session
- Real trading would see 20-50% performance degradation (slippage, latency, market impact)
- Paper trading assumes instant fills at mid-price

## Next Steps

1. Start small to verify system works:
   ```bash
   ./run_venv.sh rl --train --size 5
   ```

2. Wait for markets to appear (may take a few minutes)

3. Monitor console for trades and PPO updates

4. Stop with Ctrl+C when satisfied

5. Resume training:
   ```bash
   ./run_venv.sh rl --train --load rl_model --size 5
   ```

6. Scale up as needed:
   ```bash
   # Medium scale
   ./run_venv.sh rl --train --size 50
   
   # Full scale
   ./run_venv.sh rl --train --size 500
   ```

## Ready to Train!

The system is complete and working. Just run:

```bash
cd paper_trading_rl
./run_venv.sh rl --train --size 5
```

Wait for markets to appear and enjoy watching your RL agent learn to trade!
