import requests
from datetime import datetime, timezone
from typing import List
from dataclasses import dataclass


@dataclass
class Market:
    condition_id: str
    asset: str
    token_up: str
    token_down: str
    price_up: float
    price_down: float
    end_time: datetime


def get_15m_markets(assets: List[str], max_time_remaining: float = 45.0) -> List[Market]:
    url = "https://gamma-api.polymarket.com/markets"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"[Polymarket API] Error: {e}")
        return []

    markets = []
    now = datetime.now(timezone.utc)

    print(f"[Polymarket API] Total markets returned: {len(data)}")
    print(f"[Polymarket API] Max time remaining filter: {max_time_remaining/60:.1f} minutes")

    # Count markets by time range
    count_15m = 0
    count_30m = 0
    count_45m = 0
    count_1h = 0

    for m in data:
        if not m.get('active'):
            continue

        if not m.get('question'):
            continue

        question = m['question'].lower()
        asset = None

        for a in assets:
            if a.lower() in question:
                asset = a
                break

        if not asset:
            continue

        if not m.get('end_date_iso'):
            continue

        end_time = datetime.fromisoformat(m['end_date_iso'].replace('Z', '+00:00'))
        time_left = (end_time - now).total_seconds()

        # Skip markets ending too far in future (> max_time_remaining)
        if time_left > max_time_remaining * 60:
            continue

        # Skip markets ending too soon (< 1 minute)
        if time_left < 60:
            continue

        # Count by time range
        if time_left <= 900:  # 15 minutes
            count_15m += 1
        elif time_left <= 1800:  # 30 minutes
            count_30m += 1
        elif time_left <= 2700:  # 45 minutes
            count_45m += 1
        else:  # 1 hour
            count_1h += 1

        # Check if it's a 15-min binary crypto market
        is_15m = '15m' in m.get('question', '').lower() or '15 minute' in m.get('question', '').lower()
        is_crypto = any(a.lower() in m.get('question', '').lower() for a in ['bitcoin', 'ethereum', 'solana', 'ripple'])

        if not (is_15m and is_crypto):
            continue

        outcome_tokens = m.get('outcome_tokens', [])

        if len(outcome_tokens) != 2:
            continue

        token_up = None
        token_down = None
        price_up = 0.0
        price_down = 0.0

        if m.get('outcome_type') == 'BINARY':
            yes_token = None
            no_token = None

            for token in outcome_tokens:
                if 'YES' in token.get('outcome', '').upper():
                    yes_token = token
                elif 'NO' in token.get('outcome', '').upper():
                    no_token = token

            if yes_token and no_token:
                token_up = yes_token.get('token_id')
                token_down = no_token.get('token_id')
                price_up = yes_token.get('price', 0)
                price_down = no_token.get('price', 0)
        else:
            continue

        if not token_up or not token_down:
            continue

        market = Market(
            condition_id=m['condition_id'],
            asset=asset,
            token_up=token_up,
            token_down=token_down,
            price_up=price_up,
            price_down=price_down,
            end_time=end_time
        )

        markets.append(market)

    print(f"[Polymarket API] Found markets: {len(markets)}")
    print(f"[Polymarket API] Time distribution:")
    print(f"  - 15-min: {count_15m}")
    print(f"  - 30-min: {count_30m}")
    print(f"  - 45-min: {count_45m}")
    print(f"  - 1-hour: {count_1h}")

    # Return up to 4 markets
    markets.sort(key=lambda m: m.end_time)
    return markets[:4]
