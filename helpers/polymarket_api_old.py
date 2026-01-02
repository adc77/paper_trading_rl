import asyncio
import aiohttp
import certifi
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


async def get_15m_markets(assets: List[str]) -> List[Market]:
    url = "https://gamma-api.polymarket.com/markets"

    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            data = await response.json()

    markets = []
    now = datetime.now(timezone.utc)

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

        if (end_time - now).total_seconds() > 1000:
            continue

        if (end_time - now).total_seconds() < 300:
            continue

        outcome_tokens = m.get('outcome_tokens', [])

        if len(outcome_tokens) != 2:
            continue

        token_up = None
        token_down = None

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

    return markets[:4]
