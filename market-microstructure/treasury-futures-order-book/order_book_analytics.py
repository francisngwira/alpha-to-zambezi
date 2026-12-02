"""
Market Microstructure: Treasury Futures (ZT) Order Book Analytics
Francis Ngwira BA. Econ, MSF - Asset Management

Functions built on top of the provided Api class (api.py):
    periodic_volume(symbol, ending_timestamp, tick_lag)
    ticks_per_period(symbol, starting_timestamp, ending_timestamp)
    weighted_book_balance(symbol, depth_levels, timestamp)
    tick_liquidity(symbol, timestamp, side, beginning_level, ending_level)
    maximum(symbol, field, ending_timestamp, tick_lag)
    minimum(symbol, field, ending_timestamp, tick_lag)

Conventions
- A "tick" is one row of the data file (one update of the book/trades).
- A window of `tick_lag` ticks ending at `ending_timestamp` includes the
  ending tick itself, i.e. the last `tick_lag` rows up to and including it.
- If a timestamp is not exactly in the data, the last tick at or before it
  is used (the book "as of" that time).
"""
import re

import numpy as np

from api import Api

# one loaded Api object per symbol, so functions can take `symbol` as in the spec
_books = {}


# region helpers

def load(symbol, year, month, day):
    """Load one trading day for a symbol and register it for the functions below."""
    if not Api.is_instrument_valid(symbol):
        raise ValueError(f'Unknown symbol {symbol}')
    api = Api()
    api.load_h5(symbol, year, month, day)
    _books[symbol] = api
    return api


def _api(symbol):
    if symbol not in _books:
        raise ValueError(f'{symbol} not loaded - call load({symbol!r}, year, month, day) first')
    return _books[symbol]


def _col(api, base):
    """Full column name, e.g. 'trade_price' -> 'trade_price_114'."""
    return f'{base}_{api.append_number}'


def _position(api, timestamp):
    """Row position of the last tick at or before `timestamp`."""
    pos = api.df.index.searchsorted(timestamp, side='right') - 1
    if pos < 0:
        raise ValueError('timestamp is before the first tick of the day')
    return pos


def _window(api, ending_timestamp, tick_lag):
    """The last `tick_lag` ticks ending at (and including) ending_timestamp."""
    if tick_lag < 1:
        raise ValueError('tick_lag must be at least 1')
    end = _position(api, ending_timestamp)
    start = max(0, end - tick_lag + 1)
    return api.df.iloc[start:end + 1]


def _field_series(api, window, field):
    """Turn a field name such as 'price', 'qty', 'bid 0 price', 'ask_3_qty'
    into a series of values over the window."""
    f = field.strip().lower().replace(' ', '_')
    if f in ('price', 'trade_price'):
        return window[_col(api, 'trade_price')]
    if f in ('qty', 'trade_qty', 'volume'):
        return window[_col(api, 'trade_qty_buy')] + window[_col(api, 'trade_qty_sell')]
    if f in ('count', 'trade_count'):
        return window[_col(api, 'trade_count_buy')] + window[_col(api, 'trade_count_sell')]
    m = re.fullmatch(r'(bid|ask)_(\d)_(price|qty|count)', f)
    if m:
        side, level, kind = m.groups()
        return window[_col(api, f'book_{kind}_{side}_{level}')]
    if _col(api, f) in window.columns:          # any raw column, e.g. 'trade_qty_buy'
        return window[_col(api, f)]
    raise ValueError(f'Unknown field {field!r}')

# endregion


def periodic_volume(symbol, ending_timestamp, tick_lag):
    """Sum of trade sizes (buys + sells) over the last `tick_lag` ticks."""
    api = _api(symbol)
    w = _window(api, ending_timestamp, tick_lag)
    volume = w[_col(api, 'trade_qty_buy')].sum() + w[_col(api, 'trade_qty_sell')].sum()
    return int(volume)


def ticks_per_period(symbol, starting_timestamp, ending_timestamp):
    """How many ticks passed between the two timestamps."""
    if ending_timestamp < starting_timestamp:
        raise ValueError('ending_timestamp is before starting_timestamp')
    api = _api(symbol)
    return int(_position(api, ending_timestamp) - _position(api, starting_timestamp))


def weighted_book_balance(symbol, depth_levels, timestamp):
    """sum over d = 0..depth-1 of (depth - d) * (ask_size_d - bid_size_d).
    Positive -> more resting size on the ask (selling pressure);
    negative -> more on the bid (buying pressure). Top levels weigh most."""
    if not 1 <= depth_levels <= 10:
        raise ValueError('depth_levels must be between 1 and 10')
    api = _api(symbol)
    row = api.df.iloc[_position(api, timestamp)]
    balance = 0
    for d in range(depth_levels):
        ask_size = row[_col(api, f'book_qty_ask_{d}')]
        bid_size = row[_col(api, f'book_qty_bid_{d}')]
        balance += (depth_levels - d) * (ask_size - bid_size)
    return int(balance)


def tick_liquidity(symbol, timestamp, side, beginning_level, ending_level):
    """True if the price gaps between adjacent levels are all equal.
    Example (bid, 0, 2): bid0-bid1 == bid1-bid2 == bid2-bid3.
    Equal gaps suggest that gap is the minimum tick size, i.e. a liquid,
    fully populated book with no empty price levels.

    Note: on 2018 dates the ZT book is on a 1/128 grid, not the 1/256 in api.py.
    CME halved the ZT tick to 1/8 of a 32nd on 14 Jan 2019. This function compares
    gaps to each other, not to the api.py tick size, so it works for both periods."""
    side = side.lower()
    if side not in ('bid', 'ask'):
        raise ValueError("side must be 'bid' or 'ask'")
    if not 0 <= beginning_level <= ending_level <= 8:
        raise ValueError('need 0 <= beginning_level <= ending_level <= 8 (ending_level + 1 is compared)')
    api = _api(symbol)
    row = api.df.iloc[_position(api, timestamp)]
    prices = [row[_col(api, f'book_price_{side}_{d}')]
              for d in range(beginning_level, ending_level + 2)]
    gaps = np.abs(np.diff(prices))
    return bool(np.allclose(gaps, gaps[0]))


def maximum(symbol, field, ending_timestamp, tick_lag):
    """Maximum of a field (price, qty, 'bid 0 price', ...) over the last `tick_lag` ticks."""
    api = _api(symbol)
    return float(_field_series(api, _window(api, ending_timestamp, tick_lag), field).max())


def minimum(symbol, field, ending_timestamp, tick_lag):
    """Minimum of a field (price, qty, 'bid 0 price', ...) over the last `tick_lag` ticks."""
    api = _api(symbol)
    return float(_field_series(api, _window(api, ending_timestamp, tick_lag), field).min())
