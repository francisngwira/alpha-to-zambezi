# Market Microstructure: Treasury Futures Order Book (Demo)
# Francis Ngwira BA. Econ, MSF - Asset Management
#
# Demo: runs every order book function on ZT (2-year Treasury future), 13 June 2018

import datetime_utils
from api import Api
from order_book_analytics import (load, periodic_volume, ticks_per_period, weighted_book_balance,
                         tick_liquidity, maximum, minimum)


def main():
    symbol = 'ZT'
    api = load(symbol, '2018', '06', '13')
    timestamps = api.get_timestamps()
    print(f'{symbol} ({Api.get_instrument_name(symbol)}), tick size {Api.get_instrument_ticksize(symbol)}, '
          f'{len(timestamps)} ticks loaded\n')

    t_start = timestamps[5000]
    t_end = timestamps[5100]
    print('Start:', t_start, datetime_utils.convert_timestamp_to_dtstring(t_start))
    print('End:  ', t_end, datetime_utils.convert_timestamp_to_dtstring(t_end), '\n')

    print('periodic_volume(ZT, end, 100)          =', periodic_volume(symbol, t_end, 100))
    print('ticks_per_period(ZT, start, end)       =', ticks_per_period(symbol, t_start, t_end))
    print('weighted_book_balance(ZT, 10, end)     =', weighted_book_balance(symbol, 10, t_end))
    print('tick_liquidity(ZT, end, bid, 0, 2)     =', tick_liquidity(symbol, t_end, 'bid', 0, 2))
    print('tick_liquidity(ZT, end, ask, 0, 8)     =', tick_liquidity(symbol, t_end, 'ask', 0, 8))
    for field in ['price', 'qty', 'bid 0 price', 'ask 0 qty']:
        print(f'maximum(ZT, {field!r}, end, 100)'.ljust(39), '=', maximum(symbol, field, t_end, 100))
        print(f'minimum(ZT, {field!r}, end, 100)'.ljust(39), '=', minimum(symbol, field, t_end, 100))

    # order book at the end tick, to check the results by eye
    book = api.get_order_book(t_end)
    print('\nOrder book at end tick (level: bid price, bid size | ask price, ask size)')
    for d in range(10):
        b, a = book[f'bid_{d}'], book[f'ask_{d}']
        print(f'  {d}: {b[0]:.6f} {b[1]:>8} | {a[0]:.6f} {a[1]:>8}')


if __name__ == '__main__':
    main()
