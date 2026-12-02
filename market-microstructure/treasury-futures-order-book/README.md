# Order Book Analytics: 2-Year Treasury Futures (ZT)

**Goal:** write liquidity and order-flow functions on full-depth CME order book data for the 2-year Treasury future (ZT). The demo uses 13 June 2018, a day with 11,682 ticks.

## Functions (`order_book_analytics.py`)
| Function | What it measures |
|---|---|
| `periodic_volume(symbol, end, tick_lag)` | Traded volume over the last *n* ticks |
| `ticks_per_period(symbol, start, end)` | Number of book/trade updates between two times |
| `weighted_book_balance(symbol, depth, t)` | Depth-weighted ask − bid size. Negative means more resting size on the bid (buying pressure) |
| `tick_liquidity(symbol, t, side, from, to)` | Whether the gaps between price levels are all equal, i.e. a fully populated book with no empty levels |
| `maximum` / `minimum(symbol, field, end, tick_lag)` | Max/min of trade price, quantity or any book level over a window |

A detail worth noting: on 2018 dates the ZT book trades on a 1/128 grid, not the 1/256 tick in the API, because CME halved the ZT tick in January 2019. `tick_liquidity` compares gaps with each other rather than with a hard-coded tick size, so it works in both periods.

## Sample output (`demo_output.txt`)
```
periodic_volume(ZT, end, 100)          = 1270
weighted_book_balance(ZT, 10, end)     = -19457
tick_liquidity(ZT, end, bid, 0, 2)     = True
maximum(ZT, 'price', end, 100)          = 105.8515625
```

## Data
`tick_data_zt/ZT/2018/06/13/foreground.h5` (6.5 MB) holds one full trading day of ZT order book data: 11,682 ticks with 10 levels of bid and ask depth. That is the day the demo uses. The full course dataset (ZT and ZN, about 3.8 GB) is too large to host here.

## To run
`python run_demo.py`

`api.py` and `datetime_utils.py` are helper files provided by Prof. Namini as class code. They read the tick data and convert timestamps.

*With thanks to Prof. Ahmad Namini. This project grew out of his Advanced Quantitative Analysis in Finance course at Brandeis.*
