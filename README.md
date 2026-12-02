# Alpha to Zambezi

*Quantitative finance, from global markets to frontier economies.*

A growing collection of quantitative finance projects in Python covering fixed income, derivatives, portfolio construction and market microstructure. Each project has a short write-up, the code, and the results it produces.

**Francis Ngwira**, MS Finance (Asset Management), Brandeis University

![Efficient frontier](images/efficient_frontier.png)

## Projects

### Fixed Income
| Project | What it does | Key methods |
|---|---|---|
| [Treasury term structure](fixed-income/treasury-term-structure/) | Builds a 3-month spot, forward and discount curve out to 30 years, checked by 16 automated tests | Bootstrapping, interpolation, compounding conversions |

### Derivatives
| Project | What it does | Key methods |
|---|---|---|
| [American options: binomial tree](derivatives/binomial-american-options/) | European and American option prices, with Greeks taken straight from the tree | CRR tree, Black-Scholes benchmark, convergence study |
| [Exotic options: Monte Carlo](derivatives/monte-carlo-exotic-options/) | 12 Asian and barrier options and their Greeks, plus a vectorised version that runs about 100x faster | Monte Carlo, common random numbers, bump-and-reprice |

### Portfolio Construction
| Project | What it does | Key methods |
|---|---|---|
| [Efficient frontier](portfolio-construction/efficient-frontier/) | Long-only mean-variance optimisation, diversification analysis and a 1,771-portfolio grid | SLSQP, minimum variance, maximum Sharpe |
| [Black-Litterman](portfolio-construction/black-litterman/) | Reproduces the He & Litterman example: "Germany outperforms the rest of Europe by 5%" | Reverse optimisation, investor views, tangency portfolios |

### Market Microstructure
| Project | What it does | Key methods |
|---|---|---|
| [Treasury futures order book](market-microstructure/treasury-futures-order-book/) | Liquidity and order-flow measures on CME 2-year Treasury futures (ZT) tick data | Order book depth, book imbalance, tick analysis |

## Running the code

```bash
pip install -r requirements.txt
cd derivatives/binomial-american-options
python binomial_pricing_Ngwira_Francis.py
```

Every project runs as it is. A few helper files provided as class code by Prof. Ahmad Namini are included and marked at the top of each file.

## Thank you

The projects listed so far began in **Advanced Quantitative Analysis in Finance** at Brandeis (Fall 2026). A sincere thank-you to **Prof. Ahmad Namini** for a course that made quant finance come alive, for the class code these projects grew from, and for his encouragement to share the work. Thanks again, Prof. Namini, the man who introduced me to quant.
