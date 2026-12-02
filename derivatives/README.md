# Derivatives

- [`binomial-american-options/`](binomial-american-options/): a Cox-Ross-Rubinstein tree for European and American options, with Greeks taken from the tree itself.
- [`monte-carlo-exotic-options/`](monte-carlo-exotic-options/): Monte Carlo pricing of Asian and barrier options, with Greeks computed by bump-and-reprice.

Both use S = 110, K = 100, r = 5%, σ = 25%, T = 1 year, so results can be compared across methods and against Black-Scholes.
