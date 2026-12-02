# Efficient Frontier

**Goal:** build the long-only efficient frontier for four assets (A, B, C, D) and explain *why* diversification lowers risk without lowering expected return.

## Approach
1. **Estimation:** build the covariance matrix from volatilities and correlations (Σ = D·R·D).
2. **Diversification analysis:** compare portfolio volatility with the weighted-average volatility for several portfolios.
3. **Optimisation** with `scipy.optimize` (SLSQP, weights between 0 and 1, summing to 1): minimum variance, maximum Sharpe, and the full efficient frontier.
4. **Brute-force check:** every long-only mix in 5% steps (1,771 portfolios) is saved to `weight_grid_Ngwira_Francis.csv` and plotted against the optimised frontier.

## Key findings
- An equal-weight portfolio earns 9.25% with **12.35% volatility**, compared with 17.5% if all correlations were 1, a **5.15-point diversification benefit**.
- B and C are the most correlated pair (ρ = 0.60) and also the highest-return assets, so chasing return concentrates risk. The optimiser leans on asset D, which has low correlation with the others.
- The best Sharpe ratio on the grid (≈ 0.568) comes from about 25% A, 5% B, 15% C and 55% D.

## Charts
![Efficient frontier](efficient_frontier_Ngwira_Francis.png)
![Frontier weights](frontier_weights_Ngwira_Francis.png)
![Weight grid](weight_grid_Ngwira_Francis.png)

## Files
| File | Description |
|---|---|
| `efficient_frontier_Ngwira_Francis.py` | Full analysis (runs on its own) |
| `exercise1_output.txt` | Printed output |
| `weight_grid_Ngwira_Francis.csv` | All 1,771 grid portfolios |

*With thanks to Prof. Ahmad Namini. This project grew out of his Advanced Quantitative Analysis in Finance course at Brandeis.*
