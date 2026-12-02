# Black-Litterman

**Goal:** reproduce the classic He & Litterman (Goldman Sachs) example. Seven country equity indices, with one investor view: **"Germany will outperform the rest of Europe (France + UK, cap-weighted) by 5%."**

## Approach
1. **Reverse optimisation:** implied equilibrium returns Π = δΣw_mkt (δ = 2.5, τ = 0.05). These match the lecture slide to within rounding.
2. **Traditional Markowitz** for comparison: tiny changes in expected returns produce extreme, unstable weights (e.g. −33% to +60% in Germany).
3. **Add the view:** P, Q and Ω = diag(τPΣPᵀ).
4. **Posterior returns and weights**, plus tangency-portfolio checks.

## Results (%)
| | AUS | CAN | FRA | GER | JAP | UK | USA |
|---|---|---|---|---|---|---|---|
| Equilibrium Π | 3.94 | 6.92 | 8.36 | 9.03 | 4.30 | 6.77 | 7.56 |
| Black-Litterman E(R) | 4.33 | 7.58 | 9.29 | 11.04 | 4.51 | 6.95 | 8.07 |
| Market weight | 1.60 | 2.20 | 5.20 | 5.50 | 11.60 | 12.40 | 61.50 |
| **BL weight w\*** | 1.52 | 2.10 | −3.97 | **35.43** | 11.05 | −9.46 | 58.57 |

**Takeaway:** only the assets named in the view move. Germany goes overweight and France and the UK go underweight, while every other country stays at its market weight (scaled by 1/(1+τ)). This intuitive, stable behaviour is exactly what Markowitz lacks.

## Charts
![Markowitz](slide17_markowitz_Ngwira_Francis.png)
![Black-Litterman](slide18_black_litterman_Ngwira_Francis.png)
![Frontiers](bl_frontiers_Ngwira_Francis.png)

## Files
| File | Description |
|---|---|
| `black_litterman_Ngwira_Francis.py` | Full model (runs on its own) |
| `bl_assets.csv`, `bl_covariance.csv` | Inputs: volatilities, market weights, covariance |
| `exercise2_output.txt` | Printed output |

*With thanks to Prof. Ahmad Namini. This project grew out of his Advanced Quantitative Analysis in Finance course at Brandeis.*
