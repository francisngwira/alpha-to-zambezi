# Exotic Options (Asian and Barrier): Monte Carlo

**Goal:** price 12 options (vanilla, Asian, and all 8 up/down, in/out barrier calls and puts) by simulating geometric Brownian motion paths, and compute their **delta, gamma and theta**.

## Approach
- 10,000 paths × 252 daily steps; up barrier 165 (1.5 × S), down barrier 82.5 (0.75 × S).
- Greeks by **bump and reprice** (finite differences).
- **Common random numbers:** the random seed is reset before every repricing, so V(S+h) and V(S−h) share the same random shocks. Without this, simulation noise swamps the differences and gamma, which divides by h², becomes meaningless.

## Results (10,000 paths)
| Option | Price | Delta | Gamma | Theta/yr |
|---|---|---|---|---|
| Vanilla Call | 19.0174 | 0.7623 | 0.0118 | −7.2895 |
| Vanilla Put | 4.4091 | −0.2352 | 0.0118 | −2.7034 |
| Asian Call | 13.6468 | 0.7887 | 0.0161 | −3.5016 |
| Asian Put | 1.7069 | −0.1846 | 0.0161 | −1.5181 |
| Up-and-Out Call | 12.0162 | 0.2363 | −0.0122 | 1.6400 |
| Down-and-In Put | 3.6337 | −0.2300 | 0.0121 | −5.1466 |

All 12 options are in `exercise2_output.txt`.

## Built-in checks
- Vanilla prices and Greeks agree with Black-Scholes (19.02 vs 19.31 for the call).
- **Knock-in + knock-out = vanilla** holds exactly for all four barrier pairs.
- Asian options are cheaper than vanilla, because averaging lowers volatility.

## Optional extra: vectorised version
[`fast-numpy-version/`](fast-numpy-version/) builds all paths as numpy arrays instead of Python loops, which makes it about **100x faster**. It runs 50,000 paths for every bump and reports standard errors. With more paths the vanilla call comes to 19.32, against 19.31 from Black-Scholes.

## Files
| File | Description |
|---|---|
| `monte_carlo_pricing_Ngwira_Francis.py` | Main pricer (runs on its own) |
| `fast-numpy-version/monte_carlo_pricing_Ngwira_Francis_fast.py` | Vectorised version |
| `exercise2_inputs.txt` / `exercise2_output.txt` | Inputs and full printed output |

*With thanks to Prof. Ahmad Namini. This project grew out of his Advanced Quantitative Analysis in Finance course at Brandeis.*
