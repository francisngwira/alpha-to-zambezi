# American Options: Binomial Tree

**Goal:** price European and American calls and puts on a CRR binomial tree, and compute **delta, gamma and theta directly from the tree** with no extra repricing.

## Approach
- Build terminal prices, step backwards through the tree, and check for early exercise at every node for American options.
- Save the option values at steps 1 and 2 of the tree. From those nodes:
  - **delta** = (f_u − f_d) / (S·u − S·d)
  - **gamma** = change in delta between the upper and lower halves of step 2
  - **theta** = (f_ud − f_0) / 2Δt, since node *ud* has the same stock price as today, two steps later
- Benchmark the European options against the Black-Scholes closed form.

## Results (500 steps)
| Option | Price | Delta | Gamma | Theta/yr |
|---|---|---|---|---|
| European Call | 19.3072 | 0.7599 | 0.0113 | −7.4933 |
| Black-Scholes | 19.3051 | 0.7600 | 0.0113 | −7.4893 |
| American Call | 19.3072 | 0.7599 | 0.0113 | −7.4933 |
| European Put | 4.4301 | −0.2401 | 0.0113 | −2.7367 |
| Black-Scholes | 4.4280 | −0.2400 | 0.0113 | −2.7332 |
| **American Put** | **4.6804** | −0.2583 | 0.0126 | −3.1151 |

**Takeaways:** the American call equals the European call, because it is never optimal to exercise a call on a non-dividend stock early. The American put is worth about 0.25 more than the European put, which is the value of the right to exercise early. A convergence study (5 to 2,000 steps) is in `exercise1_output.txt`.

## Files
| File | Description |
|---|---|
| `binomial_pricing_Ngwira_Francis.py` | Tree pricer, Greeks and Black-Scholes benchmark (runs on its own) |
| `exercise1_inputs.txt` / `exercise1_output.txt` | Inputs and full printed output |

*With thanks to Prof. Ahmad Namini. This project grew out of his Advanced Quantitative Analysis in Finance course at Brandeis.*
