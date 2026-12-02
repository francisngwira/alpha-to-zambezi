# Treasury Term Structure (3-Month Grid)

**Goal:** extend the class's 6-month Treasury curve to a **3-month grid** (120 points out to 30 years), giving spot rates, 3-month forward rates and discount factors.

## Approach
1. Bootstrap the semi-annual spot curve from the 1y–30y par bonds (`bonds.txt`).
2. Place the 3-month and 9-month bills (`bills.txt`) on the grid, converting simple interest into the chosen compounding.
3. Fill the remaining quarterly points by linear interpolation.
4. Compute discount factors and 3-month forward rates from the curve, all converted through the growth of $1 so the compounding conventions (semi-annual or quarterly) stay consistent.

## Reasonableness checks (all PASS)
`TermStructure.check_reasonableness()` runs seven tests, including:
- every bond and bill reprices to its market price using the new discount factors;
- two consecutive 3-month forwards compound exactly to the 6-month forward;
- rolling $1 through every 3-month forward rebuilds every spot rate;
- discount factors strictly decrease and all forwards are positive.

## Output
![3-month term structure](term_structure_3M_charts.png)

Panels: spot curve (0–30y and a zoom on 0–5y, coloured by where each point came from), 3-month vs 6-month forwards, and discount factors.

## Files
| File | Description |
|---|---|
| `Driver_Ngwira_Francis.py` | Runs the build, prints the tables and checks, and draws the charts |
| `term_structure.py` | `TermStructure` class: bootstrapping, interpolation, forwards, checks |
| `bills.txt`, `bonds.txt` | Market inputs |
| `bill.py`, `bond.py`, `read_bond_info.py` | Helper files provided by Prof. Namini as class code |

**To run:** `python Driver_Ngwira_Francis.py`

*With thanks to Prof. Ahmad Namini. This project grew out of his Advanced Quantitative Analysis in Finance course at Brandeis.*
