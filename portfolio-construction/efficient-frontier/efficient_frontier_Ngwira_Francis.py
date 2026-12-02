# Advanced Quantitative Analysis in Finance - Portfolio Optimization
# Francis Ngwira
# October 18, 2026
# Efficient Frontier (long-only mean-variance optimization)
#
# portfolio performance -> min variance -> max Sharpe -> efficient_return -> efficient_frontier
# using scipy.optimize.minimize with SLSQP, bounds (0, 1) and a sum-to-one constraint.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as sco

# save outputs next to this script, whatever Spyder's working directory is
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------------------------
# Part 1 - Estimation
# ----------------------------------------------------------------------------------------------

def covariance_from_vols_and_correlations(volatilities, correlations):
    """ Sigma = D * R * D, where D = diag(volatilities) and R = correlation matrix.
        Element by element: Sigma_ij = rho_ij * sigma_i * sigma_j """
    d = np.diag(volatilities)
    return d @ correlations @ d


def estimate_from_prices(prices, periods_per_year=252):
    """ OPTIONAL - the 'real data' route. prices is a DataFrame (dates x tickers).
        Returns annualized expected returns and covariance, same scaling as the class notebook. """
    returns = prices.pct_change().dropna()
    mean_returns = returns.mean() * periods_per_year
    cov_matrix = returns.cov() * periods_per_year
    return mean_returns.values, cov_matrix.values


def most_correlated_pair(names, correlations):
    """ Scan the upper triangle of the correlation matrix and return the largest off-diagonal entry. """
    best = (None, None, -2.0)
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            if correlations[i, j] > best[2]:
                best = (names[i], names[j], correlations[i, j])
    return best


# ----------------------------------------------------------------------------------------------
# Part 2 - Portfolio return / risk
# ----------------------------------------------------------------------------------------------

def portfolio_performance(weights, mean_returns, cov_matrix):
    """ E[Rp] = w'mu  and  sigma_p = sqrt(w' Sigma w). Inputs are already annual, so no *252 here. """
    ret = weights @ mean_returns
    vol = np.sqrt(weights @ cov_matrix @ weights)
    return vol, ret


def portfolio_volatility(weights, mean_returns, cov_matrix):
    return portfolio_performance(weights, mean_returns, cov_matrix)[0]


# ----------------------------------------------------------------------------------------------
# Part 3 & 4 - Optimizations (long only: bounds 0..1, weights sum to 1)
# ----------------------------------------------------------------------------------------------

def long_only_setup(num_assets):
    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0}]
    bounds = tuple((0.0, 1.0) for _ in range(num_assets))
    x0 = np.ones(num_assets) / num_assets
    return constraints, bounds, x0


def min_variance(mean_returns, cov_matrix):
    """ GMV: min w'Sigma w  s.t. 1'w = 1, w >= 0 """
    n = len(mean_returns)
    constraints, bounds, x0 = long_only_setup(n)
    result = sco.minimize(portfolio_volatility, x0, args=(mean_returns, cov_matrix),
                          method='SLSQP', bounds=bounds, constraints=constraints,
                          options={'ftol': 1e-12, 'maxiter': 500})
    if not result.success:
        raise Exception(result.message)
    return result.x


def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    vol, ret = portfolio_performance(weights, mean_returns, cov_matrix)
    return -(ret - risk_free_rate) / vol


def max_sharpe_ratio(mean_returns, cov_matrix, risk_free_rate):
    """ Tangency: max (w'mu - rf)/sqrt(w'Sigma w)  s.t. 1'w = 1, w >= 0 """
    n = len(mean_returns)
    constraints, bounds, x0 = long_only_setup(n)
    result = sco.minimize(neg_sharpe_ratio, x0, args=(mean_returns, cov_matrix, risk_free_rate),
                          method='SLSQP', bounds=bounds, constraints=constraints,
                          options={'ftol': 1e-12, 'maxiter': 500})
    if not result.success:
        raise Exception(result.message)
    return result.x


def efficient_return(mean_returns, cov_matrix, target):
    """ min w'Sigma w  s.t. w'mu = target, 1'w = 1, w >= 0 """
    n = len(mean_returns)
    constraints, bounds, x0 = long_only_setup(n)
    constraints.append({'type': 'eq', 'fun': lambda x: x @ mean_returns - target})
    result = sco.minimize(portfolio_volatility, x0, args=(mean_returns, cov_matrix),
                          method='SLSQP', bounds=bounds, constraints=constraints,
                          options={'ftol': 1e-12, 'maxiter': 500})
    if not result.success:
        raise Exception(f'target {target:.4f}: {result.message}')
    return result.x


def efficient_frontier(mean_returns, cov_matrix, returns_range):
    """ Solve one optimization per target return; returns (vols, rets, weights) arrays. """
    vols, weights = [], []
    for target in returns_range:
        w = efficient_return(mean_returns, cov_matrix, target)
        weights.append(w)
        vols.append(portfolio_volatility(w, mean_returns, cov_matrix))
    return np.array(vols), np.array(returns_range), np.array(weights)


# ----------------------------------------------------------------------------------------------
# Part 2 extension - systematic weight grid (instead of random portfolios)
# ----------------------------------------------------------------------------------------------

def weight_grid(num_assets, step=0.05):
    """ Every long-only weight vector whose weights are multiples of `step` and sum to 1.
        Works with integer 'units' to avoid floating-point drift: with step = 0.05 there are
        20 units to share among the assets, e.g. (20,0,0,0), (19,1,0,0), ..., (5,5,5,5), ...
        Count = C(units + n - 1, n - 1): 286 portfolios for step 10%, 1,771 for step 5%. """
    units = int(round(1.0 / step))
    grid = []

    def build(prefix, remaining, slots_left):
        if slots_left == 1:                     # last asset takes whatever is left
            grid.append(prefix + [remaining])
            return
        for k in range(remaining, -1, -1):      # 100%, 95%, ... 0% for this asset
            build(prefix + [k], remaining - k, slots_left - 1)

    build([], units, num_assets)
    return np.array(grid) / units


def evaluate_portfolios(weights_matrix, names, mean_returns, cov_matrix, risk_free_rate):
    """ Return, volatility and Sharpe for every row of weights_matrix, as a DataFrame. """
    rets = weights_matrix @ mean_returns
    vols = np.sqrt(np.einsum('ij,jk,ik->i', weights_matrix, cov_matrix, weights_matrix))
    df = pd.DataFrame(weights_matrix, columns=names)
    df['E[Rp]'] = rets
    df['sigma_p'] = vols
    df['Sharpe'] = (rets - risk_free_rate) / vols
    return df


def plot_weight_grid(names, mean_returns, cov_matrix, grid_df, frontier, named, step,
                     file_name='weight_grid_Ngwira_Francis.png'):
    """ Every grid portfolio (coloured by Sharpe), the named Part 2 portfolios
        and the optimized frontier on one chart. """
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(grid_df['sigma_p'], grid_df['E[Rp]'], c=grid_df['Sharpe'], cmap='YlGnBu',
                    s=12, alpha=0.6, label=f'All {len(grid_df):,} portfolios ({step:.0%} steps)')
    plt.colorbar(sc, label='Sharpe ratio')

    ax.plot(frontier[0], frontier[1], color='black', lw=2, label='Optimized efficient frontier')

    markers = ['D', 's', '^', 'v', 'P', 'X', 'h']
    for (label, w), m in zip(named.items(), markers):
        vol, ret = portfolio_performance(np.array(w), mean_returns, cov_matrix)
        ax.scatter(vol, ret, marker=m, s=110, edgecolor='black', zorder=4, label=label)

    asset_vols = np.sqrt(np.diag(cov_matrix))
    for k, name in enumerate(names):
        ax.annotate(name, (asset_vols[k], mean_returns[k]), xytext=(8, -4), textcoords='offset points',
                    fontsize=12, fontweight='bold')

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.1%}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.1%}'))
    ax.set_xlabel('Volatility (annualized)')
    ax.set_ylabel('Expected return (annualized)')
    ax.set_title(f'Every long-only portfolio on a {step:.0%} weight grid')
    ax.grid(True, alpha=0.3)
    legend = ax.legend(loc='lower right', fontsize=8)
    # make the grid's legend dot visible (attribute name differs across matplotlib versions)
    handles = getattr(legend, 'legend_handles', None) or getattr(legend, 'legendHandles', [])
    if handles:
        handles[0].set_color('tab:blue')
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, file_name), dpi=150)
    plt.show()


# ----------------------------------------------------------------------------------------------
# Printing and plotting helpers
# ----------------------------------------------------------------------------------------------

def print_portfolio(title, names, weights, mean_returns, cov_matrix, risk_free_rate):
    vol, ret = portfolio_performance(weights, mean_returns, cov_matrix)
    print('-' * 80)
    print(title)
    print(f'Expected return: {ret:.4%}   Volatility: {vol:.4%}   '
          f'Sharpe (rf={risk_free_rate:.0%}): {(ret - risk_free_rate) / vol:.4f}')
    print(pd.DataFrame({'weight': np.round(weights * 100, 2)}, index=names).T.to_string())


def plot_frontier(names, mean_returns, cov_matrix, risk_free_rate, frontier, gmv_w, tan_w, ew_w,
                  file_name='efficient_frontier_Ngwira_Francis.png'):
    asset_vols = np.sqrt(np.diag(cov_matrix))
    gmv_vol, gmv_ret = portfolio_performance(gmv_w, mean_returns, cov_matrix)
    tan_vol, tan_ret = portfolio_performance(tan_w, mean_returns, cov_matrix)
    ew_vol, ew_ret = portfolio_performance(ew_w, mean_returns, cov_matrix)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(frontier[0], frontier[1], color='black', lw=2, label='Efficient frontier (long only)')

    ax.scatter(asset_vols, mean_returns, s=120, color='tab:blue', zorder=3, label='Individual assets')
    for i, name in enumerate(names):
        ax.annotate(name, (asset_vols[i], mean_returns[i]), xytext=(8, 0), textcoords='offset points')

    ax.scatter(ew_vol, ew_ret, marker='D', s=110, color='tab:orange', zorder=3, label='Equal weight')
    ax.scatter(gmv_vol, gmv_ret, marker='*', s=400, color='tab:green', zorder=4, label='GMV')
    ax.scatter(tan_vol, tan_ret, marker='*', s=400, color='tab:red', zorder=4, label='Tangency (max Sharpe)')

    # Capital Market Line: from (0, rf) through the tangency portfolio
    sharpe = (tan_ret - risk_free_rate) / tan_vol
    x = np.linspace(0, max(asset_vols) * 1.05, 100)
    ax.plot(x, risk_free_rate + sharpe * x, linestyle='--', color='tab:red', label=f'CML (slope = {sharpe:.3f})')

    ax.set_xlim(0, max(asset_vols) * 1.1)
    ax.set_ylim(0, max(mean_returns) * 1.25)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.set_xlabel('Volatility (annualized)')
    ax.set_ylabel('Expected return (annualized)')
    ax.set_title('Efficient Frontier, GMV, Tangency Portfolio and CML')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, file_name), dpi=150)
    plt.show()


def plot_frontier_weights(names, frontier, file_name='frontier_weights_Ngwira_Francis.png'):
    """ Stacked area: how the optimal weights change as we move up the frontier. """
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(frontier[1], frontier[2].T, labels=names, alpha=0.85)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.1%}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.set_xlabel('Target expected return')
    ax.set_ylabel('Weight')
    ax.set_title('Composition of frontier portfolios')
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, file_name), dpi=150)
    plt.show()


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------

def main():
    risk_free_rate = 0.03
    names = ['A', 'B', 'C', 'D']
    mean_returns = np.array([0.08, 0.10, 0.12, 0.07])
    volatilities = np.array([0.15, 0.20, 0.25, 0.10])
    correlations = np.array([[1.0, 0.3, 0.2, 0.1],
                             [0.3, 1.0, 0.6, 0.2],
                             [0.2, 0.6, 1.0, 0.1],
                             [0.1, 0.2, 0.1, 1.0]])

    # ---------------- Part 1 - Estimation ----------------
    cov_matrix = covariance_from_vols_and_correlations(volatilities, correlations)
    print('=' * 80)
    print('PART 1 - ESTIMATION')
    print('Expected returns vector (mu)')
    print(pd.DataFrame({'mu': mean_returns}, index=names).T.to_string())
    print('\nCovariance matrix (Sigma = D R D)')
    print(pd.DataFrame(cov_matrix, index=names, columns=names).round(6).to_string())
    a, b, rho = most_correlated_pair(names, correlations)
    print(f'\nMost correlated pair: {a} and {b} (rho = {rho:.2f})')

    # Why it matters: same 50/50 mix of the pair, three different correlations
    i, j = names.index(a), names.index(b)
    s_i, s_j = volatilities[i], volatilities[j]

    def vol_5050(r):
        return np.sqrt(0.25 * s_i ** 2 + 0.25 * s_j ** 2 + 2 * 0.25 * r * s_i * s_j)

    print(f'50/50 {a}+{b} volatility:  rho = 0 -> {vol_5050(0):.2%}   '
          f'actual rho = {rho:.1f} -> {vol_5050(rho):.2%}   rho = 1 -> {vol_5050(1):.2%}')
    print(f'Why it matters: {a} and {b} tend to move together, so holding both gives little\n'
          f'diversification - their bad years tend to coincide. At rho = {rho:.1f} the 50/50 mix keeps\n'
          f'most of the risk it would have at rho = 1. They are also the two highest-return assets,\n'
          f'so chasing return by loading up on both concentrates risk. The optimizer therefore leans\n'
          f'on the low-correlation asset D (rho 0.1-0.2 with the others) to bring volatility down.')

    # ---------------- Part 2 - Portfolio return / risk ----------------
    print('\n' + '=' * 80)
    print('PART 2 - PORTFOLIO RETURN AND RISK FOR DIFFERENT WEIGHTS')
    test_portfolios = {
        'Equal weight (25/25/25/25)': [0.25, 0.25, 0.25, 0.25],
        '100% A':                     [1.00, 0.00, 0.00, 0.00],
        '100% D':                     [0.00, 0.00, 0.00, 1.00],
        'B + C only (50/50)':         [0.00, 0.50, 0.50, 0.00],
        'A + D only (50/50)':         [0.50, 0.00, 0.00, 0.50],
        'Growth tilt (10/30/50/10)':  [0.10, 0.30, 0.50, 0.10],
        'Defensive (30/10/10/50)':    [0.30, 0.10, 0.10, 0.50],
    }
    rows = []
    for label, w in test_portfolios.items():
        w = np.array(w)
        vol, ret = portfolio_performance(w, mean_returns, cov_matrix)
        weighted_avg_vol = w @ volatilities          # what risk would be if every rho were 1
        rows.append([label, ret, vol, weighted_avg_vol, weighted_avg_vol - vol])
    table = pd.DataFrame(rows, columns=['Portfolio', 'E[Rp]', 'sigma_p', 'Wtd avg sigma',
                                        'Diversification benefit']).set_index('Portfolio')
    print((table * 100).round(2).to_string())
    print('(all figures in %; "Wtd avg sigma" = w\'sigma, the volatility if all correlations were 1)')

    # Explain: why diversification reduces variance even if expected returns do not change
    ew = np.array(test_portfolios['Equal weight (25/25/25/25)'])
    ew_vol, ew_ret = portfolio_performance(ew, mean_returns, cov_matrix)
    own_var = np.sum(ew ** 2 * volatilities ** 2)                 # sum of w_i^2 sigma_i^2
    cross_var = ew @ cov_matrix @ ew - own_var                     # sum of w_i w_j rho_ij sigma_i sigma_j
    cross_var_rho1 = (ew @ volatilities) ** 2 - own_var            # same cross terms if every rho = 1
    print('\nWhy diversification reduces variance even though expected returns do not change:')
    print(f'  Return is linear in the weights:   E[Rp] = w\'mu = {ew_ret:.2%} for equal weights - exactly the\n'
          f'  average of the four returns. Mixing assets can never "lose" expected return this way.')
    print(f'  Variance is not linear:  w\'Sigma w = sum w_i^2 sigma_i^2  +  sum over i!=j of w_i w_j rho_ij sigma_i sigma_j')
    print(f'  Equal weights: own-risk terms = {own_var:.5f}; cross terms = {cross_var:.5f} with the actual rho,\n'
          f'  but {cross_var_rho1:.5f} if every rho were 1. Because every rho < 1, the cross terms shrink and\n'
          f'  part of each asset\'s ups and downs is offset by the others.')
    print(f'  Result: sigma_p = {ew_vol:.2%} vs a weighted-average sigma of {ew @ volatilities:.2%} - the same\n'
          f'  {ew_ret:.2%} expected return for {ew @ volatilities - ew_vol:.2%} less volatility. The lower the\n'
          f'  correlations, the bigger this benefit; only if all rho = 1 would diversification do nothing.')

    # ---------------- Part 2 extension - systematic weight grid ----------------
    step = 0.05
    def pct(df):
        out = df.copy()
        cols = [c for c in out.columns if c != 'Sharpe']
        out[cols] = (out[cols] * 100).round(2)
        if 'Sharpe' in out:
            out['Sharpe'] = out['Sharpe'].round(4)
        return out.to_string(index=False)

    grid_df = evaluate_portfolios(weight_grid(len(names), step), names, mean_returns, cov_matrix,
                                  risk_free_rate)
    grid_df.to_csv(os.path.join(HERE, 'weight_grid_Ngwira_Francis.csv'), index=False, float_format='%.6f')
    print('\n' + '-' * 80)
    print(f'Full grid: every long-only mix of A, B, C, D in {step:.0%} steps = {len(grid_df):,} portfolios '
          f'(saved to weight_grid_Ngwira_Francis.csv)')
    print('\nLowest volatility on the grid')
    print(pct(grid_df.nsmallest(5, 'sigma_p')))
    print('\nHighest Sharpe ratio on the grid')
    print(pct(grid_df.nlargest(5, 'Sharpe')))
    print('\nHighest volatility on the grid')
    print(pct(grid_df.nlargest(3, 'sigma_p')))
    print('(weights, E[Rp] and sigma_p in %)')
    print('(compare with the exact optimizer answers in Part 4 - the grid gets close, the optimizer is exact)')

    # ---------------- Part 4 - Key portfolios (needed before the frontier grid) ----------------
    gmv_w = min_variance(mean_returns, cov_matrix)
    tan_w = max_sharpe_ratio(mean_returns, cov_matrix, risk_free_rate)
    ew_w = np.ones(len(names)) / len(names)

    # ---------------- Part 3 - Efficient frontier ----------------
    gmv_vol, gmv_ret = portfolio_performance(gmv_w, mean_returns, cov_matrix)
    # efficient (upper) part of the frontier: from the GMV return up to the highest asset return
    target_returns = np.linspace(gmv_ret, mean_returns.max(), 60)
    frontier = efficient_frontier(mean_returns, cov_matrix, target_returns)

    print('\n' + '=' * 80)
    print('PART 3 - EFFICIENT FRONTIER (selected grid points)')
    sample = pd.DataFrame(frontier[2], columns=names)
    sample.insert(0, 'sigma_p', frontier[0])
    sample.insert(0, 'target E[Rp]', frontier[1])
    print((sample.iloc[::6] * 100).round(2).to_string(index=False))

    # ---------------- Part 4 - print ----------------
    print('\n' + '=' * 80)
    print('PART 4 - KEY PORTFOLIOS')
    print_portfolio('Global Minimum Variance (GMV), long only', names, gmv_w, mean_returns, cov_matrix,
                    risk_free_rate)
    print_portfolio('Tangency / Max Sharpe portfolio, long only', names, tan_w, mean_returns, cov_matrix,
                    risk_free_rate)
    print_portfolio('Equal-weight portfolio (benchmark)', names, ew_w, mean_returns, cov_matrix,
                    risk_free_rate)
    print('-' * 80)

    # ---------------- Interpretation (Parts 3 and 4) ----------------
    tan_vol, tan_ret = portfolio_performance(tan_w, mean_returns, cov_matrix)
    ew_vol, ew_ret = portfolio_performance(ew_w, mean_returns, cov_matrix)
    sharpe_tan = (tan_ret - risk_free_rate) / tan_vol
    sharpe_ew = (ew_ret - risk_free_rate) / ew_vol
    lowest_asset = names[int(np.argmin(volatilities))]
    top_gmv = names[int(np.argmax(gmv_w))]
    ew_frontier_vol = np.interp(ew_ret, frontier[1], frontier[0])
    d_idx = names.index(lowest_asset)
    d_exit = frontier[1][np.argmax(frontier[2][:, d_idx] < 1e-4)]  # first target where D's weight hits 0
    cml_vol_at_ew = (ew_ret - risk_free_rate) / sharpe_tan

    print('\nINTERPRETATION')
    print(f'1. Efficient frontier: the curve is the lowest volatility achievable for each target return. Moving up,\n'
          f'   weight shifts from {lowest_asset} into C (see frontier_weights chart); {lowest_asset} drops out at about '
          f'{d_exit:.1%} and the\n   top of the curve is 100% C. A, B and D lie to the right of the curve - each is '
          f'inefficient on its own.')
    print(f'2. GMV: {gmv_w[d_idx]:.1%} in {top_gmv} - the lowest-volatility asset that is also the least correlated with '
          f'the rest.\n   Its volatility ({gmv_vol:.2%}) is below that of every individual asset, including {lowest_asset} '
          f'({volatilities[d_idx]:.0%}),\n   while earning more ({gmv_ret:.2%} vs {mean_returns[d_idx]:.0%}). It uses only the '
          f'covariance matrix, not expected returns.')
    print(f'3. Tangency: the GMV mix plus more C and B. Adding {tan_vol - gmv_vol:.2%} of volatility raises return by '
          f'{tan_ret - gmv_ret:.2%},\n   giving the highest Sharpe ratio available ({sharpe_tan:.3f}) at rf = '
          f'{risk_free_rate:.0%}. Beyond this point, each extra unit of\n   return costs more volatility than the CML '
          f'requires, so going further up the frontier lowers the Sharpe ratio.')
    print(f'4. CML: with a risk-free asset, every investor should hold the tangency portfolio, mixed with cash\n'
          f'   (to lower risk) or leverage (to raise it). The line lies above the frontier everywhere except at the\n'
          f'   tangency point, so cash + tangency beats any other risky portfolio at the same volatility.')
    print(f'5. Equal weight: {ew_ret:.2%} return at {ew_vol:.2%} volatility (Sharpe {sharpe_ew:.3f}). The frontier '
          f'reaches the same return\n   at about {ew_frontier_vol:.2%}, and the CML at {cml_vol_at_ew:.2%}. Naive '
          f'diversification helps a lot versus single assets,\n   but optimizing the weights removes the remaining '
          f'inefficiency.')

    plot_frontier(names, mean_returns, cov_matrix, risk_free_rate, frontier, gmv_w, tan_w, ew_w)
    plot_frontier_weights(names, frontier)
    plot_weight_grid(names, mean_returns, cov_matrix, grid_df, frontier, test_portfolios, step)


if __name__ == '__main__':
    main()
