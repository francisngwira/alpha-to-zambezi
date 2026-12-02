# Advanced Quantitative Analysis in Finance - Portfolio Optimization
# Francis Ngwira
# October 18, 2026
# Exercise 2: Black-Litterman - reproduce Example 2 from the lecture notes
#             (He & Litterman / Goldman Sachs: 7 country equity indices,
#              view = "Germany will outperform the rest of Europe by 5%")
#
# Built on the class code black_litterman_2.py. Changes vs. the class code are marked NEW.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------------------------
# Portfolio helpers (from class code)
# ----------------------------------------------------------------------------------------------

def compute_portfolio_mean(weights, returns):
    return sum(returns * weights)


def compute_portfolio_var(weights, covariance):
    return np.dot(np.dot(weights, covariance), weights)


def compute_portfolio_mean_var(weights, returns, covariance):
    return compute_portfolio_mean(weights, returns), compute_portfolio_var(weights, covariance)


# ----------------------------------------------------------------------------------------------
# NEW 1: read inputs from files
# ----------------------------------------------------------------------------------------------

def load_assets_from_files(assets_file, covariance_file):
    """
    assets_file     : CSV with columns asset, volatility, market_weight[, equilibrium_return]
    covariance_file : CSV, square matrix, first column = asset names, header = asset names
    Returns names, market weights, covariance matrix (numpy), and the assets DataFrame.
    """
    assets = pd.read_csv(assets_file)
    cov = pd.read_csv(covariance_file, index_col=0)

    names = list(assets['asset'])
    cov = cov.loc[names, names]                        # make sure the order matches the asset file
    covariance = cov.values.astype(float)

    # sanity checks
    if not np.allclose(covariance, covariance.T, atol=1e-8):
        print('WARNING: covariance matrix is not symmetric - symmetrizing (Sigma + Sigma\') / 2')
        covariance = 0.5 * (covariance + covariance.T)
    if np.any(np.linalg.eigvalsh(covariance) <= 0):
        raise Exception('Covariance matrix is not positive definite')
    if 'volatility' in assets:
        implied_vol = np.sqrt(np.diag(covariance))
        if not np.allclose(implied_vol, assets['volatility'].values, atol=1e-3):
            print('WARNING: diagonal of covariance does not match the volatility column')

    weights = assets['market_weight'].values.astype(float)
    weights = weights / weights.sum()
    return names, weights, covariance, assets


# ----------------------------------------------------------------------------------------------
# NEW 2: views and link matrix (P, Q)
# ----------------------------------------------------------------------------------------------

def create_views_and_link_matrix(names, views):
    """
    Each view is either
      (name1, '>', name2, q)          - class-code style: name1 beats name2 by q
      ({name: weight, ...}, q)        - general view: weighted portfolio has excess return q
    Returns Q (k vector) and P (k x n matrix).
    """
    name_to_index = {n: i for i, n in enumerate(names)}
    p = np.zeros([len(views), len(names)])
    q = np.zeros(len(views))
    for i, v in enumerate(views):
        if len(v) == 4:
            name1, sign, name2, value = v
            p[i, name_to_index[name1]] = +1 if sign == '>' else -1
            p[i, name_to_index[name2]] = -1 if sign == '>' else +1
        else:
            link, value = v
            for name, w in link.items():
                p[i, name_to_index[name]] = w
        q[i] = value
    return q, p


def outperform_basket_view(names, market_weights, winner, losers, q):
    """ 'winner outperforms the market-cap weighted basket of losers by q'.
        The losers get negative weights proportional to their market caps (summing to -1). """
    idx = {n: i for i, n in enumerate(names)}
    caps = np.array([market_weights[idx[n]] for n in losers])
    link = {winner: 1.0}
    for n, c in zip(losers, caps / caps.sum()):
        link[n] = -c
    return (link, q)


# ----------------------------------------------------------------------------------------------
# Black-Litterman
# ----------------------------------------------------------------------------------------------

def implied_equilibrium_returns(delta, covariance, market_weights):
    """ Reverse optimization: Pi = delta * Sigma * w_mkt """
    return delta * covariance @ market_weights


def black_litterman(pi, covariance, p, q, tau, delta, omega=None):
    """ NEW 3: returns (posterior E(R), M, Sigma_p, optimal weights w*, omega) """
    if omega is None:
        # He & Litterman choice: view uncertainty proportional to the prior variance of the view
        omega = np.diag(np.diag(tau * p @ covariance @ p.T))

    ts_inv = np.linalg.inv(tau * covariance)
    om_inv = np.linalg.inv(omega)

    # M = [(tau Sigma)^-1 + P' Omega^-1 P]^-1
    m = np.linalg.inv(ts_inv + p.T @ om_inv @ p)
    # E(R) = M [(tau Sigma)^-1 Pi + P' Omega^-1 Q]
    posterior = m @ (ts_inv @ pi + p.T @ om_inv @ q)
    # Sigma_p = Sigma + M
    sigma_p = covariance + m
    # w* = (delta Sigma_p)^-1 E(R)   (unconstrained mean-variance)
    weights = np.linalg.solve(delta * sigma_p, posterior)
    return posterior, m, sigma_p, weights, omega


def unconstrained_mv_weights(expected_returns, covariance, delta):
    """ Traditional Markowitz with no constraints: w = (delta Sigma)^-1 mu """
    return np.linalg.solve(delta * covariance, expected_returns)


# ----------------------------------------------------------------------------------------------
# Plotting (same layout as the lecture slides)
# ----------------------------------------------------------------------------------------------

def bar_pair(ax, names, a, b, label_a, label_b, title, pct_fmt='{:.0%}'):
    x = np.arange(len(names))
    ax.bar(x - 0.2, a, width=0.4, color='#3b1f7a', label=label_a)
    ax.bar(x + 0.2, b, width=0.4, color='#d62031', label=label_b)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct_fmt.format(v)))
    ax.set_title(title)
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(fontsize=9)


def plot_slide(names, w_left_a, w_left_b, r_right_a, r_right_b, labels_left, labels_right, title, file_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    bar_pair(ax1, names, w_left_a, w_left_b, *labels_left, 'Portfolio Asset Allocation')
    bar_pair(ax2, names, r_right_a, r_right_b, *labels_right, 'Expected Returns', pct_fmt='{:.1%}')
    fig.suptitle(title, fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, file_name), dpi=150)
    plt.show()


def frontier_closed_form(mu, cov, returns_grid):
    """ Unconstrained (shorting allowed) minimum-variance frontier - same setting as the
        Black-Litterman weights, which go negative for France and the UK.
        With a = 1'S^-1 1, b = 1'S^-1 mu, c = mu'S^-1 mu, d = ac - b^2:
            sigma^2(r) = (a r^2 - 2 b r + c) / d """
    inv = np.linalg.inv(cov)
    ones = np.ones(len(mu))
    a, b, c = ones @ inv @ ones, ones @ inv @ mu, mu @ inv @ mu
    d = a * c - b * b
    return np.sqrt((a * returns_grid ** 2 - 2 * b * returns_grid + c) / d)


def tangency_weights(mu_excess, cov):
    """ Max Sharpe portfolio (fully invested, shorting allowed): w proportional to S^-1 mu """
    w = np.linalg.solve(cov, mu_excess)
    return w / w.sum()


def plot_bl_frontiers(names, covariance, pi, sigma_p, posterior,
                      file_name='bl_frontiers_Ngwira_Francis.png'):
    """ Graph: how the view moves each country and the whole frontier.
        Returns are EXCESS returns (over the risk-free rate), so the CML starts at (0, 0). """
    grid = np.linspace(0.0, 0.14, 300)
    fig, ax = plt.subplots(figsize=(11, 7.5))

    cases = [('Equilibrium (prior)', pi, covariance, '#3b1f7a', 'o'),
             ('Black-Litterman (posterior)', posterior, sigma_p, '#d62031', 's')]
    for label, mu, cov, colour, marker in cases:
        ax.plot(frontier_closed_form(mu, cov, grid), grid, color=colour, lw=2, label=f'{label} frontier')
        w_tan = tangency_weights(mu, cov)
        t_vol, t_ret = np.sqrt(w_tan @ cov @ w_tan), w_tan @ mu
        x = np.linspace(0, 0.30, 50)
        ax.plot(x, x * t_ret / t_vol, color=colour, ls='--', lw=1,
                label=f'{label} CML (Sharpe {t_ret / t_vol:.3f})')
        ax.scatter(t_vol, t_ret, marker='*', s=350, color=colour, edgecolor='black', zorder=5,
                   label=f'{label} tangency')
        ax.scatter(np.sqrt(np.diag(cov)), mu, marker=marker, s=60, color=colour, zorder=4)

    # arrows: each country moves from its equilibrium point to its Black-Litterman point
    for k, name in enumerate(names):
        start = (np.sqrt(covariance[k, k]), pi[k])
        end = (np.sqrt(sigma_p[k, k]), posterior[k])
        ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='->', color='grey', lw=1))
        ax.annotate(name, end, xytext=(7, -3), textcoords='offset points', fontsize=10, fontweight='bold')

    ax.set_xlim(0, 0.30)
    ax.set_ylim(0, 0.14)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.set_xlabel('Volatility')
    ax.set_ylabel('Expected excess return (over risk-free)')
    ax.set_title('Black-Litterman: the view "Germany beats rest of Europe by 5%" shifts the frontier\n'
                 '(circles = equilibrium, squares = Black-Litterman, arrows show each country moving)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, file_name), dpi=150)
    plt.show()


def pct_table(data, names):
    return (pd.DataFrame(data, index=names) * 100).round(2).T.to_string()


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------

def main():
    # ---------------- inputs (NEW: from files) ----------------
    names, w_mkt, covariance, assets = load_assets_from_files(os.path.join(HERE, 'bl_assets.csv'),
                                                              os.path.join(HERE, 'bl_covariance.csv'))
    delta = 2.5      # risk aversion coefficient used by He & Litterman
    tau = 0.05       # uncertainty in the prior (CAPM) mean

    print('=' * 90)
    print('INPUTS (read from bl_assets.csv and bl_covariance.csv)')
    print(pct_table({'Volatility': np.sqrt(np.diag(covariance)), 'Market weight': w_mkt}, names))
    print('\nCovariance matrix')
    print(pd.DataFrame(covariance, index=names, columns=names).round(6).to_string())
    print(f'\ndelta = {delta}, tau = {tau}')

    # ---------------- Step 1: implied equilibrium returns ----------------
    pi = implied_equilibrium_returns(delta, covariance, w_mkt)
    print('\n' + '=' * 90)
    print('STEP 1 - Implied equilibrium excess returns  Pi = delta * Sigma * w_mkt   (%)')
    data = {'Pi (computed)': pi}
    if 'equilibrium_return' in assets:
        data['Pi (lecture slide)'] = assets['equilibrium_return'].values
    print(pct_table(data, names))
    # check: plugging Pi back into unconstrained Markowitz gives the market portfolio back
    print('Check - (delta Sigma)^-1 Pi returns the market weights:',
          np.allclose(unconstrained_mv_weights(pi, covariance, delta), w_mkt))

    # ---------------- Slide 17: traditional Markowitz is unstable ----------------
    equal_returns = np.full(len(names), 0.07)
    w_equal = unconstrained_mv_weights(equal_returns, covariance, delta)
    # naive way to express the view: shift the European equilibrium returns by hand
    shifted = pi.copy()
    shifted[names.index('FRA')] -= 0.006
    shifted[names.index('GER')] += 0.017
    shifted[names.index('UK')] -= 0.004
    w_shifted = unconstrained_mv_weights(shifted, covariance, delta)
    print('\n' + '=' * 90)
    print('TRADITIONAL MARKOWITZ (unconstrained, w = (delta Sigma)^-1 mu)   (%)')
    print(pct_table({'w | equal 7% returns': w_equal, 'w | Pi shifted (FRA -0.6, GER +1.7, UK -0.4)': w_shifted},
                    names))

    # ---------------- Step 2: the view ----------------
    views = [outperform_basket_view(names, w_mkt, 'GER', ['FRA', 'UK'], 0.05)]
    q, p = create_views_and_link_matrix(names, views)
    print('\n' + '=' * 90)
    print('STEP 2 - View: Germany outperforms the rest of Europe (cap-weighted FRA + UK) by 5%')
    print('Q =', q)
    print('P =')
    print(pd.DataFrame(p, columns=names).round(4).to_string())

    # ---------------- Step 3: Black-Litterman ----------------
    posterior, m, sigma_p, w_bl, omega = black_litterman(pi, covariance, p, q, tau, delta)
    print('\nOmega = diag(tau P Sigma P\') =', np.round(np.diag(omega), 6))
    print('\n' + '=' * 90)
    print('STEP 3 - Black-Litterman results   (%)')
    print(pct_table({'Pi (equilibrium)': pi,
                     'E(R) Black-Litterman': posterior,
                     'E(R) - Pi': posterior - pi,
                     'w_mkt (equilibrium)': w_mkt,
                     'w* Black-Litterman': w_bl,
                     'w* - w_mkt/(1+tau)': w_bl - w_mkt / (1 + tau)}, names))
    print(f'\nSum of w* = {w_bl.sum():.4f}  (= 1/(1+tau) = {1 / (1 + tau):.4f})')
    print('Expected view return under prior     P Pi  =', np.round(p @ pi, 4))
    print('Expected view return under posterior P E(R)=', np.round(p @ posterior, 4))

    # ---------------- Step 4: the frontier view (graph) ----------------
    w_tan_eq = tangency_weights(pi, covariance)
    w_tan_bl = tangency_weights(posterior, sigma_p)
    print('\n' + '=' * 90)
    print('STEP 4 - Tangency (max Sharpe) portfolios, shorting allowed   (%)')
    print(pct_table({'Equilibrium tangency (uses Sigma)': w_tan_eq,
                     'BL tangency (uses Sigma_p)': w_tan_bl,
                     'w* Black-Litterman': w_bl}, names))
    print('Check - equilibrium tangency = market portfolio:', np.allclose(w_tan_eq, w_mkt))
    print(f'Check - w* = BL tangency x 1/(1+tau): {np.allclose(w_bl, w_tan_bl * w_bl.sum())}  '
          f'-> w* holds {w_bl.sum():.1%} in the BL tangency portfolio and {1 - w_bl.sum():.1%} in cash')

    # ---------------- plots ----------------
    plot_slide(names, w_equal, w_shifted, pi, shifted,
               ('Equal Expected Returns', 'Expected Returns Shifted for European Countries'),
               ('Equilibrium Expected Returns', 'E.R. Shifted for European Countries'),
               'Traditional Markowitz Model', 'slide17_markowitz_Ngwira_Francis.png')
    plot_slide(names, w_mkt, w_bl, pi, posterior,
               ('Equilibrium Weights', 'Optimal Portfolio'),
               ('Equilibrium Expected Returns', 'Black-Litterman E.R.'),
               'Black-Litterman Model', 'slide18_black_litterman_Ngwira_Francis.png')
    plot_bl_frontiers(names, covariance, pi, sigma_p, posterior)


if __name__ == '__main__':
    main()
