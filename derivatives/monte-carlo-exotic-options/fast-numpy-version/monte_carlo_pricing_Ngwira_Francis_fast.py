# Advanced Quantitative Analysis in Finance - Equity Derivatives (Exercise 2) - FAST numpy version (optional extra)
# Francis Ngwira
# October 2026
#
# Updated from Prof. Namini's monte_carlo_pricing.py to compute the Greek
# sensitivities delta, gamma and theta for vanilla, Asian and Barrier options.
#
# Method: "bump and reprice" (finite differences) with COMMON RANDOM NUMBERS.
#   delta = [V(S+h) - V(S-h)] / (2h)
#   gamma = [V(S+h) - 2V(S) + V(S-h)] / h^2
#   theta = [V(T-dt) - V(T)] / dt                 (per year, i.e. value lost as one day passes)
#
# Why common random numbers matter: if every repricing draws NEW random numbers
# (as in the class code), the difference V(S+h) - V(S-h) is swamped by simulation
# noise, and gamma (which divides by h^2) becomes meaningless. Here the same
# standard normal shocks Z are reused for every bumped price, so the noise
# cancels in the differences and only the effect of the bump remains.
#
# Speed: the class code loops over paths and time steps in pure Python. Here the
# paths are built with numpy arrays (one row per simulation), which is ~100x faster
# and lets us run 50,000+ paths for every bump.

import matplotlib.pyplot as plt
import numpy as np


class Configuration:
    """ Configuration class that stores all configuration parameters. """

    def __init__(self, number_of_simulations, number_of_timesteps, seed=42):
        self.number_of_simulations = number_of_simulations
        self.number_of_timesteps = number_of_timesteps
        self.seed = seed


class OptionTrade:
    """ Option Trade class that specifies the option type used in the analysis. """

    VALID_OPTION_TYPES = [
        'C', 'P',                        # Vanilla call and put
        'AC', 'AP',                      # Asian call and put
        'BuiC', 'BuoC', 'BdiC', 'BdoC',  # Barrier [u]p or [d]own and [i]n or [o]ut Call
        'BuiP', 'BuoP', 'BdiP', 'BdoP']  # Barrier [u]p or [d]own and [i]n or [o]ut Put

    def __init__(self, underlying, strike, risk_free_rate, volatility, time_to_maturity,
                 option_type='C', barrier=None):
        if underlying <= 0.0 or strike <= 0.0 or volatility <= 0.0 or time_to_maturity <= 0.0 \
                or option_type not in OptionTrade.VALID_OPTION_TYPES:
            raise Exception('One or more of the input parameters is incorrect.')
        if option_type.startswith('B') and barrier is None:
            raise Exception('A barrier option needs a barrier price.')
        self.underlying = underlying
        self.strike = strike
        self.risk_free_rate = risk_free_rate
        self.volatility = volatility
        self.time_to_maturity = time_to_maturity
        self.option_type = option_type
        self.barrier = barrier

    def is_call(self):
        return self.option_type.endswith('C')


class GbmModel:
    """ Geometric Brownian Motion: S(t+dt) = S(t) * exp((r - 0.5 sigma^2) dt + sigma sqrt(dt) Z) """

    def __init__(self, configuration):
        self.configuration = configuration
        rng = np.random.default_rng(configuration.seed)
        # NEW: draw the standard normal shocks ONCE and reuse them for every repricing
        self.shocks = rng.standard_normal((configuration.number_of_simulations,
                                           configuration.number_of_timesteps))

    def simulate(self, underlying, risk_free_rate, volatility, time_to_maturity):
        """ Return an array of shape (simulations, timesteps + 1); column 0 is today's price. """
        timestep = time_to_maturity / self.configuration.number_of_timesteps
        drift = (risk_free_rate - 0.5 * volatility ** 2) * timestep
        diffusion = volatility * np.sqrt(timestep) * self.shocks
        log_paths = np.cumsum(drift + diffusion, axis=1)
        paths = underlying * np.exp(log_paths)
        start = np.full((paths.shape[0], 1), float(underlying))
        return np.hstack([start, paths])


class OptionTradePayoffPricer:
    """ Turn simulated paths into discounted option values. """

    @staticmethod
    def payoff_price(trade, paths):
        """ The 'price' that goes into max(price - K, 0) for each simulation. """
        terminal = paths[:, -1]
        kind = trade.option_type

        if kind in ('C', 'P'):
            return terminal

        if kind in ('AC', 'AP'):
            # Asian: payoff uses the average price realised along the path (incl. today, as in class)
            return paths.mean(axis=1)

        # Barrier: did the path touch the barrier at any monitoring date?
        if kind[1] == 'u':
            touched = paths.max(axis=1) >= trade.barrier   # up: touches or exceeds
        else:
            touched = paths.min(axis=1) <= trade.barrier   # down: touches or falls below
        alive = touched if kind[2] == 'i' else ~touched    # knock-in needs a touch; knock-out needs none

        # a dead option gets a "price" that makes the payoff zero (same trick as the class code)
        dead_price = 0.0 if trade.is_call() else trade.strike
        return np.where(alive, terminal, dead_price)

    def calculate_price(self, trade, paths, return_std_error=False):
        prices = self.payoff_price(trade, paths)
        if trade.is_call():
            payoffs = np.maximum(prices - trade.strike, 0.0)
        else:
            payoffs = np.maximum(trade.strike - prices, 0.0)
        discount = np.exp(-trade.risk_free_rate * trade.time_to_maturity)
        discounted = discount * payoffs
        value = discounted.mean()
        if return_std_error:
            return value, discounted.std(ddof=1) / np.sqrt(len(discounted))
        return value


class MonteCarloEngineSimulator:
    """ Monte Carlo engine: prices a trade and computes its Greeks. """

    def __init__(self, configuration, model, trade_pricer):
        self.configuration = configuration
        self.model = model
        self.trade_pricer = trade_pricer

    def _value(self, trade, underlying=None, time_to_maturity=None, return_std_error=False):
        s = trade.underlying if underlying is None else underlying
        t = trade.time_to_maturity if time_to_maturity is None else time_to_maturity
        bumped = OptionTrade(s, trade.strike, trade.risk_free_rate, trade.volatility, t,
                             trade.option_type, trade.barrier)
        paths = self.model.simulate(s, trade.risk_free_rate, trade.volatility, t)
        return self.trade_pricer.calculate_price(bumped, paths, return_std_error)

    def simulate(self, trade):
        """ Price only (kept for compatibility with the class code). """
        return self._value(trade)

    def price_and_greeks(self, trade, spot_bump=0.01, time_bump=1.0 / 365.0):
        """
        spot_bump: relative bump to the underlying (0.01 = 1% of S)
        time_bump: one calendar day, in years
        """
        s = trade.underlying
        h = spot_bump * s

        v0, std_error = self._value(trade, return_std_error=True)
        v_up = self._value(trade, underlying=s + h)
        v_down = self._value(trade, underlying=s - h)
        v_later = self._value(trade, time_to_maturity=trade.time_to_maturity - time_bump)

        delta = (v_up - v_down) / (2.0 * h)
        gamma = (v_up - 2.0 * v0 + v_down) / (h ** 2)
        theta = (v_later - v0) / time_bump   # per year

        return {'price': v0, 'std_error': std_error, 'delta': delta, 'gamma': gamma, 'theta': theta}

    def plot_simulation_paths(self, trade, number_of_paths_to_plot=200):
        """ Plot a sample of paths plus the histogram of terminal prices. """
        paths = self.model.simulate(trade.underlying, trade.risk_free_rate,
                                    trade.volatility, trade.time_to_maturity)
        times = np.linspace(0.0, trade.time_to_maturity, paths.shape[1])

        fig = plt.figure()
        grid = plt.GridSpec(1, 5)
        main_ax = fig.add_subplot(grid[0, :4])
        y_hist = fig.add_subplot(grid[0, 4], xticklabels=[], sharey=main_ax)

        for index in range(min(number_of_paths_to_plot, paths.shape[0])):
            main_ax.plot(times, paths[index], linewidth=0.6)
        main_ax.plot([0.0, trade.time_to_maturity], [trade.strike, trade.strike], 'k-')
        if trade.barrier is not None:
            main_ax.plot([0.0, trade.time_to_maturity], [trade.barrier, trade.barrier], 'k--')

        y_hist.hist(paths[:, -1], 200, color='k', histtype='stepfilled', orientation='horizontal')
        y_hist.get_xaxis().set_visible(False)
        y_hist.get_yaxis().set_visible(False)

        main_ax.set_title(trade.option_type)
        main_ax.set_ylabel('Underlying Price')
        main_ax.set_xlabel('Time (yr)')
        plt.show()


def black_scholes(s, k, t, r, sigma, option_type='C'):
    """ Closed-form European benchmark (uses math.erf so no scipy is needed). """
    from math import erf, exp, log, pi, sqrt
    n_cdf = lambda x: 0.5 * (1.0 + erf(x / sqrt(2.0)))
    n_pdf = lambda x: exp(-0.5 * x * x) / sqrt(2.0 * pi)
    d1 = (log(s / k) + (r + 0.5 * sigma ** 2) * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    gamma = n_pdf(d1) / (s * sigma * sqrt(t))
    if option_type == 'C':
        return {'price': s * n_cdf(d1) - k * exp(-r * t) * n_cdf(d2), 'delta': n_cdf(d1),
                'gamma': gamma,
                'theta': -s * n_pdf(d1) * sigma / (2 * sqrt(t)) - r * k * exp(-r * t) * n_cdf(d2)}
    return {'price': k * exp(-r * t) * n_cdf(-d2) - s * n_cdf(-d1), 'delta': n_cdf(d1) - 1.0,
            'gamma': gamma,
            'theta': -s * n_pdf(d1) * sigma / (2 * sqrt(t)) + r * k * exp(-r * t) * n_cdf(-d2)}


#################################################################
# mainline driver
#################################################################
def main():
    underlying = 110
    strike = 100
    risk_free_rate = 0.05
    volatility = 0.25
    time_to_maturity = 1
    up_barrier = 1.5 * underlying     # 165
    down_barrier = 0.75 * underlying  # 82.5
    show_plots = False                # set True in Spyder to see the path plots

    configuration = Configuration(number_of_simulations=50000,
                                  number_of_timesteps=252 * time_to_maturity)
    model = GbmModel(configuration)
    trade_pricer = OptionTradePayoffPricer()
    simulator = MonteCarloEngineSimulator(configuration, model, trade_pricer)

    trades = [
        ('Vanilla Call', 'C', None), ('Vanilla Put', 'P', None),
        ('Asian Call', 'AC', None), ('Asian Put', 'AP', None),
        ('Barrier Up-In Call', 'BuiC', up_barrier), ('Barrier Up-Out Call', 'BuoC', up_barrier),
        ('Barrier Up-In Put', 'BuiP', up_barrier), ('Barrier Up-Out Put', 'BuoP', up_barrier),
        ('Barrier Down-In Call', 'BdiC', down_barrier), ('Barrier Down-Out Call', 'BdoC', down_barrier),
        ('Barrier Down-In Put', 'BdiP', down_barrier), ('Barrier Down-Out Put', 'BdoP', down_barrier),
    ]

    print(f'\nMonte Carlo: {configuration.number_of_simulations} paths x '
          f'{configuration.number_of_timesteps} steps; S={underlying}, K={strike}, '
          f'r={risk_free_rate}, sigma={volatility}, T={time_to_maturity}; '
          f'up barrier={up_barrier}, down barrier={down_barrier}')
    header = f"{'Option':<24}{'Price':>10}{'(s.e.)':>9}{'Delta':>10}{'Gamma':>10}{'Theta/yr':>11}{'Theta/day':>11}"
    print(header)
    print('-' * len(header))

    results = {}
    for name, option_type, barrier in trades:
        trade = OptionTrade(underlying, strike, risk_free_rate, volatility, time_to_maturity,
                            option_type, barrier)
        # barrier payoffs jump when a path crosses the barrier, so they need a bigger bump for a stable gamma
        spot_bump = 0.05 if option_type.startswith('B') else 0.01
        g = simulator.price_and_greeks(trade, spot_bump=spot_bump)
        results[option_type] = g
        print(f"{name:<24}{g['price']:>10.4f}{g['std_error']:>9.4f}{g['delta']:>10.4f}"
              f"{g['gamma']:>10.4f}{g['theta']:>11.4f}{g['theta'] / 365:>11.5f}")
        if show_plots:
            simulator.plot_simulation_paths(trade)

    # ---------------- reasonableness checks ----------------
    print('\nCheck 1: Monte Carlo vanilla vs Black-Scholes closed form')
    for option_type in ('C', 'P'):
        bs = black_scholes(underlying, strike, time_to_maturity, risk_free_rate, volatility, option_type)
        mc = results[option_type]
        print(f"  {option_type}: price {mc['price']:.4f} vs {bs['price']:.4f} | "
              f"delta {mc['delta']:.4f} vs {bs['delta']:.4f} | "
              f"gamma {mc['gamma']:.4f} vs {bs['gamma']:.4f} | "
              f"theta {mc['theta']:.4f} vs {bs['theta']:.4f}")

    print('\nCheck 2: knock-in + knock-out = vanilla (price and theta; delta/gamma differ only by bump size)')
    for cp in ('C', 'P'):
        for ud in ('u', 'd'):
            knock_in, knock_out, vanilla = results[f'B{ud}i{cp}'], results[f'B{ud}o{cp}'], results[cp]
            print(f"  B{ud}i{cp} + B{ud}o{cp}: price {knock_in['price'] + knock_out['price']:.4f} "
                  f"vs {vanilla['price']:.4f} | theta {knock_in['theta'] + knock_out['theta']:.4f} "
                  f"vs {vanilla['theta']:.4f}")

    print('\nCheck 3: Asian options are cheaper than vanilla (averaging lowers volatility)')
    print(f"  Asian call {results['AC']['price']:.4f} < vanilla call {results['C']['price']:.4f}; "
          f"Asian put {results['AP']['price']:.4f} < vanilla put {results['P']['price']:.4f}")


if __name__ == '__main__':
    main()
