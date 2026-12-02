# Advanced Quantitative Analysis in Finance - Equity Derivatives
# Francis Ngwira
# October 8, 2026
# Exercise 2: Pricing an Asian and Barrier Equity Derivative

import matplotlib.pyplot as plt
import numpy as np


class Configuration: #Configuration class that stores all configuration parameters

    def __init__(self, number_of_simulations, number_of_timesteps, seed=42):  # CHANGED: added seed
        self.number_of_simulations = number_of_simulations
        self.number_of_timesteps = number_of_timesteps
        self.seed = seed  # New code


class OptionTrade:
    # Option Trade class that specifies the option type used in the analysis#

    VALID_OPTION_TYPES = [
        'C', 'P',                        # Vanilla call and put
        'AC', 'AP',                      # Asian call and put
        'BuiC', 'BuoC', 'BdiC', 'BdoC',  # Barrier [u]p or [d]own and [i]n or [o]ut Call
        'BuiP', 'BuoP', 'BdiP', 'BdoP']  # Barrier [u]p or [d]own and [i]n or [o]ut Put

    def __init__(self, underlying, strike, risk_free_rate, volatility, time_to_maturity,
                 option_type='C', barrier=None):
        try:
            if underlying <= 0.0 or strike <= 0.0 or risk_free_rate <= 0.0 \
                    or volatility <= 0.0 or time_to_maturity <= 0.0 \
                    or option_type not in OptionTrade.VALID_OPTION_TYPES:
                raise Exception('One or more of the input parameters is incorrect.')
        finally:
            self.underlying = underlying
            self.strike = strike
            self.risk_free_rate = risk_free_rate
            self.volatility = volatility
            self.time_to_maturity = time_to_maturity
            self.option_type = option_type
            self.barrier = barrier

    def __copy__(self):
        return OptionTrade(self.underlying, self.strike, self.risk_free_rate,
                           self.volatility, self.time_to_maturity, self.option_type, self.barrier)

    def __repr__(self):
        text = f'underlying: {self.underlying:10.4e}; ' + \
               f'strike: {self.strike:10.4e}; ' + \
               f'risk_free_rate: {self.risk_free_rate:10.4e}; ' + \
               f'volatility: {self.volatility:10.4e}; ' + \
               f'time_to_maturity: {self.time_to_maturity:10.4e}; ' + \
               f'option_type: {self.option_type:s}; '
        if self.barrier:
            text += f'barrier: {self.barrier:10.4e}'
        return text


class GbmModel: # Geometric Brownian Motion class to simulate drift and diffusion """

    def __init__(self, configuration):
        self.configuration = configuration

    def simulate(self, trade):
        prices = [(0.0, trade.underlying)]
        timestep = trade.time_to_maturity / self.configuration.number_of_timesteps
        times = np.linspace(timestep, trade.time_to_maturity,
                            self.configuration.number_of_timesteps)
        for time in times:
            drift = (trade.risk_free_rate - 0.5 * (trade.volatility ** 2.0)) * timestep
            diffusion = trade.volatility * np.sqrt(timestep) * np.random.normal(0, 1)
            price = prices[-1][1] * np.exp(drift + diffusion)
            prices.append((time, price))
        return prices


class OptionTradePayoffPricer: # Option Trade Payoff Pricer class

    def __init__(self):
        pass

    def calculate_price(self, trade, payoff_prices_per_simulation):
        if trade.option_type in ['C', 'AC', 'BuiC', 'BuoC', 'BdiC', 'BdoC']:
            return self.__calculate_call_price(trade, payoff_prices_per_simulation)
        elif trade.option_type in ['P', 'AP', 'BuiP', 'BuoP', 'BdiP', 'BdoP']:
            return self.__calculate_put_price(trade, payoff_prices_per_simulation)

    @classmethod
    def __calculate_call_price(cls, trade, payoff_prices_per_simulation):
        payoffs = []
        for payoff_price in payoff_prices_per_simulation:
            payoffs.append(max(payoff_price - trade.strike, 0))
        discount_rate = np.exp(-trade.risk_free_rate * trade.time_to_maturity)
        return discount_rate * sum(payoffs) / len(payoffs)

    @classmethod
    def __calculate_put_price(cls, trade, payoff_prices_per_simulation):
        payoffs = []
        for payoff_price in payoff_prices_per_simulation:
            payoffs.append(max(trade.strike - payoff_price, 0))
        discount_rate = np.exp(-trade.risk_free_rate * trade.time_to_maturity)
        return discount_rate * sum(payoffs) / len(payoffs)


class MonteCarloEngineSimulator: # Monte Carlo Engine Simulator class

    show_plots = False  # NEW: plotting 10,000 paths for every bumped repricing is very slow

    def __init__(self, configuration, model):
        self.configuration = configuration
        self.model = model
        MonteCarloEngineSimulator.histogram_bin_count = self.configuration.number_of_simulations

    def simulate(self, trade, trade_pricer):
        MonteCarloEngineSimulator.times, MonteCarloEngineSimulator.paths, MonteCarloEngineSimulator.payoff_prices = [], [], []
        MonteCarloEngineSimulator.histogram_bin_count = 0
        payoff_prices_per_simulation = []

        # NEW: reset the seed so every call uses the SAME random shocks (common random numbers)
        np.random.seed(self.configuration.seed)

        # iterate over all simulations
        for simulation_index in range(self.configuration.number_of_simulations):
            # determine the diffusion
            prices_per_simulation = self.model.simulate(trade)

            # based on the option type, determine the payoff
            if trade.option_type == 'C' or trade.option_type == 'P':
                payoff_prices_per_simulation.append(prices_per_simulation[-1][1])
            elif trade.option_type == 'AC' or trade.option_type == 'AP':
                average = sum(prices_per_simulation[i][1] for i in range(len(prices_per_simulation))) / len(
                    prices_per_simulation)
                payoff_prices_per_simulation.append(average)
            elif trade.option_type in ['BuiC', 'BuiP']:
                out_of_money_price = 0.0 if trade.option_type == 'BuiC' else trade.strike
                prices = [prices_per_simulation[i][1] for i in range(len(prices_per_simulation))]
                ge_barrier = list(filter(lambda x: x >= trade.barrier, prices))
                payoff_price = prices_per_simulation[-1][1] if len(ge_barrier) > 0 else out_of_money_price
                payoff_prices_per_simulation.append(payoff_price)
            elif trade.option_type in ['BuoC', 'BuoP']:
                out_of_money_price = 0.0 if trade.option_type == 'BuoC' else trade.strike
                prices = [prices_per_simulation[i][1] for i in range(len(prices_per_simulation))]
                ge_barrier = list(filter(lambda x: x >= trade.barrier, prices))
                payoff_price = out_of_money_price if len(ge_barrier) > 0 else prices_per_simulation[-1][1]
                payoff_prices_per_simulation.append(payoff_price)
            elif trade.option_type in ['BdiC', 'BdiP']:
                out_of_money_price = 0.0 if trade.option_type == 'BdiC' else trade.strike
                prices = [prices_per_simulation[i][1] for i in range(len(prices_per_simulation))]
                le_barrier = list(filter(lambda x: x <= trade.barrier, prices))
                payoff_price = prices_per_simulation[-1][1] if len(le_barrier) > 0 else out_of_money_price
                payoff_prices_per_simulation.append(payoff_price)
            elif trade.option_type in ['BdoC', 'BdoP']:
                out_of_money_price = 0.0 if trade.option_type == 'BdoC' else trade.strike
                prices = [prices_per_simulation[i][1] for i in range(len(prices_per_simulation))]
                le_barrier = list(filter(lambda x: x <= trade.barrier, prices))
                payoff_price = out_of_money_price if len(le_barrier) > 0 else prices_per_simulation[-1][1]
                payoff_prices_per_simulation.append(payoff_price)

            if MonteCarloEngineSimulator.show_plots:  # CHANGED: only store paths when plotting
                MonteCarloEngineSimulator.add_simulation_path(prices_per_simulation)

        if MonteCarloEngineSimulator.show_plots:  # CHANGED: plotting is optional
            MonteCarloEngineSimulator.plot_simulation_paths(trade)
        return trade_pricer.calculate_price(trade, payoff_prices_per_simulation)

    # NEW: price plus the Greeks delta, gamma and theta by bump-and-reprice
    def compute_greeks(self, trade, trade_pricer, spot_bump=0.01, time_bump=1.0 / 365.0):
        """
         spot_bump: relative bump to the underlying (0.01 = 1% of S)
        time_bump: one calendar day, in years
        Returns price, delta, gamma and theta (theta per year).
        """
        h = spot_bump * trade.underlying

        def bumped(underlying, time_to_maturity):
            return OptionTrade(underlying, trade.strike, trade.risk_free_rate, trade.volatility,
                               time_to_maturity, trade.option_type, trade.barrier)

        price = self.simulate(trade, trade_pricer)
        price_up = self.simulate(bumped(trade.underlying + h, trade.time_to_maturity), trade_pricer)
        price_down = self.simulate(bumped(trade.underlying - h, trade.time_to_maturity), trade_pricer)
        price_later = self.simulate(bumped(trade.underlying, trade.time_to_maturity - time_bump),
                                    trade_pricer)

        delta = (price_up - price_down) / (2.0 * h)
        gamma = (price_up - 2.0 * price + price_down) / (h ** 2)
        theta = (price_later - price) / time_bump

        return {'price': price, 'delta': delta, 'gamma': gamma, 'theta': theta}

    # class level attributes for plotting
    times, paths, payoff_prices = [], [], []
    histogram_bin_count = 0

    @classmethod
    def add_simulation_path(cls, prices_per_simulation):
        x, y = [], []
        for price_per_simulation in prices_per_simulation:
            x.append(price_per_simulation[0])
            y.append(price_per_simulation[1])
        z = prices_per_simulation[-1][1]

        MonteCarloEngineSimulator.times.append(x)
        MonteCarloEngineSimulator.paths.append(y)
        MonteCarloEngineSimulator.payoff_prices.append(z)

    @classmethod
    def plot_simulation_paths(cls, trade):
        fig = plt.figure()
        grid = plt.GridSpec(1, 5)
        main_ax = fig.add_subplot(grid[0, :4])
        y_hist = fig.add_subplot(grid[0, 4], xticklabels=[], sharey=main_ax)

        # plot the simulations
        for index in range(len(MonteCarloEngineSimulator.times)):
            main_ax.plot(MonteCarloEngineSimulator.times[index],
                         MonteCarloEngineSimulator.paths[index])

        # plot the strike line
        strike_line_x = [0.0, trade.time_to_maturity]
        strike_line_y = [trade.strike, trade.strike]
        main_ax.plot(strike_line_x, strike_line_y, 'k-')

        # plot the barrier if a barrier option
        if trade.option_type in ['BuiC', 'BuoC', 'BdiC', 'BdoC', 'BuiP', 'BuoP', 'BdiP', 'BdoP']:
            barrier_line_x = [0.0, trade.time_to_maturity]
            barrier_line_y = [trade.barrier, trade.barrier]
            main_ax.plot(barrier_line_x, barrier_line_y, 'k--')

        # plot the payoff prices
        y_hist.hist(MonteCarloEngineSimulator.payoff_prices, 1000,
                    color='k', histtype='stepfilled', orientation='horizontal')
        y_hist.get_xaxis().set_visible(False)
        y_hist.get_yaxis().set_visible(False)

        main_ax.set_title(trade.option_type)
        main_ax.set_ylabel('Underlying Price')
        main_ax.set_xlabel('Time (yr)')
        plt.show()


# NEW: closed-form Black-Scholes, used only to check the Monte Carlo vanilla results
def black_scholes(s, k, t, r, sigma, option_type='C'):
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

    configuration = Configuration(10000, 252 * time_to_maturity)
    model = GbmModel(configuration)
    trade_pricer = OptionTradePayoffPricer()
    simulator = MonteCarloEngineSimulator(configuration, model)

    # CHANGED: loop over all option types instead of repeating the same block 12 times
    up_barrier = 1.5 * underlying
    down_barrier = 0.75 * underlying
    trades = [
        ('Vanilla Call', 'C', None), ('Vanilla Put', 'P', None),
        ('Asian Call', 'AC', None), ('Asian Put', 'AP', None),
        ('Barrier Up-In Call', 'BuiC', up_barrier), ('Barrier Up-Out Call', 'BuoC', up_barrier),
        ('Barrier Up-In Put', 'BuiP', up_barrier), ('Barrier Up-Out Put', 'BuoP', up_barrier),
        ('Barrier Down-In Call', 'BdiC', down_barrier), ('Barrier Down-Out Call', 'BdoC', down_barrier),
        ('Barrier Down-In Put', 'BdiP', down_barrier), ('Barrier Down-Out Put', 'BdoP', down_barrier),
    ]

    print(f'\nMonte Carlo: {configuration.number_of_simulations} paths x '
          f'{configuration.number_of_timesteps} steps; up barrier={up_barrier}, down barrier={down_barrier}')
    header = f"{'Option':<24}{'Price':>10}{'Delta':>10}{'Gamma':>10}{'Theta/yr':>11}{'Theta/day':>11}"
    print(header)
    print('-' * len(header))

    results = {}
    for name, option_type, barrier in trades:
        trade = OptionTrade(underlying, strike, risk_free_rate, volatility, time_to_maturity,
                            option_type, barrier)
        # barrier payoffs jump when a path crosses the barrier, so they need a bigger bump for a stable gamma
        spot_bump = 0.05 if option_type.startswith('B') else 0.01
        g = simulator.compute_greeks(trade, trade_pricer, spot_bump=spot_bump)
        results[option_type] = g
        print(f"{name:<24}{g['price']:>10.4f}{g['delta']:>10.4f}{g['gamma']:>10.4f}"
              f"{g['theta']:>11.4f}{g['theta'] / 365:>11.5f}")

    # NEW: reasonableness checks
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

    # NEW: optional - show the path plot for one option (set to True in Spyder)
    if False:
        MonteCarloEngineSimulator.show_plots = True
        simulator.simulate(OptionTrade(underlying, strike, risk_free_rate, volatility,
                                       time_to_maturity, 'BuoC', up_barrier), trade_pricer)


if __name__ == '__main__':
    main()
