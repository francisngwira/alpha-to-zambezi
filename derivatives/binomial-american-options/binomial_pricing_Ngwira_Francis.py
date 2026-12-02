# Advanced Quantitative Analysis in Finance - Equity Derivatives
# Francis Ngwira
# October  8, 2026
# Exercise 1: Pricing an American Style Equity Derivative

import numpy as np
import scipy.stats as si


class OptionTrade:

    def __init__(self, underlying, strike, risk_free_rate, volatility, time_to_maturity,
                 option_type='C', exercise_type='E'):
        self.underlying = underlying
        self.strike = strike
        self.risk_free_rate = risk_free_rate
        self.volatility = volatility
        self.time_to_maturity = time_to_maturity
        self.option_type = option_type
        self.exercise_type = exercise_type


class Binomial:

    def __init__(self, trade):
        self.trade = trade

    def price_and_greeks(self, number_of_timesteps):
        """ Return a dict with price, delta, gamma and theta (theta per year). """
        if number_of_timesteps < 2:
            raise Exception('Need at least 2 time steps to compute gamma and theta')

        s0 = self.trade.underlying
        time_step = self.trade.time_to_maturity / number_of_timesteps
        u = np.exp(self.trade.volatility * np.sqrt(time_step))
        d = 1.0 / u

        # forward propagate to build the terminal prices (node j has j up-moves)
        payoffs = np.zeros(number_of_timesteps + 1)
        strikes = np.full(number_of_timesteps + 1, float(self.trade.strike))
        prices = np.asarray([s0 * (u ** j) * (d ** (number_of_timesteps - j))
                             for j in range(number_of_timesteps + 1)])

        # option payoffs at maturity
        if self.trade.option_type == 'C':
            payoffs[:] = np.maximum(prices - strikes, 0.0)
        else:
            payoffs[:] = np.maximum(strikes - prices, 0.0)

        # back propagate to get the option prices
        p = (np.exp(self.trade.risk_free_rate * time_step) - d) / (u - d)
        discount = np.exp(-self.trade.risk_free_rate * time_step)
        step_values = {}  # NEW: store the option values at steps 2 and 1 for the Greeks

        for step in range(number_of_timesteps - 1, -1, -1):
            payoffs[:-1] = discount * (p * payoffs[1:] + (1.0 - p) * payoffs[:-1])
            prices[:] = prices[:] * u

            # check for early exercise (only the first step+1 nodes are live at this step)
            if self.trade.exercise_type == 'A':
                if self.trade.option_type == 'C':
                    payoffs[:] = np.maximum(payoffs[:], prices[:] - strikes[:])
                else:
                    payoffs[:] = np.maximum(payoffs[:], strikes[:] - prices[:])

            # NEW: after this step, payoffs[0..step] are the option values at time step 'step'
            # (index 0 = all down-moves, index step = all up-moves)
            if step in (1, 2):
                step_values[step] = payoffs[:step + 1].copy()

        f0 = payoffs[0]
        fd, fu = step_values[1]
        fdd, fud, fuu = step_values[2]

        # delta from the two nodes at step 1
        delta = (fu - fd) / (s0 * u - s0 * d)

        # gamma = change in delta between the upper and lower halves of step 2
        delta_up = (fuu - fud) / (s0 * u * u - s0)
        delta_down = (fud - fdd) / (s0 - s0 * d * d)
        gamma = (delta_up - delta_down) / (0.5 * (s0 * u * u - s0 * d * d))

        # theta: fud is at the same stock price as f0, but 2*dt later
        theta = (fud - f0) / (2.0 * time_step)

        return {'price': f0, 'delta': delta, 'gamma': gamma, 'theta': theta}

    def price(self, number_of_timesteps):
        """ Kept for compatibility with the class code. """
        return self.price_and_greeks(number_of_timesteps)['price']


def black_scholes(s, k, t, r, sigma, option_type='C'):
    """ Closed-form European price, delta, gamma and theta - used only as a benchmark. """
    d1 = (np.log(s / k) + (r + 0.5 * sigma ** 2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    pdf_d1 = si.norm.pdf(d1)
    gamma = pdf_d1 / (s * sigma * np.sqrt(t))
    if option_type == 'C':
        price = s * si.norm.cdf(d1) - k * np.exp(-r * t) * si.norm.cdf(d2)
        delta = si.norm.cdf(d1)
        theta = -s * pdf_d1 * sigma / (2 * np.sqrt(t)) - r * k * np.exp(-r * t) * si.norm.cdf(d2)
    else:
        price = k * np.exp(-r * t) * si.norm.cdf(-d2) - s * si.norm.cdf(-d1)
        delta = si.norm.cdf(d1) - 1.0   # NOTE: put delta is N(d1) - 1 (negative)
        theta = -s * pdf_d1 * sigma / (2 * np.sqrt(t)) + r * k * np.exp(-r * t) * si.norm.cdf(-d2)
    return {'price': price, 'delta': delta, 'gamma': gamma, 'theta': theta}


def print_row(label, g):
    print(f"{label:<28}{g['price']:>12.4f}{g['delta']:>12.4f}{g['gamma']:>12.4f}"
          f"{g['theta']:>12.4f}{g['theta'] / 365:>14.5f}")


def main():
    # standard Black-Scholes inputs
    underlying = 110
    strike = 100
    risk_free_rate = 0.05
    volatility = 0.25
    time_to_maturity = 1.0
    number_of_timesteps = 500

    print(f'\nBinomial tree, {number_of_timesteps} steps: S={underlying}, K={strike}, '
          f'r={risk_free_rate}, sigma={volatility}, T={time_to_maturity}')
    print(f"{'Option':<28}{'Price':>12}{'Delta':>12}{'Gamma':>12}{'Theta/yr':>12}{'Theta/day':>14}")
    print('-' * 90)

    for option_type, exercise_type, name in [('C', 'E', 'European Call'),
                                             ('C', 'A', 'American Call'),
                                             ('P', 'E', 'European Put'),
                                             ('P', 'A', 'American Put')]:
        trade = OptionTrade(underlying, strike, risk_free_rate, volatility, time_to_maturity,
                            option_type, exercise_type)
        greeks = Binomial(trade).price_and_greeks(number_of_timesteps)
        print_row(name, greeks)
        if exercise_type == 'E':
            bs = black_scholes(underlying, strike, time_to_maturity, risk_free_rate,
                               volatility, option_type)
            print_row('  Black-Scholes benchmark', bs)

    # convergence of the American put Greeks as the number of steps grows
    print('\nAmerican Put - convergence as the number of steps increases')
    print(f"{'Steps':<28}{'Price':>12}{'Delta':>12}{'Gamma':>12}{'Theta/yr':>12}{'Theta/day':>14}")
    print('-' * 90)
    trade = OptionTrade(underlying, strike, risk_free_rate, volatility, time_to_maturity, 'P', 'A')
    for n in [5, 50, 100, 500, 1000, 2000]:
        print_row(str(n), Binomial(trade).price_and_greeks(n))


if __name__ == '__main__':
    main()
