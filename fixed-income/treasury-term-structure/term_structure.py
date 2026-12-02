# Advanced Quantitative Analysis in Finance - Term Structure of Interest Rates
# Francis Ngwira
# September 2026

# Updated from Prof. Namini's class code to build a 3-month term structure:
# 3-month spot and forward rates, discount factors, and reasonableness checks.

import math

class TermStructure:

    def __init__(self, tenor_count, periods_per_year=2):
        self.bonds = []
        self.spot_rates = []
        self.forward_rates = []
        self.discount_factors = []
        self.tenor_count = tenor_count                  # 120 for a 3-month grid
        self.periods_per_year = periods_per_year        # compounding for REPORTED rates: 2 = semi-annual (US Treasury), 4 = quarterly
        self.semi_annual_spot_rates = [0.0] * 60        # 6-month curve, kept as an input
        for _ in range(self.tenor_count):
            self.spot_rates.append(0.0)
            self.forward_rates.append(0.0)
            self.discount_factors.append(0.0)

    def set_bonds(self, bonds):
        self.bonds = bonds

    def get_spot_rate(self, index):
        return self.spot_rates[index]

    def get_forward_rate(self, index):
        return self.forward_rates[index]

    def get_discount_factor(self, index):
        return self.discount_factors[index]

    def get_tenor(self, index):
        return (index + 1) * 0.25

    # rate conversion helpers

    def rate_from_growth(self, growth, t):
        """Rate (%) that turns $1 into `growth` over t years, compounded m times a year."""
        m = self.periods_per_year
        return m * (growth ** (1.0 / (m * t)) - 1.0) * 100.0

    def growth_from_rate(self, rate, t):
        """What $1 grows to over t years at `rate` (%), compounded m times a year."""
        m = self.periods_per_year
        return (1.0 + rate / 100.0 / m) ** (m * t)

    # spot rates

    def compute_spot_rates(self):
        semi = self.semi_annual_spot_rates
        bill_yields = {}                                # remember every bill's yield
        for bond in self.bonds:
            if bond.get_name() in ['3m', '6m', '9m']:   # keep all three bills
                bill_yields[bond.get_name()] = bond.compute_ytm()
            if bond.get_name() == '6m':
                semi[0] = bond.compute_ytm()
            elif bond.get_name() == '1y':
                bond.bootstrap_spot_rate(semi, 0, 1)
            elif bond.get_name() == '2y':
                bond.bootstrap_spot_rate(semi, 1, 3)
            elif bond.get_name() == '3y':
                bond.bootstrap_spot_rate(semi, 3, 5)
            elif bond.get_name() == '5y':
                bond.bootstrap_spot_rate(semi, 5, 9)
            elif bond.get_name() == '7y':
                bond.bootstrap_spot_rate(semi, 9, 13)
            elif bond.get_name() == '10y':
                bond.bootstrap_spot_rate(semi, 13, 19)
            elif bond.get_name() == '20y':
                bond.bootstrap_spot_rate(semi, 19, 39)
            elif bond.get_name() == '30y':
                bond.bootstrap_spot_rate(semi, 39, 59)

        # copy the 6-month points onto the 3-month grid.
        # Semi-annual slot k is tenor (k+1)*0.5 years = quarterly slot 2k+1.
        # Go through the growth of $1, so the rate comes out in our chosen compounding
        # (with m = 2 this just gives back the same semi-annual number).
        for k in range(len(semi)):
            t = (k + 1) * 0.5
            growth = (1.0 + semi[k] / 100.0 / 2.0) ** (k + 1)
            self.spot_rates[2 * k + 1] = self.rate_from_growth(growth, t)

        # the 3M and 9M bills: simple interest growth, then into our compounding
        self.spot_rates[0] = self.rate_from_growth(1.0 + bill_yields['3m'] / 100.0 * 0.25, 0.25)
        self.spot_rates[2] = self.rate_from_growth(1.0 + bill_yields['9m'] / 100.0 * 0.75, 0.75)

        # every other empty slot (1.25y, 1.75y, ...) sits halfway
        # between two known slots -> linear interpolation = the average of its neighbours.
        for i in range(4, self.tenor_count, 2):
            self.spot_rates[i] = (self.spot_rates[i - 1] + self.spot_rates[i + 1]) / 2.0

    # discount factors
    def compute_discount_factors(self):
        """DF_i = 1 / (1 + s_i/m)^(m * t_i). With m = 2 the power can be a half (e.g. 0.75y -> 1.5)."""
        for i in range(len(self.spot_rates)):
            self.discount_factors[i] = 1.0 / self.growth_from_rate(self.spot_rates[i], self.get_tenor(i))

    # forward rates
    def compute_forward_rates(self):
        """3-month forward starting at tenor i, annualized in our chosen compounding (%)."""
        for i in range(len(self.spot_rates) - 1):
            growth_one_quarter = self.discount_factors[i] / self.discount_factors[i + 1]
            self.forward_rates[i] = self.rate_from_growth(growth_one_quarter, 0.25)

    # reasonableness checks
    def check_reasonableness(self):
        """Prints a set of tests. Every line should say PASS."""
        tol = 1e-4
        results = []

        # Check 1: every bond, priced with our discount factors, must come back to its market price.
        # Coupons are paid every 6 months = every 2nd quarterly slot (slots 1, 3, 5, ...).
        for bond in self.bonds:
            if bond.get_name() in ['3m', '6m', '9m']:
                continue
            n = bond._count_coupon_payments                    # number of semi-annual payments
            coupon = bond.get_coupon() / 2.0                   # coupon per 6 months, % of face
            model_price = sum(coupon * self.discount_factors[2 * k + 1] for k in range(n))
            model_price += 100.0 * self.discount_factors[2 * n - 1]
            ok = abs(model_price - bond.get_price()) < tol
            results.append((f'Reprice {bond.get_name():>3} bond: model {model_price:9.5f} vs market {bond.get_price():9.5f}', ok))

        # Check 2: every bill, priced with our discount factors, matches its simple-interest price.
        for name, t, slot in [('3m', 0.25, 0), ('6m', 0.5, 1), ('9m', 0.75, 2)]:
            bill = [b for b in self.bonds if b.get_name() == name][0]
            market_df = 1.0 / (1.0 + bill.compute_ytm() / 100.0 * t)
            ok = abs(market_df - self.discount_factors[slot]) < 1e-8
            results.append((f'Reprice {name:>3} bill: model DF {self.discount_factors[slot]:.6f} vs market DF {market_df:.6f}', ok))

        # Check 3: at every 6-month date, our DF equals the DF from the earlier 6-month curve.
        worst = 0.0
        for k, r2 in enumerate(self.semi_annual_spot_rates):
            df_6m = 1.0 / (1.0 + r2 / 100.0 / 2.0) ** (k + 1)
            worst = max(worst, abs(df_6m - self.discount_factors[2 * k + 1]))
        results.append((f'DFs match the 6-month curve at every 6-month date (max gap {worst:.2e})', worst < 1e-10))

        # Check 4: two consecutive 3-month forwards compound to the 6-month forward over the same period.
        worst = 0.0
        for k in range(len(self.semi_annual_spot_rates) - 1):
            s_a, s_b = self.semi_annual_spot_rates[k], self.semi_annual_spot_rates[k + 1]
            growth_6m = (1 + s_b / 200) ** (k + 2) / (1 + s_a / 200) ** (k + 1)
            growth_q1 = self.growth_from_rate(self.forward_rates[2 * k + 1], 0.25)
            growth_q2 = self.growth_from_rate(self.forward_rates[2 * k + 2], 0.25)
            worst = max(worst, abs(growth_q1 * growth_q2 - growth_6m))
        results.append((f'Two 3M forwards compound to the 6M forward (max gap {worst:.2e})', worst < 1e-10))

        # Check 5: discount factors must fall as maturity rises (positive rates).
        ok = all(self.discount_factors[i + 1] < self.discount_factors[i] for i in range(self.tenor_count - 1))
        results.append(('Discount factors strictly decreasing', ok))

        # Check 6: no negative forward rates.
        low = min(self.forward_rates[:-1])
        results.append((f'All forward rates positive (lowest {low:.4f}%)', low > 0))

        # Check 7: start with $1 at the 3M spot, roll it through every 3-month forward,
        # and it must grow to exactly what each longer spot rate promises.
        worst = 0.0
        growth = self.growth_from_rate(self.spot_rates[0], 0.25)            # $1 grown to 0.25y
        for i in range(self.tenor_count - 1):
            growth *= self.growth_from_rate(self.forward_rates[i], 0.25)     # roll one more quarter
            spot_growth = self.growth_from_rate(self.spot_rates[i + 1], self.get_tenor(i + 1))
            worst = max(worst, abs(growth - spot_growth))
        results.append((f'Rolling the 3M forwards rebuilds every spot rate (max gap {worst:.2e})', worst < 1e-10))

        print('\nReasonableness checks')
        for text, ok in results:
            print(f'  [{"PASS" if ok else "FAIL"}] {text}')
