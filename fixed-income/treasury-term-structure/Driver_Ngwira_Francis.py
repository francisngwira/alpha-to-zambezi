# Advanced Quantitative Analysis in Finance - Term Structure of Interest Rates
# Francis Ngwira
# September 2026

# Updated from Prof. Namini's class code to build a 3-month term structure:
# 3-month spot and forward rates, discount factors, and reasonableness checks.

import matplotlib.pyplot as plt

import os

from bill import Bill
from bond import Bond
from read_bond_info import read_bills_from_file, read_bonds_from_file
from term_structure import TermStructure

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    # bonds and bills filenames
    bills_data_file = os.path.join(BASE_DIR, "bills.txt")
    bonds_data_file = os.path.join(BASE_DIR, "bonds.txt")
    bonds = []

    # read bills from a file and instantiate bill objects
    bill_instruments = read_bills_from_file(bills_data_file)
    for bill_instrument in bill_instruments:
        bill = Bill(bill_instrument[0], bill_instrument[1], bill_instrument[2], bill_instrument[3])
        bill.set_price(float(bill_instrument[3]))
        bonds.append(bill)

    # read bonds from a file and instantiate bond objects
    bond_instruments = read_bonds_from_file(bonds_data_file)
    for bond_instrument in bond_instruments:
        bond = Bond(bond_instrument[0], bond_instrument[1], bond_instrument[2],
                    bond_instrument[3], bond_instrument[4])
        bond.set_price(float(bond_instrument[5]))
        bonds.append(bond)

    # print bonds
    print(f'Name\tCoupon\tIssueDate\tMaturityDate\tQuote\t\tYTM')
    for bond in bonds:
        print(f'{bond.get_name()}\t{bond.get_coupon():10.4f}' +
              f'\t{bond.get_issue_date()}\t{bond.get_maturity_date()}' +
              f'\t{bond.get_price():10.4f}\t{bond.compute_ytm():10.4f}')

    # build the term structure
    COMPOUNDING = 2                      # 2 = semi-annual (US Treasury convention), where 4 = quarterly
    COMP_NAME = {2: 'semi-annually', 4: 'quarterly'}[COMPOUNDING]
    forward_rate_tenors = {'3M': (120, 0.25)}                        # CHANGED: was {'6M': (60, 0.50)}
    for forward_rate_tenor in forward_rate_tenors.keys():
        tenor_count = forward_rate_tenors[forward_rate_tenor][0]
        time_period = forward_rate_tenors[forward_rate_tenor][1]

        term_structure = TermStructure(tenor_count, COMPOUNDING)
        term_structure.set_bonds(bonds)
        term_structure.compute_spot_rates()
        term_structure.compute_discount_factors()
        term_structure.compute_forward_rates()

        tenors = [(i + 1) * time_period for i in range(tenor_count)]
        spot_rates, forward_rates, discount_factors = [], [], []
        for i in range(tenor_count):
            spot_rates.append(term_structure.get_spot_rate(i))
            forward_rates.append(term_structure.get_forward_rate(i))
            discount_factors.append(term_structure.get_discount_factor(i))

        print(f'\nAll rates in %, annualized, compounded {COMP_NAME}')    # NEW: state the convention
        print('Forward in row i covers the 3 months STARTING at that tenor (e.g. row 0 = 0.25y -> 0.50y)')
        print(f'Index\tTenor\tSpot Rate\tDiscount Factor\tForward {forward_rate_tenor} Rate')
        for i in range(tenor_count):
            tenor = (i + 1) * time_period
            if i < tenor_count - 1:
                forward_text = f'{term_structure.get_forward_rate(i):14.4f}'
            else:
                forward_text = f'{"n/a":>14}'           # no point beyond 30y to compute a forward to
            print(f'{i:3d}\t' +
                  f'{tenor:5.2f}y\t{term_structure.get_spot_rate(i):9.4f}' +
                  f'\t{term_structure.get_discount_factor(i):10.4f}' +
                  f'\t{forward_text}')

        term_structure.check_reasonableness()                          # Reasonable checks

        # CHANGED: plots that separate the 3-month and 6-month curves

        # Colours (fixed roles): blue = 3-month curve, orange = 6-month curve,
        # aqua = market bills, grey = straight-line (interpolated) fill.
        BLUE, ORANGE, AQUA, GREY = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984'

        # Which quarterly slots came from where
        semi_slots = list(range(1, tenor_count, 2))          # 0.5y, 1.0y, ... : Original 6-month curve
        bill_slots = [0, 2]                                  # 0.25y and 0.75y : 3M and 9M bills
        fill_slots = list(range(4, tenor_count, 2))          # 1.25y, 1.75y, ... : interpolated

        # The original  6-month forwards, annualized and put in the same compounding
        # compounding so they sit on the same scale as the computed 3-month forwards.
        semi = term_structure.semi_annual_spot_rates
        fwd6_tenors, fwd6_rates = [], []
        for k in range(len(semi) - 1):
            growth_6m = (1 + semi[k + 1] / 200) ** (k + 2) / (1 + semi[k] / 200) ** (k + 1)
            fwd6_tenors += [(k + 1) * 0.5, (k + 2) * 0.5]                   # flat across its 6 months
            fwd6_rates += [term_structure.rate_from_growth(growth_6m, 0.5)] * 2
        df6_tenors = [(k + 1) * 0.5 for k in range(len(semi))]
        df6 = [1 / (1 + semi[k] / 200) ** (k + 1) for k in range(len(semi))]

        def pick(values, slots):
            return [tenors[i] for i in slots], [values[i] for i in slots]

        fig, (ax0, ax1, ax2, ax3) = plt.subplots(figsize=(10, 16), nrows=4)

        # Panel 1: spot rates, every point coloured by where it came from
        for ax, x_max, title in [(ax0, 30, 'Spot Rates, 3-month grid (0-30y)'),
                                 (ax1, 5, 'Spot Rates, zoom on 0-5y')]:
            ax.plot(tenors, spot_rates, linewidth=1, color=GREY, zorder=1)
            ax.scatter(*pick(spot_rates, fill_slots), s=18, marker='s', color=GREY,
                       label='Interpolated (straight line)', zorder=2)
            ax.scatter(*pick(spot_rates, semi_slots), s=28, marker='o', color=ORANGE,
                       label='6-month curve (bootstrapped from bonds)', zorder=3)
            ax.scatter(*pick(spot_rates, bill_slots), s=60, marker='D', color=AQUA,
                       edgecolor='white', label='Market bills (3M, 9M)', zorder=4)
            ax.set_xlim(0, x_max + 0.25)
            ax.grid(True, alpha=0.3)
            ax.set_title(title)
            ax.set_xlabel('Tenor (yrs)')
            ax.set_ylabel(f'Spot rate (%, compounded {COMP_NAME})')
            ax.legend(loc='lower right', fontsize=8)
        ax1.set_ylim(0, max(spot_rates[:20]) * 1.1)

        # Panel 2: forwards, 3-month vs 6-month
        ax2.plot(fwd6_tenors, fwd6_rates, linewidth=2, color=ORANGE, label='6-month forwards (original, annualized)')
        # Each 3-month forward covers tenors[i] -> tenors[i] + 0.25; draw it flat across that quarter.
        fwd3_tenors, fwd3_rates = [], []
        for i in range(tenor_count - 1):
            fwd3_tenors += [tenors[i], tenors[i] + 0.25]
            fwd3_rates += [forward_rates[i]] * 2
        ax2.plot(fwd3_tenors, fwd3_rates, linewidth=1.5, color=BLUE, label='3-month forwards (new)')
        ax2.grid(True, alpha=0.3)
        ax2.set_title(f'Forward Rates: 3-month vs 6-month (%, compounded {COMP_NAME})')
        ax2.set_xlabel('Forward period starts at (yrs)')
        ax2.set_ylabel('Forward rate (%)')
        ax2.legend(loc='lower right', fontsize=8)

        # Panel 3: discount factors, the orange dots should sit exactly on the blue line
        ax3.plot(tenors, discount_factors, linewidth=2, color=BLUE, label='3-month curve')
        ax3.scatter(df6_tenors, df6, s=22, color=ORANGE, zorder=3, label='6-month curve')
        ax3.grid(True, alpha=0.3)
        ax3.set_title('Discount Factors: 6-month points sit on the 3-month curve')
        ax3.set_xlabel('Tenor (yrs)')
        ax3.set_ylabel('Discount factor')
        ax3.legend(loc='upper right', fontsize=8)

        plt.tight_layout()
        plt.savefig(os.path.join(BASE_DIR, 'term_structure_3M_charts.png'), dpi=120)    # NEW: also save a copy
        plt.show()


if __name__ == '__main__':
    main()
