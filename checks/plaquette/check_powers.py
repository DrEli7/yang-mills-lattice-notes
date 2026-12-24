"""Exact exponent comparisons for two choices of scale.

First check a power-law specialization with b >= S**(3/2 + sigma) and
epsilon = sigma/40. This preserves the coarser fixed-gamma comparisons.
Then work at rho = C0 S**(3/2) sqrt(log(2S)) / b, retaining logarithms.
These tests check only the listed comparisons, not their analytic derivation.
"""

from dataclasses import dataclass
from fractions import Fraction as F


def exponents(sigma):
    # All values in this function are powers of S, so products add them.
    eps = sigma / 40
    b = F(3, 2) + sigma
    nu = eps - b
    a = nu + F(1, 2)
    rho = a + 1
    kappa = sigma / 4
    small = {
        "strip correction at a power scale": F(3, 2) + 2 * eps - b,
        "chain contraction": rho,
        "divergence linear part": 3 - 2 * b,
        "divergence remainder": F(9, 2) + 2 * nu - b,
        "weighted source derivative": 2 + a - b,
        "linear path sum": F(1, 2) - b,
        "frame variation before square root": F(9, 2) + eps - 3 * b,
    }
    double = {
        "differentiated shell source": a - b - 2,
        "pairing of differentiated field": a - 3,
        "leading path derivative": rho - b - 3,
        "other path derivatives": nu + F(1, 2) - b - 2,
        "differentiated divergence": a - 2 * b,
        "diagonal Taylor error": a + 2 * nu,
        "quadratic pairing term": a - 2 * b,
        "quadratic shell term": -2 - 2 * b,
        "quartic remainder": -3 * b,
    }
    # Margin between required exponent and actual exponent.
    return {
        **{
            k: -(2 if k.endswith("square root") else 1) * kappa - v
            for k, v in small.items()
        },
        **{k: -4 - kappa - v for k, v in double.items()},
    }


def power_window():
    print("Power-window margins at sigma = 0 and sigma = 1/4")
    lo, hi = exponents(F(0)), exponents(F(1, 4))
    for key in lo:
        # Affineness gives a positive margin on the half-open interval.
        if lo[key] < 0 or hi[key] <= 0:
            raise ArithmeticError((key, lo[key], hi[key]))
        print(f"{key:40} {str(lo[key]):>6} {str(hi[key]):>7}")
    for gamma in (F(2, 7), F(3, 10), F(8, 25), F(33, 100), F(333, 1000)):
        sigma = (1 / gamma - 3) / 2
        if not (0 < sigma <= F(1, 4) and gamma * (F(3, 2) + sigma) == F(1, 2)):
            raise ArithmeticError(gamma)
        print(
            "gamma",
            gamma,
            "sigma",
            sigma,
            "coarse kappa",
            sigma / 4,
            "kappa",
            min(1, sigma / 2),
        )


@dataclass(frozen=True)
class Power:
    """The monomial rho**r * S**s * log(2S)**logarithm, up to constants."""

    r: F = F(0)
    s: F = F(0)
    logarithm: F = F(0)

    def __mul__(self, other):
        return Power(
            self.r + other.r, self.s + other.s, self.logarithm + other.logarithm
        )

    def __truediv__(self, other):
        return self * (other**-1)

    def __pow__(self, exponent):
        p = F(exponent)
        return Power(p * self.r, p * self.s, p * self.logarithm)

    def bounded(self):
        # Uniform in arbitrarily small rho>0, rho<=1 and S>=2.
        # A strictly negative scale power absorbs any fixed logarithm.
        return self.r >= 0 and (self.s < 0 or (self.s == 0 and self.logarithm <= 0))

    def __str__(self):
        return f"{str(self.r):>5}  {str(self.s):>5}  {str(self.logarithm):>5}"


def log_window():
    rho, s, ell = Power(r=1), Power(s=1), Power(logarithm=1)
    half = F(1, 2)
    b = s ** F(3, 2) * ell**half / rho
    nu = ell**half / b
    a = nu * s**half
    xi = nu * s
    single = {
        "chain contraction": (a * s, rho),
        "divergence Taylor remainder": (a**2 * ell, nu**2 * s ** F(3, 2)),
        "divergence linear part": (s**3 * ell**half / b**2, rho**2),
        "divergence nonlinear part": (nu**2 * s ** F(9, 2) / b, rho**3),
        "source derivative, kernel change": (s**2 * a / b, rho**2),
        "source derivative, prefix error": (s**2 * xi / b, rho**2),
        "linear path sum": (s**half / b, rho),
        "source path sum": (xi * s**half / b, rho**2),
        "residual path term": (s ** F(5, 2) * ell**half * xi**2 / b, rho**3),
        "squared source term": (xi**2, rho**2),
    }
    double = {
        "differentiated shell source": a * ell / (b * s**2),
        "spatial summation by parts": a / s**3,
        "path with h0": rho / (b * s**3),
        "other paths": nu * s**half / (b * s**2),
        "differentiated input": a**2 * s * ell / b**2,
        "differentiated outer kernel": a * ell / b**2,
        "one-block Taylor error": nu**3,
        "two-block Taylor error": nu**3 * ell,
        "higher local blocks": a * nu**2,
        "higher differentiated outputs": a * ell / b**2,
        "quadratic local remainder": ell * a / b**2,
        "quadratic shell remainder": ell / (b**2 * s**2),
        "quartic expansion remainder": b**-3,
    }
    target = rho / s**4
    ledger = dict(single)
    ledger.update({k: (v, target) for k, v in double.items()})
    print("Exponents after division by the target      rho      S    log")
    for key, (value, bound) in ledger.items():
        ratio = value / bound
        if not ratio.bounded():
            raise ArithmeticError((key, ratio))
        print(f"{key:41} {ratio}")

    # These deliberately coarser bounds cannot imply the stated estimate.
    # An additive exceptional-set error also cannot be divided through by
    # rho without a lower bound on rho.
    bad = {
        "unrefined outer kernel": a * ell**2 / b**2,
        "uniform bound on all three blocks": a * nu**2 * ell,
        "unprocessed single-face error": b**-2,
        "exceptional-set error alone": s**-12,
    }
    for key, estimate in bad.items():
        ratio = estimate / target
        if ratio.bounded():
            raise ArithmeticError(("unexpected acceptance", key, ratio))
        print(f"Rejected {key:32} {ratio}")


if __name__ == "__main__":
    power_window()
    log_window()
