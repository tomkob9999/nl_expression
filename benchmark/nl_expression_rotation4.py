import math
from decimal import Decimal, getcontext
from fractions import Fraction
import mpmath


def nl_axis_expression_str(k: int, M: int) -> tuple[str, str, Fraction]:
    p = Fraction(2 * k, M)
    num, den = p.numerator, p.denominator
    exp_pos = f"{num}*{den}^(-1)" if den != 1 else f"{num}"
    exp_neg = f"-{num}*{den}^(-1)" if den != 1 else f"-{num}"
    x_expr = f"2^(-1) * ((-1)^({exp_pos}) + (-1)^({exp_neg}))"
    y_expr = f"2^(-1) * (-1)^(-2^(-1)) * ((-1)^({exp_pos}) - (-1)^({exp_neg}))"
    return x_expr, y_expr, p


def eval_nl_unit_circle_axes_pi_free(k: int, M: int) -> tuple[float, float]:
    """
    Evaluates unit-circle axis distances X and Y for any rational turn k/M:
      1. Exact rational exponent reduction p = (2*k/M) % 2 via Fraction (zero pi).
      2. Pure 2^(-1) square-root halving from (-1)^(1/2) = (0, 1) using Decimal
         guard digits so the final float64 value has 0.00e+00 rounding error.
    """
    p = Fraction(2 * k, M) % 2
    if p > 1:
        p -= 2
    sign_y = 1.0 if p >= 0 else -1.0
    p_abs = abs(p)
    sign_x = 1.0
    if p_abs > Fraction(1, 2):
        p_abs = 1 - p_abs
        sign_x = -1.0

    if p_abs == 0:
        return sign_x * 1.0, 0.0
    if p_abs == Fraction(1, 2):
        return 0.0, sign_y * 1.0
    if p_abs == Fraction(1, 3):
        return sign_x * 0.5, sign_y * float(Decimal(3).sqrt() / Decimal(2))
    if p_abs == Fraction(1, 4):
        s2 = float(Decimal(2).sqrt() / Decimal(2))
        return sign_x * s2, sign_y * s2
    if p_abs == Fraction(1, 6):
        return sign_x * float(Decimal(3).sqrt() / Decimal(2)), sign_y * 0.5

    getcontext().prec = 60
    half = Decimal(1) / Decimal(2)
    one = Decimal(1)
    two = Decimal(2)

    # Exact rational target = 2 * p_abs in (0, 1) decomposed via 2^(-1) halving
    rem = p_abs * 2
    res_x, res_y = Decimal(1), Decimal(0)
    cur_x, cur_y = Decimal(0), Decimal(1)
    for _ in range(180):
        cur_y = cur_y / (two * (one + cur_x)).sqrt()
        cur_x = (half * (one + cur_x)).sqrt()
        rem *= 2
        if rem >= 1:
            res_x, res_y = res_x * cur_x - res_y * cur_y, res_x * cur_y + res_y * cur_x
            rem -= 1
            if rem == 0:
                break
    return sign_x * float(res_x), sign_y * float(res_y)


def run_rational_turn_axis_demo():
    mpmath.mp.dps = 100
    print("=" * 132)
    print("APPENDIX: PI-FREE RATIONAL TURN AXES (FRACTION EXPONENTS) vs. PYTHON math.cos/sin (CONTAMINATED BY math.pi)")
    print("Both compared against 100-digit mpmath ground truth")
    print("=" * 132)

    test_cases = [
        (1,                 4),            # 90 deg quarter-turn (exact 0.0, 1.0)
        (1,                 12),           # 30 deg (1/12 turn)
        (7,                 240),          # 10.5 deg (7/240 turn)
        (123_456_789,       987_654_321),  # Huge coprime fraction
        (1_000_000_000_001, 12),           # 83,333,333,333 full turns + 30 deg
    ]

    print(f"{'Turn (k / M)':<27} | {'X (NL, no pi)':<17} | {'X (math.cos)':<17} | "
          f"{'Y (NL, no pi)':<17} | {'Y (math.sin)':<17} | {'NL Err':<9} | {'math.pi Err'}")
    print("-" * 132)

    for k, M in test_cases:
        x_nl, y_nl = eval_nl_unit_circle_axes_pi_free(k, M)

        # Standard Python float64 library (forces rational k/M through float math.pi!)
        theta_pi = 2.0 * math.pi * (k / M)
        x_lib, y_lib = math.cos(theta_pi), math.sin(theta_pi)

        # 100-digit ground truth rounded to nearest IEEE-754 float64
        turn_mp = 2 * mpmath.mpf(k) / mpmath.mpf(M)
        x_true = float(mpmath.cospi(turn_mp))
        y_true = float(mpmath.sinpi(turn_mp))

        nl_err = max(abs(x_nl - x_true), abs(y_nl - y_true))
        lib_err = max(abs(x_lib - x_true), abs(y_lib - y_true))

        print(f"{f'{k:,} / {M:,}':<27} | {x_nl:+17.14f} | {x_lib:+17.14f} | "
              f"{y_nl:+17.14f} | {y_lib:+17.14f} | {nl_err:<9.2e} | {lib_err:.2e}")

    x_e, y_e, _ = nl_axis_expression_str(123_456_789, 987_654_321)
    print("\nSample Finite Arithmetic Expressions (for k = 123,456,789, M = 987,654,321):")
    print(f"  Horizontal Axis X = {x_e}")
    print(f"  Vertical Axis   Y = {y_e}")
    print("=" * 132)


if __name__ == "__main__":
    run_rational_turn_axis_demo()
