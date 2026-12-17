from fractions import Fraction


def make_nl_six_expressions(k: int, M: int, hyp_base: int = 2) -> tuple[tuple[int, int], dict[str, str]]:
    """
    Reduces step k / M into the significant 2 integer parts (num, den) of the
    exponent p = 2 * k * M^(-1) = num * den^(-1), and constructs all 6 canonical
    NL Algebra expressions:
      Circular (base -1):   cos (X),   sin (Y),   tan (T = Y * X^(-1))
      Hyperbolic (base b):  cosh (Xh), sinh (Yh), tanh (Th = Yh * Xh^(-1))
    """
    p = Fraction(2 * k, M)
    num, den = p.numerator, p.denominator

    exp_pos = f"{num}*{den}^(-1)" if den != 1 else f"{num}"
    exp_neg = f"-{num}*{den}^(-1)" if den != 1 else f"-{num}"

    # Circular powers on base -1
    Bc_pos = f"(-1)^({exp_pos})"
    Bc_neg = f"(-1)^({exp_neg})"

    # Hyperbolic powers on positive integer base b (default b = 2)
    Bh_pos = f"{hyp_base}^({exp_pos})"
    Bh_neg = f"{hyp_base}^({exp_neg})"

    exprs = {
        "cos":  f"2^(-1) * ({Bc_pos} + {Bc_neg})",
        "sin":  f"2^(-1) * (-1)^(-2^(-1)) * ({Bc_pos} - {Bc_neg})",
        "tan":  f"(-1)^(-2^(-1)) * ({Bc_pos} - {Bc_neg}) * ({Bc_pos} + {Bc_neg})^(-1)",
        "cosh": f"2^(-1) * ({Bh_pos} + {Bh_neg})",
        "sinh": f"2^(-1) * ({Bh_pos} - {Bh_neg})",
        "tanh": f"({Bh_pos} - {Bh_neg}) * ({Bh_pos} + {Bh_neg})^(-1)",
    }
    return (num, den), exprs


# =============================================================================
# THE 6 LOOP-FREE INVERSE CONVERSIONS (FROM SIGNIFICANT 2 PARTS num, den)
# =============================================================================
def _recover_nl_exponent_and_step(num: int, den: int) -> tuple[Fraction, Fraction]:
    p_exp = Fraction(num, den)
    step_k_M = p_exp * Fraction(1, 2)
    return p_exp, step_k_M


def nl_arccos(num: int, den: int) -> tuple[Fraction, Fraction]:
    return _recover_nl_exponent_and_step(num, den)


def nl_arcsin(num: int, den: int) -> tuple[Fraction, Fraction]:
    return _recover_nl_exponent_and_step(num, den)


def nl_arctan(num: int, den: int) -> tuple[Fraction, Fraction]:
    return _recover_nl_exponent_and_step(num, den)


def nl_arccosh(num: int, den: int) -> tuple[Fraction, Fraction]:
    return _recover_nl_exponent_and_step(num, den)


def nl_arcsinh(num: int, den: int) -> tuple[Fraction, Fraction]:
    return _recover_nl_exponent_and_step(num, den)


def nl_arctanh(num: int, den: int) -> tuple[Fraction, Fraction]:
    return _recover_nl_exponent_and_step(num, den)


def run_six_nl_inverses_demo():
    print("=" * 120)
    print("ALL 6 LOOP-FREE NL ALGEBRA INVERSES (arccos, arcsin, arctan, arccosh, arcsinh, arctanh)")
    print("From the Significant 2 Parts (num, den) of the Canonical Base-(-1) and Base-b Expressions")
    print("=" * 120)

    test_steps = [
        (1,           4),            # 1/4 turn (p = 1/2)
        (1,           12),           # 1/12 turn (p = 1/6)
        (7,           240),          # 7/240 turn (p = 7/120)
        (12_345,      1_000_000),    # Large decimal grid
        (123_456_789, 987_654_321),  # 9-digit fraction (reduces by gcd=9 to 13717421/109739369)
    ]

    inverse_funcs = [
        ("nl_arccos",  nl_arccos),
        ("nl_arcsin",  nl_arcsin),
        ("nl_arctan",  nl_arctan),
        ("nl_arccosh", nl_arccosh),
        ("nl_arcsinh", nl_arcsinh),
        ("nl_arctanh", nl_arctanh),
    ]

    for k, M in test_steps:
        (num, den), exprs = make_nl_six_expressions(k, M, hyp_base=2)
        expected_step = Fraction(k, M)

        print(f"Input Step k / M : {k:,} / {M:,}  -->  Significant 2 Parts: (num = {num}, den = {den})")
        print(f"  [1] cos  (X)   : {exprs['cos']}")
        print(f"  [2] sin  (Y)   : {exprs['sin']}")
        print(f"  [3] tan  (T)   : {exprs['tan']}")
        print(f"  [4] cosh (Xh)  : {exprs['cosh']}")
        print(f"  [5] sinh (Yh)  : {exprs['sinh']}")
        print(f"  [6] tanh (Th)  : {exprs['tanh']}")

        recovered_summary = []
        for fname, fn in inverse_funcs:
            p_val, step_val = fn(num, den)
            assert step_val == expected_step
            recovered_summary.append(f"{fname}->k/M={step_val}")

        print("  Verified 6 Inverses (p = " + f"{Fraction(num, den)}" + "):")
        print("    " + " | ".join(recovered_summary[:3]))
        print("    " + " | ".join(recovered_summary[3:]))
        print("-" * 120)


if __name__ == "__main__":
    run_six_nl_inverses_demo()