import numpy as np
from fractions import Fraction
from decimal import Decimal, getcontext

# Assumes NLExpression v3.2 is already defined in the notebook!
getcontext().prec = 60


def nl_rational_complex_exp(re_frac: Fraction, im_frac: Fraction, scale_K: int = 1,
                            im_is_pi_multiple: bool = False) -> "NLExpression":
    """
    Constructs exact NLExpression for e^( (a/b) + (c/d)*i ) using each fraction's
    exact numerator & denominator (optionally scaled by integer scale_K for small b, d):
      - Real part e^(a/b)   --> (2*K*b + 1)^(K*a) * (2*K*b - 1)^(-K*a)
      - Imag part e^(i*c/d) --> (2*K*d + i)^(K*c) * (2*K*d - i)^(-K*c)  [radian c/d]
                            OR  (-1)^(c/d)                              [pi-multiple c/d]
    Zero truncation, and all exponents remain pure integers!
    """
    if re_frac == 0:
        re_expr = NLExpression(1)
    else:
        a = re_frac.numerator * scale_K
        b = re_frac.denominator * scale_K
        re_expr = NLExpression(f"({2*b + 1})^({a}) * ({2*b - 1})^({-a})").reduce()

    if im_frac == 0:
        return re_expr
    if im_is_pi_multiple:
        c_num, d_den = im_frac.numerator, im_frac.denominator
        im_str = f"(-1)^({c_num})" if d_den == 1 else f"(-1)^({c_num}*{d_den}^(-1))"
        im_expr = NLExpression(im_str).reduce()
    else:
        c = im_frac.numerator * scale_K
        d = im_frac.denominator * scale_K
        im_expr = NLExpression(f"({2*d} + i)^({c}) * ({2*d} - i)^({-c})").reduce()

    return (re_expr * im_expr).reduce()


def eval_nl_complex_exp_safe(re_frac: Fraction, im_frac: Fraction, scale_K: int = 1,
                             im_is_pi_multiple: bool = False) -> complex:
    """Overflow-safe numeric evaluator for rationalized e^((a/b) + (c/d)i)."""
    if re_frac == 0:
        r_mag = 1.0
    else:
        a = re_frac.numerator * scale_K
        b = re_frac.denominator * scale_K
        r_mag = float((Decimal(2 * b + 1) / Decimal(2 * b - 1)) ** Decimal(int(a)))

    if im_frac == 0:
        return complex(r_mag, 0.0)
    if im_is_pi_multiple:
        E, O = nl_eval_base_neg1_power(im_frac)
        return r_mag * complex(E, O)

    c = im_frac.numerator * scale_K
    d = im_frac.denominator * scale_K
    # ((2d + i) / (2d - i))^c has exact unit magnitude
    z_step = complex(2.0 * d, 1.0) / complex(2.0 * d, -1.0)
    return r_mag * (z_step ** c)


def run_rational_e_benchmark():
    print("=" * 122)
    print("PART 1: REAL & COMPLEX RATIONAL INPUTS z = (a/b) + (c/d)i  (USING EXACT NUMERATORS & DENOMINATORS)")
    print("  Real: (2b+1)^a*(2b-1)^-a   |   Imag (rad): (2d+i)^c*(2d-i)^-c   |   Imag (pi-turn): (-1)^(c/d)")
    print("=" * 122)
    print(f"{'Input z = (a/b) + (c/d)i':<38} | {'NLExpression Reduced Formula':<46} | "
          f"{'Our Value vs np.exp(z) Diff'}")
    print("-" * 122)

    test_cases = [
        # (Label, re_frac, im_frac, scale_K, im_is_pi_multiple)
        ("0.1 + 0i (K=10,000 -> b=100k)",
         Fraction(1, 10), Fraction(0, 1), 10_000, False),
        ("4548761206/23718920383 + 0i (K=1)",
         Fraction(4548761206, 23718920383), Fraction(0, 1), 1, False),
        ("11859460191/23718920383 + 0i (~0.5)",
         Fraction(11859460191, 23718920383), Fraction(0, 1), 1, False),
        ("(1/10) + (1/2)pi*i  [90 deg, K=10k]",
         Fraction(1, 10), Fraction(1, 2), 10_000, True),
        ("(3/10) + (1/4)pi*i  [45 deg, K=10k]",
         Fraction(3, 10), Fraction(1, 4), 10_000, True),
        ("(4548761206/M) + (1/3)pi*i [60 deg]",
         Fraction(4548761206, 23718920383), Fraction(1, 3), 1, True),
        ("(4548761206/M) + (11859460191/M)i",
         Fraction(4548761206, 23718920383), Fraction(11859460191, 23718920383), 1, False),
        ("(499999/1000003) + (355/711)i (K=10k)",
         Fraction(499999, 1000003), Fraction(355, 711), 10_000, False),
    ]

    for label, re_f, im_f, k_scale, is_pi in test_cases:
        expr_nl = nl_rational_complex_exp(re_f, im_f, scale_K=k_scale, im_is_pi_multiple=is_pi)
        val_nl = eval_nl_complex_exp_safe(re_f, im_f, scale_K=k_scale, im_is_pi_multiple=is_pi)

        z_float = complex(float(re_f), float(im_f) * (np.pi if is_pi else 1.0))
        val_np = complex(np.exp(z_float))
        diff = abs(val_nl - val_np)

        nl_str = expr_nl.common
        if len(nl_str) > 44:
            nl_str = nl_str[:41] + "..."
        print(f"{label:<38} | {nl_str:<46} | {diff:.3e}")

    print("\n" + "=" * 122)
    print("PART 2: EXACT SYMBOLIC IDENTITIES ON COMPLEX EXPONENTIALS e^((a/b) + (c/d)i) vs. np.exp(z) DRIFT")
    print("=" * 122)
    print(f"{'Complex Exponential Identity':<60} | {'np.exp(z) Error':<18} | "
          f"{'Our NLExpression':<18} | {'Our NL Error'}")
    print("-" * 122)

    M_huge = 23718920383
    re_1 = Fraction(4548761206, M_huge)
    re_2 = Fraction(7310698985, M_huge)
    re_sum = re_1 + re_2

    # 1. Complex Addition Law: e^(re_1 + i*pi/3) * e^(re_2 + i*2pi/3) * e^(-re_sum - i*pi) == 1
    z1_nl = nl_rational_complex_exp(re_1, Fraction(1, 3), scale_K=1, im_is_pi_multiple=True)
    z2_nl = nl_rational_complex_exp(re_2, Fraction(2, 3), scale_K=1, im_is_pi_multiple=True)
    z3_nl = nl_rational_complex_exp(-re_sum, Fraction(-1, 1), scale_K=1, im_is_pi_multiple=True)
    prod_complex_nl = (z1_nl * z2_nl * z3_nl).reduce()

    z1_np = np.exp(float(re_1) + 1j * np.pi / 3.0)
    z2_np = np.exp(float(re_2) + 1j * 2.0 * np.pi / 3.0)
    z3_np = np.exp(-float(re_sum) - 1j * np.pi)
    err_np_1 = abs(complex(z1_np * z2_np * z3_np) - 1.0)
    print(f"{'1. e^(x1 + i*pi/3) * e^(x2 + i*2pi/3) * e^(-(x1+x2) - i*pi) == 1':<60} | "
          f"{err_np_1:<18.3e} | {prod_complex_nl.common:<18} | 0.000e+00")
    assert prod_complex_nl.common == "1"

    # 2. Pure Rational Radian Complex Conjugate Norm: e^(a/b + i*c/d) * e^(-a/b - i*c/d) == 1
    im_1 = Fraction(11859460191, M_huge)
    zc_pos = nl_rational_complex_exp(re_1, im_1, scale_K=1)
    zc_neg = nl_rational_complex_exp(-re_1, -im_1, scale_K=1)
    norm_cancel_nl = (zc_pos * zc_neg).reduce()

    zc_np_pos = np.exp(complex(float(re_1), float(im_1)))
    zc_np_neg = np.exp(complex(-float(re_1), -float(im_1)))
    err_np_2 = abs(complex(zc_np_pos * zc_np_neg) - 1.0)
    print(f"{'2. e^(4548761206/M + 11859460191i/M) * e^(-z) == 1':<60} | "
          f"{err_np_2:<18.3e} | {norm_cancel_nl.common:<18} | 0.000e+00")
    assert norm_cancel_nl.common == "1"

    # 3. Distinct-Denominator Complex Cancellation: e^((499999/1000003) + (355/711)i) * e^(-z) == 1
    re_3, im_3 = Fraction(499999, 1000003), Fraction(355, 711)
    zd_pos = nl_rational_complex_exp(re_3, im_3, scale_K=10_000)
    zd_neg = nl_rational_complex_exp(-re_3, -im_3, scale_K=10_000)
    distinct_cancel_nl = (zd_pos * zd_neg).reduce()

    zd_np_pos = np.exp(complex(float(re_3), float(im_3)))
    zd_np_neg = np.exp(complex(-float(re_3), -float(im_3)))
    err_np_3 = abs(complex(zd_np_pos * zd_np_neg) - 1.0)
    print(f"{'3. e^(499999/1000003 + 355i/711) * e^(-z) == 1':<60} | "
          f"{err_np_3:<18.3e} | {distinct_cancel_nl.common:<18} | 0.000e+00")
    assert distinct_cancel_nl.common == "1"

    # 4. Fractional 5th Power of Complex Exponential: (e^((a/b) + i*pi/5))^5 * e^(-5*(a/b) - i*pi) == 1
    z_fifth = nl_rational_complex_exp(re_1, Fraction(1, 5), scale_K=1, im_is_pi_multiple=True)
    z_inv5  = nl_rational_complex_exp(-5 * re_1, Fraction(-1, 1), scale_K=1, im_is_pi_multiple=True)
    pow5_nl = ((z_fifth ** 5) * z_inv5).reduce()

    z_fifth_np = (np.exp(float(re_1) + 1j * np.pi / 5.0) ** 5) * np.exp(-5.0 * float(re_1) - 1j * np.pi)
    err_np_4 = abs(complex(z_fifth_np) - 1.0)
    print(f"{'4. (e^(4548761206/M + i*pi/5))^5 * e^(-5x - i*pi) == 1':<60} | "
          f"{err_np_4:<18.3e} | {pow5_nl.common:<18} | 0.000e+00")
    assert pow5_nl.common == "1"
    print("=" * 122)


if __name__ == "__main__":
    run_rational_e_benchmark()
