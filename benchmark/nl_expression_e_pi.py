import time
from decimal import Decimal, getcontext
import mpmath


def count_matching_leading_digits(str_a: str, str_b: str) -> int:
    """Count exact consecutive matching decimal digits after the decimal point ('X.')."""
    matched = 0
    for ch_a, ch_b in zip(str_a[2:], str_b[2:]):
        if ch_a == ch_b:
            matched += 1
        else:
            break
    return matched


# =============================================================================
# 1. Deriving 1,000 Digits of pi From Base -1 (Circular: A^2 + S^2 = 1)
#    Start at M = 4 (Area_4 = 2, A = 0) and halve the exponent via 2^(-1)
# =============================================================================
def derive_pi_1000_digits(num_digits: int = 1000):
    """
    Derive pi to num_digits from the M = 4 square on base -1 (Area_4 = 2, A = 0)
    by repeatedly halving the exponent via Vertical Reduction (2^(-1) square root):
      A_next    = ( 2^(-1) * (1 + A) )^(2^(-1))
      Area_2M   = Area_M * (A_next)^(-1)
    """
    guard = 45
    getcontext().prec = num_digits + guard
    half = Decimal(1) / Decimal(2)
    one  = Decimal(1)

    A_re   = Decimal(0)   # Reducible (cos) part of (-1)^(2/4) = (-1)^(2^(-1))
    area_M = Decimal(2)   # Exact area at M = 4

    steps = int(num_digits * 1.68) + 20   # 1,700 halving steps
    for _ in range(steps):
        A_re   = (half * (one + A_re)).sqrt()
        area_M = area_M / A_re

    getcontext().prec = num_digits + 5
    return +area_M, steps


# =============================================================================
# 2. Deriving 1,000 Digits of e From Hyperbolic Conservation (C^2 - S^2 = 1)
#    Start at step M = 2^K where S = 2^(-K), C = (1 + S^2)^(2^(-1)), double K times
# =============================================================================
def derive_e_1000_digits(num_digits: int = 1000):
    """
    Derive e to num_digits from the hyperbolic conservation identity C^2 - S^2 = 1:
    At subdivision M = 2^K, the unit hyperbolic odd step is S = M^(-1) = 2^(-K),
    and C - 1 = S^2 * (1 + (1 + S^2)^(2^(-1)))^(-1).
    Doubling the exponent K times via Vertical Reduction:
      (C_2x - 1) = 2 * S_x^2,   S_2x = 2 * C_x * S_x
    recovers C(1) = cosh(1) and S(1) = sinh(1), yielding e = C(1) + S(1)!
    """
    guard = 45
    getcontext().prec = num_digits + guard
    one, two = Decimal(1), Decimal(2)

    steps = int(num_digits * 1.68) + 20   # 1,700 doubling steps
    S_cur = two ** Decimal(-steps)
    # Exact C - 1 from C^2 - S^2 = 1 without losing digits in 1 + S^2:
    D_cur = (S_cur * S_cur) / (one + (one + S_cur * S_cur).sqrt())

    for _ in range(steps):
        C_cur = one + D_cur
        D_cur = two * (S_cur * S_cur)   # Since C_2x - 1 = 2*C_x^2 - 2 = 2*(C_x^2 - 1) = 2*S_x^2
        S_cur = two * C_cur * S_cur

    C_1 = one + D_cur
    S_1 = S_cur
    e_val = C_1 + S_1   # cosh(1) + sinh(1) = e
    getcontext().prec = num_digits + 5
    return +e_val, C_1, S_1, steps


# =============================================================================
# 3. Finite-M Step Table + 1,000-Digit Derivations of Both pi and e
# =============================================================================
def run_pi_and_e_derivation_benchmark():
    print("=" * 122)
    print("PART 1: FINITE-M PROGRESSION TOWARD pi (BASE -1, A^2+S^2=1) AND e (HYPERBOLIC C+S, C^2-S^2=1)")
    print("=" * 122)
    hdr1 = (
        f"{'Subdivisions M':>15} | {'Circular Area_M -> pi':>22} | {'pi Shortfall':>14} || "
        f"{'Hyperbolic (C+S)^M -> e':>24} | {'e Shortfall':>14}"
    )
    print(hdr1)
    print("-" * len(hdr1))

    getcontext().prec = 50
    one, two, half = Decimal(1), Decimal(2), Decimal("0.5")
    A_c = Decimal(0)
    area_c = Decimal(2)

    for k in range(0, 19, 2):
        M_val = 4 * (2 ** k)
        if k > 0:
            for _ in range(2):
                A_c = (half * (one + A_c)).sqrt()
                area_c = area_c / A_c

        S_h = one / Decimal(M_val)
        C_h = (one + S_h * S_h).sqrt()
        e_approx = (C_h + S_h) ** Decimal(M_val)

        pi_err = abs(float(area_c) - float(mpmath.pi))
        e_err  = abs(float(e_approx) - float(mpmath.e))
        print(
            f"{M_val:>15,d} | {float(area_c):>22.12f} | {pi_err:>14.2e} || "
            f"{float(e_approx):>24.12f} | {e_err:>14.2e}"
        )

    # =========================================================================
    # PART 2: 1,000-Digit Derivation of pi (Circular Base -1)
    # =========================================================================
    target_digits = 1000
    mpmath.mp.dps = target_digits + 50

    print("\n" + "=" * 122)
    print(f"PART 2: DERIVING {target_digits:,d} DIGITS OF pi FROM Area_4 = 2 (CIRCULAR: A^2 + S^2 = 1)")
    print("=" * 122)
    t0 = time.perf_counter()
    nl_pi, steps_pi = derive_pi_1000_digits(target_digits)
    t_pi_ms = (time.perf_counter() - t0) * 1000.0

    ref_pi_str = mpmath.nstr(mpmath.mp.pi, target_digits + 1)[:target_digits + 2]
    nl_pi_str  = str(nl_pi)[:target_digits + 2]
    match_pi   = count_matching_leading_digits(nl_pi_str, ref_pi_str)
    assert match_pi == target_digits, f"pi matched {match_pi} / {target_digits}"

    print(f"Subdivision Depth     : M = 2^{steps_pi + 2}  ({steps_pi} repeated 2^(-1) halvings from Area_4 = 2)")
    print(f"Computation Time      : {t_pi_ms:.2f} ms")
    print(f"First 100 Digits (NL) : {nl_pi_str[:102]}")
    print(f"First 100 Digits (Ref): {ref_pi_str[:102]}")
    print(f"Last  100 Digits (NL) : ...{nl_pi_str[-100:]}")
    print(f"Last  100 Digits (Ref): ...{ref_pi_str[-100:]}")
    print(f"Exact Matching Digits : {match_pi} / {target_digits} consecutive decimal digits of pi after '3.'")

    # =========================================================================
    # PART 3: 1,000-Digit Derivation of e (Hyperbolic Conservation C^2 - S^2 = 1)
    # =========================================================================
    print("\n" + "=" * 122)
    print(f"PART 3: DERIVING {target_digits:,d} DIGITS OF e FROM S_M = M^(-1) (HYPERBOLIC: C^2 - S^2 = 1, e = C + S)")
    print("=" * 122)
    t1 = time.perf_counter()
    nl_e, C_1, S_1, steps_e = derive_e_1000_digits(target_digits)
    t_e_ms = (time.perf_counter() - t1) * 1000.0

    ref_e_str = mpmath.nstr(mpmath.mp.e, target_digits + 1)[:target_digits + 2]
    nl_e_str  = str(nl_e)[:target_digits + 2]
    match_e   = count_matching_leading_digits(nl_e_str, ref_e_str)
    assert match_e == target_digits, f"e matched {match_e} / {target_digits}"

    # Verify C(1)^2 - S(1)^2 = 1 to 1,000 digits
    getcontext().prec = target_digits + 40
    hyp_invariant = (C_1 * C_1) - (S_1 * S_1)
    assert abs(hyp_invariant - Decimal(1)) < Decimal(10) ** (-target_digits)

    print(f"Subdivision Depth     : M = 2^{steps_e}  ({steps_e} repeated doublings from C^2 - S^2 = 1, e = C(1) + S(1))")
    print(f"Computation Time      : {t_e_ms:.2f} ms")
    print(f"First 100 Digits (NL) : {nl_e_str[:102]}")
    print(f"First 100 Digits (Ref): {ref_e_str[:102]}")
    print(f"Last  100 Digits (NL) : ...{nl_e_str[-100:]}")
    print(f"Last  100 Digits (Ref): ...{ref_e_str[-100:]}")
    print(f"Hyperbolic Invariant  : C(1)^2 - S(1)^2 = {str(hyp_invariant)[:50]}...")
    print(f"Exact Matching Digits : {match_e} / {target_digits} consecutive decimal digits of e after '2.'")
    print("=" * 122)
    print(f"VERIFICATION COMPLETE: BOTH pi ({match_pi}/1000 DIGITS) AND e ({match_e}/1000 DIGITS) MATCHED EXACTLY.")
    print("=" * 122)


run_pi_and_e_derivation_benchmark()