import math
from fractions import Fraction


def nl_hyperbolic_expressions(base_int: int, k: int, M: int):
    """
    Build the positive-base state B^k = (base_int)^(k / M) and extract:
      Hyperbolic Even Part (cosh-like) : C = 2^(-1) * (B^k + (B^k)^(-1))
      Hyperbolic Odd  Part (sinh-like) : S = 2^(-1) * (B^k - (B^k)^(-1))
    Notice: identical to circular cos/sin, except base_int > 0 (no i = (-1)^(2^(-1))).
    """
    state_expr = NLExpression(f"({base_int})^({k} / {M})").reduce()
    inv_expr   = (state_expr ** NLExpression(-1)).reduce()
    half       = NLExpression("2^(-1)")

    cosh_expr = (half * (state_expr + inv_expr)).reduce()
    sinh_expr = (half * (state_expr - inv_expr)).reduce()
    return state_expr, cosh_expr, sinh_expr


def run_hyperbolic_verification():
    print("=" * 118)
    print("TEST 1: POSITIVE BASE (b = 2) vs NEGATIVE BASE (-1) — UNBOUNDED STRETCH & C^2 - S^2 = 1")
    print("=" * 118)
    hdr1 = f"{'Step k/M':>12} | {'Reduced State .common':>22} | {'Hyperbolic C(k)':>16} | {'Hyperbolic S(k)':>16} | {'C^2 - S^2':>12} | {'Std cosh(k/M*ln2)':>18}"
    print(hdr1)
    print("-" * len(hdr1))

    M = 4
    for k in [0, 1, 2, 3, 4, 8, 16]:
        st_e, c_e, s_e = nl_hyperbolic_expressions(2, k, M)
        c_val = complex(c_e.eval_numeric()).real
        s_val = complex(s_e.eval_numeric()).real
        invariant = (c_val ** 2) - (s_val ** 2)

        # Equivalent continuous argument x = (k / M) * ln(2) so e^x = 2^(k/M)
        x_equiv = (k / M) * math.log(2.0)
        std_cosh = math.cosh(x_equiv)
        std_sinh = math.sinh(x_equiv)

        assert abs(invariant - 1.0) < 1e-12, f"C^2 - S^2 failed at k={k}: {invariant}"
        assert max(abs(c_val - std_cosh), abs(s_val - std_sinh)) < 1e-12

        print(f"{f'{k}/{M}':>12} | {st_e.common:>22} | {c_val:>+16.8f} | {s_val:>+16.8f} | {invariant:>+12.8f} | {std_cosh:>+18.8f}")

    print("\n" + "=" * 118)
    print("TEST 2: ALGEBRAIC CANCELLATION OF (C + S)^a * (C - S)^b IN NLExpression")
    print("=" * 118)
    # In NL Algebra: (C + S) = B^k and (C - S) = (B^k)^(-1)
    # Test ((C + S)^5) * ((C - S)^3) at k=3, M=7 on base b=5 --> should reduce to 5^(6/7)
    st_e, c_e, s_e = nl_hyperbolic_expressions(5, 3, 7)
    plus_branch  = (c_e + s_e).reduce()
    minus_branch = (c_e - s_e).reduce()
    combined     = ((plus_branch ** NLExpression(5)) * (minus_branch ** NLExpression(3))).reduce()

    expected     = NLExpression("(5)^(6 / 7)").reduce()
    diff_comb    = abs(complex(combined.eval_numeric()) - complex(expected.eval_numeric()))
    assert diff_comb < 1e-14

    print(f"C + S .common                      : {plus_branch.common}")
    print(f"C - S .common                      : {minus_branch.common}")
    print(f"((C + S)^5 * (C - S)^3) .common    : {combined.common}")
    print(f"Expected (5)^(6/7) .common         : {expected.common}  (Numeric diff: {diff_comb:.2e})")
    print("=" * 118)
    print("ALL HYPERBOLIC TRIGONOMETRY ASSERTIONS PASSED.")
    print("=" * 118)


run_hyperbolic_verification()