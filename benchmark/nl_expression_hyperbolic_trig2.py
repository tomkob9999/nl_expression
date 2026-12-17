import math


def nl_circular_and_hyperbolic(deg_k: int, M: int = 360, pos_base: int = 2):
    """
    Compare Circular Trig (base -1) and Hyperbolic Trig (positive base = 2)
    at the exact same degree step deg_k out of M = 360:
      Circular state   : B_circ = (i)^(4 * deg_k / M)  --> (-1)^(2 * deg_k / M)
      Hyperbolic state : B_hyp  = (pos_base)^(2 * deg_k / M)
    """
    half  = NLExpression("2^(-1)")
    i_inv = NLExpression("i^(-1)")

    # 1. Circular Trig on negative base (-1)
    circ_state = NLExpression(f"(i)^(4 * {deg_k} / {M})").reduce()
    circ_inv   = (circ_state ** NLExpression(-1)).reduce()
    cos_expr   = (half * (circ_state + circ_inv)).reduce()
    sin_expr   = (half * i_inv * (circ_state - circ_inv)).reduce()

    # 2. Hyperbolic Trig on positive base (+2) with the exact same rational exponent
    hyp_state  = NLExpression(f"({pos_base})^(2 * {deg_k} / {M})").reduce()
    hyp_inv    = (hyp_state ** NLExpression(-1)).reduce()
    cosh_expr  = (half * (hyp_state + hyp_inv)).reduce()
    sinh_expr  = (half * (hyp_state - hyp_inv)).reduce()

    return (circ_state, cos_expr, sin_expr), (hyp_state, cosh_expr, sinh_expr)


def run_30_45_60_comparison():
    angles = [0, 30, 45, 60, 90, 180, 360]
    M = 360

    print("=" * 132)
    print("SIDE-BY-SIDE AT 30 / 45 / 60 DEGREES: CIRCULAR TRIG (BASE -1, A^2+S^2=1) vs HYPERBOLIC TRIG (BASE +2, C^2-S^2=1)")
    print("=" * 132)
    hdr = (
        f"{'Angle':>7} | {'Circ .common':>14} | {'Cos (A)':>11} | {'Sin (S)':>11} | {'A^2+S^2':>8} || "
        f"{'Hyp .common':>14} | {'Cosh (C)':>11} | {'Sinh (S)':>11} | {'C^2-S^2':>8}"
    )
    print(hdr)
    print("-" * len(hdr))

    for deg in angles:
        (c_st, cos_e, sin_e), (h_st, cosh_e, sinh_e) = nl_circular_and_hyperbolic(deg, M, pos_base=2)

        ca = complex(cos_e.eval_numeric()).real
        cs = complex(sin_e.eval_numeric()).real
        circ_norm = (ca ** 2) + (cs ** 2)

        hc = complex(cosh_e.eval_numeric()).real
        hs = complex(sinh_e.eval_numeric()).real
        hyp_norm = (hc ** 2) - (hs ** 2)

        # Verify against standard math.cos/sin and math.cosh/sinh
        rad = 2.0 * math.pi * (deg / M)
        assert max(abs(ca - math.cos(rad)), abs(cs - math.sin(rad))) < 1e-14
        hyp_arg = (2.0 * deg / M) * math.log(2.0)
        assert max(abs(hc - math.cosh(hyp_arg)), abs(hs - math.sinh(hyp_arg))) < 1e-14
        assert abs(circ_norm - 1.0) < 1e-14 and abs(hyp_norm - 1.0) < 1e-14

        print(
            f"{f'{deg} deg':>7} | {c_st.common:>14} | {ca:>+11.6f} | {cs:>+11.6f} | {circ_norm:>+8.5f} || "
            f"{h_st.common:>14} | {hc:>+11.6f} | {hs:>+11.6f} | {hyp_norm:>+8.5f}"
        )

    print("=" * 132)
    print("ALL 30 / 45 / 60 DEGREE CIRCULAR & HYPERBOLIC ASSERTIONS PASSED.")
    print("=" * 132)


run_30_45_60_comparison()
