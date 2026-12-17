import math
import time
from fractions import Fraction


# =============================================================================
# Restore original NLExpression._eval_node (in case previous cell modified it)
# =============================================================================
def _orig_eval_node(self, node_id):
    op, a1, a2 = self._table[node_id]
    if op == self.OP_INT:
        return float(a1)
    if op == self.OP_POW:
        ok_e, pe, qe = self._njit_extract_rational(self._table, self._count, a2)
        if self._table[a1, 0] == self.OP_INT and self._table[a1, 1] == -1 and ok_e and pe == 1 and qe == 2:
            return 1.0j
        base_val = self._eval_node(a1)
        exp_val = (pe / qe) if ok_e else self._eval_node(a2)
        return base_val ** exp_val
    if op == self.OP_MUL:
        return self._eval_node(a1) * self._eval_node(a2)
    if op == self.OP_ADD:
        return self._eval_node(a1) + self._eval_node(a2)
    raise ValueError(f"Cannot numerically evaluate symbolic variable '{self._id_to_sym[a1]}'.")

NLExpression._eval_node = _orig_eval_node


# =============================================================================
# NL Rational Trigonometry Builder (Using (-1)^(2^(-1)) Directly, No 'i')
# =============================================================================
def rationalize_input(k, M=360, max_den=10**9):
    """Split any integer, float, or string (k, M) into exact integers (k_int, M_int)."""
    if isinstance(k, int) and isinstance(M, int):
        return k, M
    frac_k = Fraction(str(k)).limit_denominator(max_den)
    frac_M = Fraction(str(M)).limit_denominator(max_den)
    combined = frac_k / frac_M
    return int(combined.numerator), int(combined.denominator)


def nl_trig_expressions(k, M=360):
    """
    Build and reduce state B^k, cos, and sin via NLExpression using explicit
    ((-1)^(2^(-1))) instead of 'i'.
    """
    k_int, M_int = rationalize_input(k, M)

    u_root     = NLExpression("(-1)^(2^(-1))")
    turn_exp   = NLExpression(4 * k_int) * (NLExpression(M_int) ** NLExpression(-1))
    state_expr = u_root ** turn_exp
    inv_expr   = state_expr ** NLExpression(-1)

    half  = NLExpression(2) ** NLExpression(-1)
    i_inv = u_root ** NLExpression(-1)

    state_expr = state_expr.reduce()
    cos_expr   = (half * (state_expr + inv_expr)).reduce()
    sin_expr   = (half * i_inv * (state_expr - inv_expr)).reduce()

    return state_expr, cos_expr, sin_expr, (k_int, M_int)


def nl_circular_and_hyperbolic(deg_k: int, M: int = 360, pos_base: int = 2):
    """
    Compare Circular Trig (base -1) and Hyperbolic Trig (positive base = 2)
    at the exact same degree step deg_k out of M = 360 without using 'i'.
    """
    u_root = NLExpression("(-1)^(2^(-1))")
    half   = NLExpression(2) ** NLExpression(-1)
    i_inv  = u_root ** NLExpression(-1)

    # 1. Circular Trig on negative base (-1)
    c_exp      = NLExpression(4 * deg_k) * (NLExpression(M) ** NLExpression(-1))
    circ_state = (u_root ** c_exp).reduce()
    circ_inv   = (circ_state ** NLExpression(-1)).reduce()
    cos_expr   = (half * (circ_state + circ_inv)).reduce()
    sin_expr   = (half * i_inv * (circ_state - circ_inv)).reduce()

    # 2. Hyperbolic Trig on positive base (+2) with the exact same rational exponent
    h_exp      = NLExpression(2 * deg_k) * (NLExpression(M) ** NLExpression(-1))
    hyp_state  = (NLExpression(pos_base) ** h_exp).reduce()
    hyp_inv    = (hyp_state ** NLExpression(-1)).reduce()
    cosh_expr  = (half * (hyp_state + hyp_inv)).reduce()
    sinh_expr  = (half * (hyp_state - hyp_inv)).reduce()

    return (circ_state, cos_expr, sin_expr), (hyp_state, cosh_expr, sinh_expr)


def exact_reference_cos_sin(k_int: int, M_int: int):
    """Independent reference for assertion checks."""
    rem = Fraction(2 * (k_int % M_int), M_int)
    theta_ref = float(rem) * math.pi
    return math.cos(theta_ref), math.sin(theta_ref)


def run_nl_trigonometry_benchmark():
    total_assertions = 0

    # =========================================================================
    # PART 1: Symbolic Reduction & Automatic Float Splitting
    # =========================================================================
    print("=" * 126)
    print("PART 1: NLExpression SYMBOLIC REDUCTION & AUTOMATIC FLOAT SPLITTING")
    print("=" * 126)
    sample_k, sample_M = 345472, 360 * 23411
    st_expr, c_expr, s_expr, (k_i, M_i) = nl_trig_expressions(sample_k, sample_M)

    c_val = complex(c_expr.eval_numeric()).real
    s_val = complex(s_expr.eval_numeric()).real
    ref_c, ref_s = exact_reference_cos_sin(k_i, M_i)
    assert max(abs(c_val - ref_c), abs(s_val - ref_s)) < 1e-14
    total_assertions += 1

    print(f"Input Rational Turn   : k = {sample_k}, M = 360 * 23411 = {sample_M}")
    print(f"State .nl_encrypted   : {st_expr.nl_encrypted}")
    print(f"State .nl_fixed_point : {st_expr.nl_fixed_point}")
    print(f"State .common         : {st_expr.common}")
    print(f"State DAG Stats       : {st_expr.stats}")
    print(f"Cos   .nl_fixed_point : {c_expr.nl_fixed_point}")
    print(f"Sin   .nl_fixed_point : {s_expr.nl_fixed_point}")
    print(f"Cos   .eval_numeric() : {c_val:+.8f}")
    print(f"Sin   .eval_numeric() : {s_val:+.8f}\n")

    flt_deg = 73.75
    st_flt, c_flt, s_flt, (kf_i, Mf_i) = nl_trig_expressions(flt_deg, 360)
    cf_val = complex(c_flt.eval_numeric()).real
    sf_val = complex(s_flt.eval_numeric()).real
    ref_cf, ref_sf = exact_reference_cos_sin(kf_i, Mf_i)
    assert (kf_i, Mf_i) == (59, 288)
    assert max(abs(cf_val - ref_cf), abs(sf_val - ref_sf)) < 1e-14
    total_assertions += 2

    print(f"Auto-Split Float Input: {flt_deg} deg (M=360) --> Split into k_int={kf_i}, M_int={Mf_i}")
    print(f"Auto-Split .common    : {st_flt.common}  |  Cos={cf_val:+.8f}, Sin={sf_val:+.8f}\n")

    # =========================================================================
    # PART 2: Head-to-Head Across Quadrants, Float Inputs & Co-Prime Bases
    # =========================================================================
    print("=" * 126)
    print("PART 2: HEAD-TO-HEAD ACROSS QUADRANTS, AUTO-SPLIT FLOATS & CO-PRIME RATIONAL BASES")
    print("=" * 126)
    rational_cases = [
        ("M=3600 (30.0 deg)",         300,        3600),
        ("Float 73.7 deg (Auto)",     73.7,       360),
        ("Float 142.35 deg (Auto)",   142.35,     360),
        ("Float Turn 0.644167 (M=1)", 0.644167,   1),
        ("M=3600 (Quad IV)",          3188,       3600),
        ("Odd Base M=365",            91,         365),
        ("Wild 360*23411",            345472,     360 * 23411),
        ("Wild 360*77773",            9999991,    360 * 77773),
        ("Co-Prime 353/1133",         353,        1133),
        ("Prime Denom 100003",        71234,      100003),
    ]

    hdr2 = f"{'Test Case':<25} | {'Auto Split (k/M)':>20} | {'Reduced .common':>25} | {'NL Reducible A':>14} | {'math.cos':>14} | {'NL Unsolved S':>14} | {'math.sin':>14} | {'Max Diff':>9}"
    print(hdr2)
    print("-" * len(hdr2))

    for label, k, M in rational_cases:
        st_e, cos_e, sin_e, (k_int, M_int) = nl_trig_expressions(k, M)
        nl_a = complex(cos_e.eval_numeric()).real
        nl_s = complex(sin_e.eval_numeric()).real

        theta = 2.0 * math.pi * (k_int / M_int)
        std_cos = math.cos(theta)
        std_sin = math.sin(theta)
        diff = max(abs(nl_a - std_cos), abs(nl_s - std_sin))
        assert diff < 1e-14, f"Mismatch on {label}: {diff}"
        total_assertions += 1

        print(f"{label:<25} | {f'{k_int}/{M_int}':>20} | {st_e.common:>25} | {nl_a:>+14.8f} | {std_cos:>+14.8f} | {nl_s:>+14.8f} | {std_sin:>+14.8f} | {diff:>9.2e}")

    # =========================================================================
    # PART 3: Native Multi-Turn Reduction Inside NLExpression
    # =========================================================================
    print("\n" + "=" * 126)
    print("PART 3: NATIVE MULTI-TURN REDUCTION INSIDE NLExpression (RAW k PASSED DIRECTLY)")
    print("=" * 126)
    base_M = 360
    large_numerator_cases = [
        ("0 Turns + 30 deg",            30),
        ("1 Turn + 30 deg",             360 + 30),
        ("2 Turns + 30 deg",            2 * 360 + 30),
        ("4 Turns + 73.25 deg (Float)", 4 * 360 + 73.25),
        ("27 Turns + 280 deg",          10000),
        ("2,777 Turns + 279 deg",       999999),
        ("Negative -14.23 Turns",      -5123),
        ("1,000,000 Turns + 30 deg",    1_000_000 * 360 + 30),
        ("1,000,000,000 Turns + 30",    1_000_000_000 * 360 + 30),
    ]

    hdr3 = f"{'Description':<27} | {'Raw Input k':>15} | {'Reduced .common':>16} | {'NL Reducible A':>14} | {'NL Unsolved S':>14} | {'NL vs Exact':>11} | {'Unreduced Float Err':>19}"
    print(hdr3)
    print("-" * len(hdr3))

    for desc, k in large_numerator_cases:
        st_e, cos_e, sin_e, (k_int, M_int) = nl_trig_expressions(k, base_M)
        nl_a = complex(cos_e.eval_numeric()).real
        nl_s = complex(sin_e.eval_numeric()).real

        ref_c, ref_s = exact_reference_cos_sin(k_int, M_int)
        nl_err = max(abs(nl_a - ref_c), abs(nl_s - ref_s))

        naive_theta = 2.0 * math.pi * (k_int / M_int)
        naive_err = max(abs(math.cos(naive_theta) - ref_c), abs(math.sin(naive_theta) - ref_s))

        assert nl_err < 1e-14, f"NL error too large on {desc}: {nl_err}"
        total_assertions += 1

        print(f"{desc:<27} | {str(k):>15} | {st_e.common:>16} | {nl_a:>+14.8f} | {nl_s:>+14.8f} | {nl_err:>11.2e} | {naive_err:>19.2e}")

    # =========================================================================
    # PART 4: Performance & Scaling Benchmark
    # =========================================================================
    print("\n" + "=" * 126)
    print("PART 4: PERFORMANCE BENCHMARK (RAW NUMERATORS REDUCED NATIVELY BY NLExpression)")
    print("=" * 126)
    N_runs = 2000
    perf_scales = [
        ("Small Numerator (k = 30)",               30,                           360),
        ("Float Degree (k = 73.75)",               73.75,                        360),
        ("Medium Numerator (k = 10,000)",          10_000,                       360),
        ("Million Turns (k = 360,000,030)",        1_000_000 * 360 + 30,         360),
        ("Billion Turns (k = 360,000,000,030)",    1_000_000_000 * 360 + 30,     360),
    ]

    hdr4 = f"{'Scale Regime (Raw k in DAG)':<36} | {'Build+Reduce (ms)':>18} | {'Eval N Runs (ms)':>17} | {'DAG Nodes':>10} | {'Passes':>7} | {'Error vs Exact Ref':>18}"
    print(hdr4)
    print("-" * len(hdr4))

    for label, k_val, M_val in perf_scales:
        t0 = time.perf_counter()
        for _ in range(N_runs):
            st_e, cos_e, sin_e, (k_int, M_int) = nl_trig_expressions(k_val, M_val)
        t_build_reduce = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        for _ in range(N_runs):
            nl_a = complex(cos_e.eval_numeric()).real
            nl_s = complex(sin_e.eval_numeric()).real
        t_eval = (time.perf_counter() - t1) * 1000.0

        ref_c, ref_s = exact_reference_cos_sin(k_int, M_int)
        err_vs_ref = max(abs(nl_a - ref_c), abs(nl_s - ref_s))
        assert err_vs_ref < 1e-14
        total_assertions += 1
        stats = cos_e.stats

        print(f"{label:<36} | {t_build_reduce:>15.2f} ms | {t_eval:>14.2f} ms | {stats['dag_nodes']:>10d} | {stats['reduction_passes']:>7d} | {err_vs_ref:>18.2e}")

    # =========================================================================
    # PART 5: Side-by-Side 30 / 45 / 60 Degrees (Circular -1 vs Hyperbolic +2)
    # =========================================================================
    print("\n" + "=" * 126)
    print("PART 5: SIDE-BY-SIDE AT 30 / 45 / 60 DEGREES — CIRCULAR (BASE -1, A^2+S^2=1) vs HYPERBOLIC (BASE +2, C^2-S^2=1)")
    print("=" * 126)
    hdr5 = (
        f"{'Angle':>7} | {'Circ .common':>14} | {'Cos (A)':>11} | {'Sin (S)':>11} | {'A^2+S^2':>8} || "
        f"{'Hyp .common':>14} | {'Cosh (C)':>11} | {'Sinh (S)':>11} | {'C^2-S^2':>8}"
    )
    print(hdr5)
    print("-" * len(hdr5))

    for deg in [0, 30, 45, 60, 90, 180, 360]:
        (c_st, cos_e, sin_e), (h_st, cosh_e, sinh_e) = nl_circular_and_hyperbolic(deg, 360, pos_base=2)

        ca = complex(cos_e.eval_numeric()).real
        cs = complex(sin_e.eval_numeric()).real
        circ_norm = (ca ** 2) + (cs ** 2)

        hc = complex(cosh_e.eval_numeric()).real
        hs = complex(sinh_e.eval_numeric()).real
        hyp_norm = (hc ** 2) - (hs ** 2)

        rad = 2.0 * math.pi * (deg / 360)
        assert max(abs(ca - math.cos(rad)), abs(cs - math.sin(rad))) < 1e-14
        hyp_arg = (2.0 * deg / 360) * math.log(2.0)
        assert max(abs(hc - math.cosh(hyp_arg)), abs(hs - math.sinh(hyp_arg))) < 1e-14
        assert abs(circ_norm - 1.0) < 1e-14 and abs(hyp_norm - 1.0) < 1e-14
        total_assertions += 1

        print(
            f"{f'{deg} deg':>7} | {c_st.common:>14} | {ca:>+11.6f} | {cs:>+11.6f} | {circ_norm:>+8.5f} || "
            f"{h_st.common:>14} | {hc:>+11.6f} | {hs:>+11.6f} | {hyp_norm:>+8.5f}"
        )

    print("=" * 126)
    print(f"VERIFICATION COMPLETE: {total_assertions}/{total_assertions} BENCHMARK ASSERTIONS PASSED.")
    print("=" * 126)


run_nl_trigonometry_benchmark()