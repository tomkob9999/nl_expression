from fractions import Fraction


def det_2x2_ad_minus_bc(M):
    """
    Explicitly inspects the 2x2 matrix M = [[A, B], [C, D]]
    and computes A * D - B * C.
    """
    A, B = M[0][0], M[0][1]
    C, D = M[1][0], M[1][1]
    return A * D - B * C, A * D, B * C


def make_hyperbolic_matrix_2x2(base_b, p_exp):
    """
    Constructs the 2x2 hyperbolic matrix H = [[A, B], [C, D]]
    from our NL hyperbolic trig formulas on base_b:
      A = D = cosh_b(p) = 2^(-1) * (b^p + b^(-p))
      B = C = sinh_b(p) = 2^(-1) * (b^p - b^(-p))
    """
    bp_pos = base_b ** p_exp
    bp_neg = base_b ** (-p_exp)
    cosh_val = (bp_pos + bp_neg) / 2
    sinh_val = (bp_pos - bp_neg) / 2
    return [
        [cosh_val, sinh_val],
        [sinh_val, cosh_val],
    ]


def run_2x2_ad_minus_bc_inspection():
    print("=" * 116)
    print("PART 1: EXACT 2x2 MATRIX INSPECTION H = [[A, B], [C, D]] AND (A*D - B*C) IN EXACT FRACTIONS")
    print("=" * 116)
    print(f"{'Base b':<6} | {'Exp p':<6} | {'2x2 Matrix [[A, B], [C, D]]':<42} | "
          f"{'A*D':<14} | {'B*C':<14} | {'A*D - B*C'}")
    print("-" * 116)

    for b in [2, 3, 5]:
        for p in [1, 2, 3]:
            H = make_hyperbolic_matrix_2x2(Fraction(b, 1), p)
            det_val, ad_val, bc_val = det_2x2_ad_minus_bc(H)
            assert det_val == Fraction(1, 1)

            A_s, B_s = str(H[0][0]), str(H[0][1])
            C_s, D_s = str(H[1][0]), str(H[1][1])
            mat_str = f"[[{A_s}, {B_s}], [{C_s}, {D_s}]]"
            print(f"{b:<6} | {p:<6} | {mat_str:<42} | "
                  f"{str(ad_val):<14} | {str(bc_val):<14} | {det_val} (Exact!)")

    print("\n" + "=" * 116)
    print("PART 2: FRACTIONAL STEPS k/M ON BASE 2 — INSPECTING [[A, B], [C, D]] AND (A*D - B*C)")
    print("=" * 116)
    print(f"{'Step k / M':<24} | {'A (= D = cosh_2)':<18} | {'B (= C = sinh_2)':<18} | "
          f"{'A*D':<16} | {'B*C':<16} | {'A*D - B*C'}")
    print("-" * 116)

    test_steps = [
        (1,           4),
        (1,           12),
        (7,           240),
        (12_345,      1_000_000),
        (123_456_789, 987_654_321),
    ]

    for k, M in test_steps:
        p = float(Fraction(2 * k, M))
        H = make_hyperbolic_matrix_2x2(2.0, p)
        det_val, ad_val, bc_val = det_2x2_ad_minus_bc(H)
        assert abs(det_val - 1.0) < 1e-14

        A, B = H[0][0], H[0][1]
        print(f"{f'{k:,} / {M:,}':<24} | {A:+18.12f} | {B:+18.12f} | "
              f"{ad_val:+16.12f} | {bc_val:+16.12f} | {det_val:.14f}")

    print("=" * 116)


if __name__ == "__main__":
    run_2x2_ad_minus_bc_inspection()
