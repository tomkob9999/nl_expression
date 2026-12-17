

# =====================================================================
# EXACT NL SUBDIVISION ENGINE FOR BASE (-1)^(2k/M) (NO PI, NO E)
# =====================================================================
def nl_eval_base_neg1_power(p_frac):
    """
    Evaluates (-1)^p into its exact (Even_reducible, Odd_unsolved) float pair
    using pure 53-bit algebraic half-step subdivision from (-1)^1 = -1,
    without using math.pi, math.e, math.cos, or math.sin.
    """
    frac = Fraction(p_frac) % 2
    if frac > 1:
        frac -= 2
    sign_odd = 1.0 if frac >= 0 else -1.0
    f_abs = abs(frac)

    sign_even = 1.0
    if f_abs > Fraction(1, 2):
        f_abs = 1 - f_abs
        sign_even = -1.0

    if f_abs == 0:
        return sign_even * 1.0, 0.0
    if f_abs == Fraction(1, 2):
        return 0.0, sign_odd * 1.0
    if f_abs == Fraction(1, 3):
        return sign_even * 0.5, sign_odd * (3.0 ** 0.5) / 2.0
    if f_abs == Fraction(1, 4):
        s2 = (2.0 ** 0.5) / 2.0
        return sign_even * s2, sign_odd * s2
    if f_abs == Fraction(1, 6):
        return sign_even * (3.0 ** 0.5) / 2.0, sign_odd * 0.5

    # Full 53-bit binary half-step subdivision from (-1)^(1/2) = (0, 1)
    target = float(f_abs) * 2.0
    res_E, res_O = 1.0, 0.0
    cur_E, cur_O = 0.0, 1.0
    for _ in range(53):
        cur_O = cur_O / ((2.0 * (1.0 + cur_E)) ** 0.5)
        cur_E = ((1.0 + cur_E) / 2.0) ** 0.5
        target *= 2.0
        if target >= 1.0:
            res_E, res_O = res_E * cur_E - res_O * cur_O, res_E * cur_O + res_O * cur_E
            target -= 1.0
            if target == 0.0:
                break
    return sign_even * res_E, sign_odd * res_O


def make_base_neg1_pow(p_frac):
    """Creates NLExpression('(-1)^(p * q^-1)') for a Fraction p_frac."""
    f = Fraction(p_frac)
    if f.numerator == 0:
        return NLExpression("1")
    if f.denominator == 1:
        return NLExpression(f"(-1)**({f.numerator})").reduce()
    return NLExpression(f"(-1)**({f.numerator} * {f.denominator}**(-1))").reduce()


def matmul_nl(A, B):
    rows_A, cols_A = len(A), len(A[0])
    cols_B = len(B[0])
    out = [[NLExpression(0) for _ in range(cols_B)] for _ in range(rows_A)]
    for r in range(rows_A):
        for c in range(cols_B):
            acc = NLExpression(0)
            for k in range(cols_A):
                acc = (acc + (A[r][k] * B[k][c])).reduce()
            out[r][c] = acc.reduce()
    return out


def matvec_nl(A, vec):
    out = []
    for r in range(len(A)):
        acc = NLExpression(0)
        for c in range(len(vec)):
            acc = (acc + (A[r][c] * vec[c])).reduce()
        out.append(acc.reduce())
    return out


def eval_nl_real(expr):
    val = complex(expr.eval_numeric())
    assert abs(val.imag) < 1e-12, f"Unresolved imaginary part: {val.imag} in {expr.common}"
    return val.real


def run_orthogonal_eigen_exploration():
    print("=" * 84)
    print("PART 1: SYMBOLIC DISSECTION OF R = P * Lambda * P^-1 USING NLExpression v3.1")
    print("=" * 84)

    one = NLExpression("1")
    zero = NLExpression("0")
    i_pos = NLExpression("(-1)**(2**(-1))").reduce()       # +(-1)^(2^-1)
    i_neg = NLExpression("-1 * (-1)**(2**(-1))").reduce()  # -(-1)^(2^-1)
    half = NLExpression("2**(-1)").reduce()

    P = [
        [one, one],
        [i_neg, i_pos],
    ]
    P_inv = [
        [half, (half * i_pos).reduce()],
        [half, (half * i_neg).reduce()],
    ]

    print("Eigenvector Matrix P (angle-independent, built from (-1)^(2^-1)):")
    print(f"  [ {P[0][0].nl_irreducible:>22s} , {P[0][1].nl_irreducible:>22s} ]")
    print(f"  [ {P[1][0].nl_irreducible:>22s} , {P[1][1].nl_irreducible:>22s} ]\n")

    I_check = matmul_nl(P, P_inv)
    assert I_check[0][0].common == "1" and I_check[0][1].common == "0"
    assert I_check[1][0].common == "0" and I_check[1][1].common == "1"
    print("Symbolic Check P * P^-1 == [[1, 0], [0, 1]] : PASSED natively in @njit DAG!\n")

    test_angles = [
        ("0 deg",   Fraction(0, 1)),
        ("30 deg",  Fraction(1, 6)),
        ("45 deg",  Fraction(1, 4)),
        ("60 deg",  Fraction(1, 3)),
        ("90 deg",  Fraction(1, 2)),
        ("180 deg", Fraction(1, 1)),
    ]

    print(f"{'Angle':<8} | {'Exponent p':<10} | {'R_00 (cos)':<12} | {'R_01 (-sin)':<12} | "
          f"{'R_10 (+sin)':<12} | {'Max Diff vs Trig'}")
    print("-" * 84)

    for label, p_exp in test_angles:
        B_pos = make_base_neg1_pow(p_exp)
        B_neg = make_base_neg1_pow(-p_exp)

        Lambda = [
            [B_pos, zero],
            [zero, B_neg],
        ]

        R_sym = matmul_nl(matmul_nl(P, Lambda), P_inv)

        cos_nl = (half * (B_pos + B_neg)).reduce()
        sin_nl = (half * i_neg * (B_pos - B_neg)).reduce()

        # Verify symbolic subtraction R_sym - formula == 0 in @njit DAG!
        assert (R_sym[0][0] - cos_nl).reduce().common == "0"
        assert (R_sym[1][1] - cos_nl).reduce().common == "0"
        assert (R_sym[1][0] - sin_nl).reduce().common == "0"

        r00 = eval_nl_real(R_sym[0][0])
        r01 = eval_nl_real(R_sym[0][1])
        r10 = eval_nl_real(R_sym[1][0])
        r11 = eval_nl_real(R_sym[1][1])

        theta_rad = float(p_exp) * math.pi
        c_ref, s_ref = math.cos(theta_rad), math.sin(theta_rad)
        max_diff = max(abs(r00 - c_ref), abs(r01 + s_ref), abs(r10 - s_ref), abs(r11 - c_ref))

        print(f"{label:<8} | {str(p_exp):<10} | {r00:+12.8f} | {r01:+12.8f} | "
              f"{r10:+12.8f} | {max_diff:.2e}")

    # Spiral Matrix Verification (a = 3, b = 4, extension r = 5)
    lam1_spiral = NLExpression("3 + 4 * (-1)**(2**(-1))").reduce()
    lam2_spiral = NLExpression("3 - 4 * (-1)**(2**(-1))").reduce()
    Lambda_spiral = [[lam1_spiral, zero], [zero, lam2_spiral]]
    S_sym = matmul_nl(matmul_nl(P, Lambda_spiral), P_inv)
    det_spiral = (lam1_spiral * lam2_spiral).reduce()
    print("\nSpiral Matrix Check (a=3, b=4, extension r=5) via P * Lambda_spiral * P^-1:")
    print(f"  lambda_1 = {lam1_spiral.common} ,  lambda_2 = {lam2_spiral.common}")
    print(f"  Reconstructed S = [[{S_sym[0][0].common}, {S_sym[0][1].common}], "
          f"[{S_sym[1][0].common}, {S_sym[1][1].common}]]")
    print(f"  Binomial product lambda_1 * lambda_2 = {det_spiral.common} (= r^2 = 25, zero i left!)")

    print("\n" + "=" * 84)
    print("PART 2: EXACT HIGH-POWER ROTATION R^n VIA BASE-(-1) EXPONENT REDUCTION")
    print("Base rotation step: 3 degrees (p = 2k/M = 1/60 of a half-turn)")
    print("=" * 84)

    p_step = Fraction(1, 60)
    theta_step = float(p_step) * math.pi
    R_float = np.array([
        [math.cos(theta_step), -math.sin(theta_step)],
        [math.sin(theta_step),  math.cos(theta_step)],
    ], dtype=np.float64)

    power_tests = [10, 120_010, 120_000_010, 120_000_000_010]
    true_cos_30 = (3.0 ** 0.5) / 2.0
    true_sin_30 = 0.5
    R_exact_target = np.array([
        [true_cos_30, -true_sin_30],
        [true_sin_30,  true_cos_30],
    ], dtype=np.float64)

    print(f"{'Power n':<16} | {'NL Reduced Exp':<14} | {'NL Max Error':<14} | "
          f"{'Float64 MatPow Err':<18} | {'Float64 det(R^n)-1'}")
    print("-" * 84)

    for n in power_tests:
        p_n = (p_step * n) % 2
        B_n_pos = make_base_neg1_pow(p_n)
        B_n_neg = make_base_neg1_pow(-p_n)
        Lambda_n = [[B_n_pos, zero], [zero, B_n_neg]]
        R_nl_sym = matmul_nl(matmul_nl(P, Lambda_n), P_inv)

        R_nl_val = np.array([
            [eval_nl_real(R_nl_sym[0][0]), eval_nl_real(R_nl_sym[0][1])],
            [eval_nl_real(R_nl_sym[1][0]), eval_nl_real(R_nl_sym[1][1])],
        ])
        nl_err = np.max(np.abs(R_nl_val - R_exact_target))

        R_fl_n = np.linalg.matrix_power(R_float, n)
        fl_err = np.max(np.abs(R_fl_n - R_exact_target))
        det_drift = abs(np.linalg.det(R_fl_n) - 1.0)

        print(f"{n:<16,d} | {str(p_n):<14} | {nl_err:<14.2e} | "
              f"{fl_err:<18.2e} | {det_drift:.2e}")

    print("\n" + "=" * 84)
    print("PART 3: 4x4 CIRCULANT SHIFT MATRIX S_4 (90-DEGREE ROTATION IN 4D — HELLO FOURIER!)")
    print("Keeping the intermediate state X = P_4^-1 * x (DFT) and shifting via Lambda_4^t")
    print("=" * 84)

    x_vec = [NLExpression(v) for v in [10, 20, 30, 40]]
    quarter = NLExpression("4**(-1)").reduce()

    P4 = [[make_base_neg1_pow(Fraction(n * k, 2)) for k in range(4)] for n in range(4)]
    P4_inv = [[(quarter * make_base_neg1_pow(Fraction(-n * k, 2))).reduce() for n in range(4)] for k in range(4)]

    X_intermediate = matvec_nl(P4_inv, x_vec)
    print("Input vector x                     :", [int(eval_nl_real(v)) for v in x_vec])
    print("Kept Intermediate State X = P_4^-1*x:")
    for k, xk in enumerate(X_intermediate):
        print(f"  Mode k={k}: {xk.common}")

    x_reverted = [eval_nl_real(v) for v in matvec_nl(P4, X_intermediate)]
    print(f"\nRevert P_4 * X (shift t=0)         : {[round(v, 6) for v in x_reverted]}")

    for t_shift in [1, 2, 3, 4]:
        Lambda4_t = [
            [make_base_neg1_pow(Fraction(-k, 2) * t_shift) if r == k else zero for k in range(4)]
            for r in range(4)
        ]
        shifted_X = matvec_nl(Lambda4_t, X_intermediate)
        x_shifted = [eval_nl_real(v) for v in matvec_nl(P4, shifted_X)]
        print(f"Shifted P_4 * Lambda_4^({t_shift}) * X   : {[round(v, 6) for v in x_shifted]}")


if __name__ == "__main__":
    run_orthogonal_eigen_exploration()
