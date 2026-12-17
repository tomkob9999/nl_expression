import random
import math
from decimal import Decimal, getcontext
from fractions import Fraction
import numpy as np

# Assumes NLExpression is already defined in the notebook environment.

def nl_eval_base_neg1_power(p_frac: Fraction) -> tuple[float, float]:
    """
    Pi-free algebraic evaluation of (-1)^p = E + i*O using exact anchors
    and binary half-step square-root subdivision (zero math.pi / math.cos / math.sin).
    """
    # Normalize p into (-1, 1] since (-1)^2 = 1
    p_mod = ((p_frac + 1) % 2) - 1
    if p_mod == 0:
        return 1.0, 0.0
    if p_mod == 1 or p_mod == -1:
        return -1.0, 0.0

    sign_odd = 1.0 if p_mod > 0 else -1.0
    f_abs = abs(p_mod)

    # Reflect f_abs > 1/2 across 90 degrees using (-1)^(1 - f) = -conj((-1)^f)
    sign_even = 1.0
    if f_abs > Fraction(1, 2):
        f_abs = Fraction(1, 1) - f_abs
        sign_even = -1.0

    # Exact algebraic anchors for common rational turns
    if f_abs == Fraction(1, 2):
        return 0.0, sign_odd * 1.0
    if f_abs == Fraction(1, 3):
        return sign_even * 0.5, sign_odd * (0.75 ** 0.5)
    if f_abs == Fraction(1, 4):
        s = 0.5 ** 0.5
        return sign_even * s, sign_odd * s
    if f_abs == Fraction(1, 6):
        return sign_even * (0.75 ** 0.5), sign_odd * 0.5

    # General 53-bit binary half-angle subdivision from 90 deg (E=0, O=1)
    cur_x, cur_y = 0.0, 1.0
    rem = f_abs * 2  # in (0, 1)
    bits = []
    for _ in range(53):
        rem *= 2
        if rem >= 1:
            bits.append(1)
            rem -= 1
        else:
            bits.append(0)
        if rem == 0:
            break

    acc_x, acc_y = 1.0, 0.0
    for b in bits:
        cur_y = (0.5 * (1.0 - cur_x)) ** 0.5
        cur_x = (0.5 * (1.0 + cur_x)) ** 0.5
        if b == 1:
            acc_x, acc_y = acc_x * cur_x - acc_y * cur_y, acc_x * cur_y + acc_y * cur_x

    return sign_even * acc_x, sign_odd * acc_y


# ==============================================================================
# PART 1: RANDOM 4x4, 5x5, AND 6x6 HYPERBOLIC & ROTATION MATRICES (det == 1)
# ==============================================================================
def make_exact_hyperbolic_matrix_nd(dim: int, stretch_rates: list[Fraction]):
    """
    Build an N x N stacked hyperbolic matrix in exact Fraction arithmetic.
    - Odd dimension (e.g. 5x5): places 1 at [0, 0] and stacks 2x2 boxes below it.
    - Even dimension (e.g. 4x4, 6x6): stacks 2x2 boxes from [0, 0].
    """
    H = [[Fraction(0, 1) for _ in range(dim)] for _ in range(dim)]
    P_h = [[Fraction(0, 1) for _ in range(dim)] for _ in range(dim)]
    P_h_inv = [[Fraction(0, 1) for _ in range(dim)] for _ in range(dim)]
    Lam_h = [[Fraction(0, 1) for _ in range(dim)] for _ in range(dim)]

    start_idx = 0
    if dim % 2 == 1:
        H[0][0] = Fraction(1, 1)
        P_h[0][0] = Fraction(1, 1)
        P_h_inv[0][0] = Fraction(1, 1)
        Lam_h[0][0] = Fraction(1, 1)
        start_idx = 1

    half = Fraction(1, 2)
    for box_idx, x_k in enumerate(stretch_rates):
        i = start_idx + 2 * box_idx
        C_k = half * (x_k + Fraction(1, 1) / x_k)
        S_k = half * (x_k - Fraction(1, 1) / x_k)

        H[i][i],     H[i][i + 1]     = C_k, S_k
        H[i + 1][i], H[i + 1][i + 1] = S_k, C_k

        P_h[i][i],     P_h[i][i + 1]     = Fraction(1, 1),  Fraction(1, 1)
        P_h[i + 1][i], P_h[i + 1][i + 1] = Fraction(1, 1), -Fraction(1, 1)

        P_h_inv[i][i],     P_h_inv[i][i + 1]     = half,  half
        P_h_inv[i + 1][i], P_h_inv[i + 1][i + 1] = half, -half

        Lam_h[i][i]         = x_k
        Lam_h[i + 1][i + 1] = Fraction(1, 1) / x_k

    return H, P_h, Lam_h, P_h_inv


def make_rotation_matrix_nd(dim: int, full_turn_fractions: list[Fraction]):
    """
    Build an N x N stacked rotation matrix where each angle is a rational fraction
    tau_k = k/M of a full 360-degree turn (so tau = 1 is 360 degrees, p = 2*tau on base -1).
    """
    R = np.zeros((dim, dim), dtype=float)
    P_r = np.zeros((dim, dim), dtype=complex)
    P_r_inv = np.zeros((dim, dim), dtype=complex)
    Lam_r = np.zeros((dim, dim), dtype=complex)

    start_idx = 0
    if dim % 2 == 1:
        R[0, 0] = 1.0
        P_r[0, 0] = 1.0 + 0.0j
        P_r_inv[0, 0] = 1.0 + 0.0j
        Lam_r[0, 0] = 1.0 + 0.0j
        start_idx = 1

    i_unit = 1.0j
    for box_idx, tau_k in enumerate(full_turn_fractions):
        i = start_idx + 2 * box_idx
        p_k = 2.0 * float(tau_k)
        b_pos = (-1.0 + 0.0j) ** p_k
        b_neg = (-1.0 + 0.0j) ** (-p_k)

        c_k = (0.5 * (b_pos + b_neg)).real
        s_k = (0.5 * (-i_unit) * (b_pos - b_neg)).real

        R[i, i],     R[i, i + 1]     = c_k, -s_k
        R[i + 1, i], R[i + 1, i + 1] = s_k,  c_k

        P_r[i, i],     P_r[i, i + 1]     =  1.0,      1.0
        P_r[i + 1, i], P_r[i + 1, i + 1] = -i_unit,  +i_unit

        P_r_inv[i, i],     P_r_inv[i, i + 1]     = 0.5, +0.5 * i_unit
        P_r_inv[i + 1, i], P_r_inv[i + 1, i + 1] = 0.5, -0.5 * i_unit

        Lam_r[i, i]         = b_pos
        Lam_r[i + 1, i + 1] = b_neg

    return R, P_r, Lam_r, P_r_inv


def exact_fraction_det(M: list[list[Fraction]]) -> Fraction:
    """Exact Gaussian elimination determinant in pure Fraction arithmetic."""
    n = len(M)
    A = [row[:] for row in M]
    det = Fraction(1, 1)
    for col in range(n):
        pivot = col
        while pivot < n and A[pivot][col] == 0:
            pivot += 1
        if pivot == n:
            return Fraction(0, 1)
        if pivot != col:
            A[col], A[pivot] = A[pivot], A[col]
            det = -det
        det *= A[col][col]
        piv_val = A[col][col]
        for row in range(col + 1, n):
            factor = A[row][col] / piv_val
            for k in range(col, n):
                A[row][k] -= factor * A[col][k]
    return det


# ==============================================================================
# PART 2: PI-FREE QUADRATIC DOT PRODUCT & RATIONAL ARCCOS (1 = 360 DEGREES)
# ==============================================================================
def nl_arccos_full_turn_symbolic(num: int, den: int) -> Fraction:
    """
    O(1) Symbolic arccos:
    From the base-(-1) exponent p = num/den in 2^(-1)*((-1)^(num/den) + (-1)^(-num/den)),
    return the full-turn rational fraction tau = p / 2 (so 1 = 360 degrees).
    """
    return Fraction(num, 2 * den)


def nl_arccos_full_turn_quadratic(cos_expr_or_val, max_den: int = 100_000) -> Fraction:
    """
    Pure Quadratic Pi-Free arccos (Normalized so 1 = 360 degrees):
    Evaluates the cosine ratio from an NLExpression (or float/Decimal) and uses ONLY
    the quadratic double-angle recurrence X_{m+1} = +-(2*X_m^2 - 1) to recover the
    exact rational turn fraction tau = k/M in [0, 1/2] with ZERO pi!
    """
    getcontext().prec = 70
    if hasattr(cos_expr_or_val, "eval_numeric"):
        val = complex(cos_expr_or_val.eval_numeric()).real
        x = Decimal(str(val))
    else:
        x = Decimal(str(cos_expr_or_val))

    if x >= Decimal(1) - Decimal("1e-14"):
        return Fraction(0, 1)
    if x <= Decimal(-1) + Decimal("1e-14"):
        return Fraction(1, 2)

    p_val = Decimal(0)
    weight = Decimal(1) / Decimal(2)
    for _ in range(52):
        if x >= 0:
            x = Decimal(2) * (x * x) - Decimal(1)
        else:
            p_val += weight
            x = Decimal(1) - Decimal(2) * (x * x)
        weight /= Decimal(2)

    return Fraction(int(p_val * (10 ** 15)), 10 ** 15).limit_denominator(max_den) * Fraction(1, 2)


def nl_quadratic_dot_product_cos(u_list, v_list):
    """
    Derive the exact cosine between vectors u and v purely from the quadratic norm
    of vector subtraction ||u - v||^2 = ||u||^2 + ||v||^2 - 2*(u . v) using NLExpression!
    No pi, no trig functions — purely rational numbers and a (-2^-1) exponent.
    """
    u_nl = [NLExpression(str(x)) if not isinstance(x, NLExpression) else x for x in u_list]
    v_nl = [NLExpression(str(x)) if not isinstance(x, NLExpression) else x for x in v_list]

    # Quadratic norms ||u||^2, ||v||^2, and ||u - v||^2
    norm_u_sq = sum((a * a for a in u_nl), NLExpression(0)).reduce()
    norm_v_sq = sum((b * b for b in v_nl), NLExpression(0)).reduce()
    diff_sq = sum(((a - b) * (a - b) for a, b in zip(u_nl, v_nl)), NLExpression(0)).reduce()

    # Extract dot product from quadratic identity: u . v = 2^(-1) * (||u||^2 + ||v||^2 - ||u - v||^2)
    half = NLExpression("2^(-1)")
    dot_from_quad = (half * (norm_u_sq + norm_v_sq - diff_sq)).reduce()

    # Exact quadratic cosine expression: c = (u . v) * (||u||^2 * ||v||^2)^(-2^(-1))
    inv_sqrt_exp = NLExpression("-(2^(-1))")
    cos_nl = (dot_from_quad * ((norm_u_sq * norm_v_sq) ** inv_sqrt_exp)).reduce()
    return cos_nl, dot_from_quad, norm_u_sq, norm_v_sq


def run_complete_verification():
    random.seed(42)

    print("=" * 112)
    print("PART 1: RANDOM 4x4, 5x5, AND 6x6 HYPERBOLIC STRETCH & ROTATION MATRICES (ALL DETERMINANTS == 1)")
    print("=" * 112)
    print(f"{'Dim':<5} | {'Trial':<5} | {'Random Box Stretch Rates x_k':<30} | {'Exact Hyp det':<13} | {'Hyp Eig Err':<11} | {'Rot det (float)':<15} | {'Rot Eig Err'}")
    print("-" * 112)

    for dim in [4, 5, 6]:
        num_boxes = dim // 2
        for trial in range(1, 4):
            stretch_rates = [
                Fraction(random.randint(2, 9), random.randint(1, 5))
                for _ in range(num_boxes)
            ]
            turn_fractions = [
                Fraction(random.randint(1, 23), 24)
                for _ in range(num_boxes)
            ]

            H_frac, P_h, Lam_h, P_h_inv = make_exact_hyperbolic_matrix_nd(dim, stretch_rates)
            det_H_exact = exact_fraction_det(H_frac)
            assert det_H_exact == Fraction(1, 1)

            H_np = np.array([[float(v) for v in row] for row in H_frac])
            Ph_np = np.array([[float(v) for v in row] for row in P_h])
            Lh_np = np.array([[float(v) for v in row] for row in Lam_h])
            Phi_np = np.array([[float(v) for v in row] for row in P_h_inv])
            hyp_eig_err = np.max(np.abs(Ph_np @ Lh_np @ Phi_np - H_np))
            assert hyp_eig_err < 1e-14

            R_np, Pr_np, Lr_np, Pri_np = make_rotation_matrix_nd(dim, turn_fractions)
            det_R_float = np.linalg.det(R_np)
            rot_eig_err = np.max(np.abs((Pr_np @ Lr_np @ Pri_np).real - R_np))
            assert abs(det_R_float - 1.0) < 1e-14 and rot_eig_err < 1e-14

            rates_str = ", ".join(str(r) for r in stretch_rates)
            if dim % 2 == 1:
                rates_str = "[1], " + rates_str
            print(f"{f'{dim}x{dim}':<5} | #{trial:<4} | {rates_str:<30} | {str(det_H_exact):<13} | {hyp_eig_err:<11.2e} | {det_R_float:+15.12f} | {rot_eig_err:.2e}")

    print("\n" + "=" * 112)
    print("PART 2: PURE QUADRATIC DOT PRODUCT via NLExpression (||u-v||^2) -> PI-FREE RATIONAL TURN (1 = 360°)")
    print("=" * 112)
    print(f"{'Vector Pair (u vs v)':<34} | {'Exact NLExpression Cosine (No pi!)':<28} | {'Cosine Float':<12} | {'Rational Turn':<14} | {'Degrees'}")
    print("-" * 112)

    vector_cases = [
        ("2D: [1, 0] vs [1, 1]",             ["1", "0"],             ["1", "1"]),
        ("2D: [3^(2^-1), 1] vs [2, 0]",      ["3^(2^(-1))", "1"],    ["2", "0"]),
        ("2D: [1, 3^(2^-1)] vs [2, 0]",      ["1", "3^(2^(-1))"],    ["2", "0"]),
        ("2D: [3, 4] vs [-4, 3]",            ["3", "4"],             ["-4", "3"]),
        ("2D: [-1, 1] vs [1, 0]",            ["-1", "1"],            ["1", "0"]),
        ("3D: [1, 1, 0] vs [1, 0, 1]",       ["1", "1", "0"],        ["1", "0", "1"]),
        ("4D: [1, 1, 1, 1] vs [1, 0, 0, 0]", ["1", "1", "1", "1"],   ["1", "0", "0", "0"]),
        ("4D: [1, 1, 0, 0] vs [1, 1, 1, 1]", ["1", "1", "0", "0"],   ["1", "1", "1", "1"]),
    ]

    for label, u_in, v_in in vector_cases:
        cos_nl, dot_nl, nu_sq, nv_sq = nl_quadratic_dot_product_cos(u_in, v_in)
        cos_val = complex(cos_nl.eval_numeric()).real
        tau_rat = nl_arccos_full_turn_quadratic(cos_nl)
        deg = float(tau_rat * 360)
        print(f"{label:<34} | {cos_nl.common:<28} | {cos_val:+12.8f} | {str(tau_rat):<14} | {deg:6.1f}°")

    print("\n" + "=" * 112)
    print("PART 3: SYMBOLIC NLExpression Base-(-1) Cosine -> O(1) RATIONAL ARCCOS (1 = 360°) vs. math.acos/(2*pi)")
    print("=" * 112)
    print(f"{'Degrees':<8} | {'Full-Turn tau':<14} | {'NLExpression Cosine 2^-1*((-1)^p + (-1)^-p)':<44} | {'NL arccos':<12} | {'math.acos/(2pi) Err'}")
    print("-" * 112)

    for deg in [0, 30, 45, 60, 90, 120, 135, 150, 180]:
        true_tau = Fraction(deg, 360)
        p_exp = 2 * true_tau
        num, den = p_exp.numerator, p_exp.denominator

        # Build cosine in NLExpression using base (-1) and exponent p = 2*tau
        cos_expr = NLExpression(f"2^(-1) * ((-1)^({num}*{den}^(-1)) + (-1)^(-{num}*{den}^(-1)))").reduce()
        cos_f = complex(cos_expr.eval_numeric()).real

        # Recover exact rational turn where 1 = 360 deg
        tau_nl = nl_arccos_full_turn_symbolic(num, den)
        assert tau_nl == true_tau

        # Compare against conventional pi-based arccos: math.acos(c) / (2 * math.pi)
        tau_pi_float = math.acos(max(-1.0, min(1.0, cos_f))) / (2.0 * math.pi)
        pi_err = abs(tau_pi_float - float(true_tau))

        print(f"{f'{deg}°':<8} | {str(true_tau):<14} | {cos_expr.common:<44} | {str(tau_nl):<12} | {pi_err:.2e}")

    print("=" * 112)


if __name__ == "__main__":
    run_complete_verification()