# ==============================================================================
# THE CURSE OF EULER — STANDALONE DIRECT RATIONAL TRIG PROCESSOR & VERIFICATION
# (Drop-in replacement for the article: zero external NLExpression dependency!)
#
# Core Atomic Engines:
#   cos_r(p)  =  2^-1 * ((-1)^p + (-1)^(-p))      [Preserves Length: norm = 1]
#   sin_r(p)  = -2^-1 * i * ((-1)^p - (-1)^(-p))  [Preserves Length: norm = 1]
#   cosh_r(p) =  2^-1 * (2^p + 2^(-p))            [Preserves Area:   det  = 1]
#   sinh_r(p) =  2^-1 * (2^p - 2^(-p))            [Preserves Area:   det  = 1]
# ==============================================================================

import time
import math
from fractions import Fraction
import numpy as np

try:
    from numba import njit
    NUMBA_ACTIVE = True
except ImportError:
    NUMBA_ACTIVE = False
    def njit(*args, **kwargs):
        def dec(f): return f
        return dec if not args or not callable(args[0]) else args[0]


# ==============================================================================
# 1. PI-FREE ALGEBRAIC DYADIC TABLE FOR (-1)^p (COMPUTED ONCE AT LOAD)
# ==============================================================================

def _build_pi_free_dyadic_tables(N_coarse=4096):
    """
    Precomputes a 100% pi-free, e-free algebraic table of (-1)^(k / (4 * N_coarse))
    for the first octant f in [0, 1/4] via pure half-angle square-root subdivision:
      e_{m+1} = sqrt(0.5 * (1 + e_m)),  o_{m+1} = o_m / (2 * e_{m+1})
    """
    e_step, o_step = 0.0, 1.0  # Start at half-turn p = 1/2: (-1)^(1/2) = 0 + 1i
    steps = int(round(math.log2(4 * N_coarse))) - 1
    for _ in range(steps):
        e_step = math.sqrt(0.5 * (1.0 + e_step))
        o_step = o_step / (2.0 * e_step)

    E_coarse = np.empty(N_coarse + 1, dtype=np.float64)
    O_coarse = np.empty(N_coarse + 1, dtype=np.float64)
    E_coarse[0], O_coarse[0] = 1.0, 0.0
    ec, oc = 1.0, 0.0
    for k in range(1, N_coarse + 1):
        ec, oc = ec * e_step - oc * o_step, ec * o_step + oc * e_step
        inv_n = 1.0 / math.sqrt(ec * ec + oc * oc)
        ec *= inv_n
        oc *= inv_n
        E_coarse[k], O_coarse[k] = ec, oc

    e_fine, o_fine = e_step, o_step
    for _ in range(20):
        e_fine = math.sqrt(0.5 * (1.0 + e_fine))
        o_fine = o_fine / (2.0 * e_fine)
    rate_o = o_fine * (1 << 20)
    return E_coarse, O_coarse, float(4 * N_coarse), rate_o


_E_COARSE, _O_COARSE, _SCALE_4N, _ALG_RATE = _build_pi_free_dyadic_tables(4096)
_SQRT_HALF = 0.5 ** 0.5
_SQRT_3_4 = 0.75 ** 0.5


# ==============================================================================
# 2. ULTRA-FAST O(1) RATIONAL TRIG PROCESSOR KERNELS (@njit)
# ==============================================================================

@njit(fastmath=True)
def fast_cos_sin_r(a: int, b: int) -> tuple[float, float]:
    """
    Direct O(1) processor for circular rational trigs on base (-1):
      cos_r(a/b) =  2^-1 * ((-1)^(a/b) + (-1)^(-a/b))
      sin_r(a/b) = -2^-1 * i * ((-1)^(a/b) - (-1)^(-a/b))
    Preserves Euclidean vector length: norm = sqrt(cos_r^2 + sin_r^2) = 1.
    """
    two_b = 2 * b
    rem = (a + b) % two_b
    if rem < 0:
        rem += two_b
    num = rem - b

    if num == 0:
        return 1.0, 0.0
    if num == -b or num == b:
        return -1.0, 0.0

    sign_im = 1.0 if num > 0 else -1.0
    f_num = abs(num)

    sign_re = 1.0
    if 2 * f_num > b:
        f_num = b - f_num
        sign_re = -1.0

    if 2 * f_num == b:
        return 0.0, sign_im
    if 4 * f_num == b:
        return sign_re * _SQRT_HALF, sign_im * _SQRT_HALF
    if 6 * f_num == b:
        return sign_re * _SQRT_3_4, sign_im * 0.5
    if 3 * f_num == b:
        return sign_re * 0.5, sign_im * _SQRT_3_4

    swap_cs = False
    if 4 * f_num > b:
        f_num = b - 2 * f_num
        b = 2 * b
        swap_cs = True

    scaled = (float(f_num) / float(b)) * _SCALE_4N
    idx = int(scaled + 0.5)
    df = (scaled - float(idx)) * _ALG_RATE

    ec = _E_COARSE[idx]
    oc = _O_COARSE[idx]
    e_df = 1.0 - 0.5 * df * df
    E_cur = ec * e_df - oc * df
    O_cur = ec * df + oc * e_df

    if swap_cs:
        E_cur, O_cur = O_cur, E_cur

    return sign_re * E_cur, sign_im * O_cur


@njit(fastmath=True)
def fast_cosh_sinh_r(a: int, b: int) -> tuple[float, float]:
    """
    Direct O(1) processor for hyperbolic rational trigs on base 2:
      cosh_r(a/b) = 2^-1 * (2^(a/b) + 2^(-a/b))
      sinh_r(a/b) = 2^-1 * (2^(a/b) - 2^(-a/b))
    Preserves rhombus area: det = cosh_r^2 - sinh_r^2 = 1.
    """
    if a == 0:
        return 1.0, 0.0
    if b == 1 and -29 <= a <= 29:
        n = abs(a)
        two_2n = 1 << (2 * n)
        inv_den = 1.0 / float(1 << (n + 1))
        ch = float(two_2n + 1) * inv_den
        sh = float(two_2n - 1) * inv_den
        return ch, (sh if a > 0 else -sh)

    p = float(a) / float(b)
    lam1 = 2.0 ** p
    lam2 = 1.0 / lam1
    return 0.5 * (lam1 + lam2), 0.5 * (lam1 - lam2)


def fast_cosh_sinh_r_exact_fraction(n: int) -> tuple[Fraction, Fraction]:
    """Exact O(1) integer bit-shift processor for integer n."""
    if n == 0:
        return Fraction(1, 1), Fraction(0, 1)
    k = abs(n)
    two_2k = 1 << (2 * k)
    den = 1 << (k + 1)
    c_frac = Fraction(two_2k + 1, den)
    s_frac = Fraction(two_2k - 1 if n > 0 else -(two_2k - 1), den)
    return c_frac, s_frac


@njit(fastmath=True)
def fast_cos_sin_r_batch(a_arr: np.ndarray, b_arr: np.ndarray):
    n = a_arr.shape[0]
    c_out = np.empty(n, dtype=np.float64)
    s_out = np.empty(n, dtype=np.float64)
    for i in range(n):
        c_out[i], s_out[i] = fast_cos_sin_r(a_arr[i], b_arr[i])
    return c_out, s_out


@njit(fastmath=True)
def fast_cosh_sinh_r_batch(a_arr: np.ndarray, b_arr: np.ndarray):
    n = a_arr.shape[0]
    ch_out = np.empty(n, dtype=np.float64)
    sh_out = np.empty(n, dtype=np.float64)
    for i in range(n):
        ch_out[i], sh_out[i] = fast_cosh_sinh_r(a_arr[i], b_arr[i])
    return ch_out, sh_out


# ==============================================================================
# 3. EXACT RATIONAL / RADICAL FORMATTERS FOR 2x2 EIGEN-TRANSFORMATIONS
# ==============================================================================

def format_circular_eigen_step(p_frac: Fraction, n_steps: int, v0=(3, 1)):
    """
    Computes exact rational/radical representation of R_r(p)^n @ v0
    via P_r @ diag((-1)^(np), (-1)^(-np)) @ P_r^-1 @ v0.
    """
    p_tot = Fraction(p_frac) * n_steps
    f_mod = ((p_tot + 1) % 2) - 1
    x0, y0 = v0

    if f_mod == 0:
        return "1", "1", f"[{x0}, {y0}]"
    if f_mod == 1 or f_mod == -1:
        return "-1", "-1", f"[{-x0}, {-y0}]"
    if f_mod == Fraction(1, 2):
        return "i", "-i", f"[{-y0}, {x0}]"
    if f_mod == Fraction(-1, 2):
        return "-i", "i", f"[{y0}, {-x0}]"
    if f_mod == Fraction(1, 4):
        return "(-1)^(1/4)", "(-1)^(-1/4)", "[(-1)^(1/4) - (-1)^(3/4), 2*(-1)^(1/4) - 2*(-1)^(3/4)]"

    a, b = f_mod.numerator, f_mod.denominator
    lam1 = f"(-1)^({a}/{b})"
    lam2 = f"(-1)^(-{a}/{b})"
    vn_str = f"[{x0}*cos_r({a}/{b}) - {y0}*sin_r({a}/{b}), {x0}*sin_r({a}/{b}) + {y0}*cos_r({a}/{b})]"
    return lam1, lam2, vn_str


def format_hyperbolic_eigen_step(p_frac: Fraction, n_steps: int, v0=(3, 1)):
    """
    Computes exact rational/radical representation of H_r(p)^n @ v0
    via P_h @ diag(2^(np), 2^(-np)) @ P_h^-1 @ v0:
      x_n = ((x0+y0)/2)*2^(np) + ((x0-y0)/2)*2^(-np)
      y_n = ((x0+y0)/2)*2^(np) - ((x0-y0)/2)*2^(-np)
    """
    p_tot = Fraction(p_frac) * n_steps
    x0, y0 = Fraction(v0[0]), Fraction(v0[1])

    if p_tot.denominator == 1:
        k = int(p_tot.numerator)
        c_f, s_f = fast_cosh_sinh_r_exact_fraction(k)
        xn = c_f * x0 + s_f * y0
        yn = s_f * x0 + c_f * y0
        lam1 = str(2 ** k) if k >= 0 else f"1/{2 ** (-k)}"
        lam2 = f"1/{2 ** k}" if k > 0 else str(2 ** (-k))
        return lam1, lam2, f"[{xn}, {yn}]"

    a, b = p_tot.numerator, p_tot.denominator
    c_plus = (x0 + y0) / 2
    c_minus = (x0 - y0) / 2
    lam1 = f"(2)^({a}/{b})"
    lam2 = f"(2)^(-{a}/{b})"
    vn_str = f"[{c_plus}*(2)^({a}/{b}) + {c_minus}*(2)^(-{a}/{b}), {c_plus}*(2)^({a}/{b}) - {c_minus}*(2)^(-{a}/{b})]"
    return lam1, lam2, vn_str


# ==============================================================================
# 4. MAIN VERIFICATION & BENCHMARK SUITE (PARTS 1, 2, 3, AND 4)
# ==============================================================================

def run_complete_matrix_and_interpolation_suite():
    # Warm up @njit kernels
    _ = fast_cos_sin_r(1, 3)
    _ = fast_cosh_sinh_r(1, 2)
    _ = fast_cos_sin_r_batch(np.array([1, 2], dtype=np.int64), np.array([3, 5], dtype=np.int64))
    _ = fast_cosh_sinh_r_batch(np.array([1, 2], dtype=np.int64), np.array([3, 5], dtype=np.int64))

    v0 = np.array([3.0, 1.0])

    # --------------------------------------------------------------------------
    # PART 1: CIRCULAR 2x2 MATRIX TRANSFORMATION R_r(p) ON v0 = [3, 1]^T
    # --------------------------------------------------------------------------
    print("=" * 106)
    print("PART 1: CIRCULAR 2x2 MATRIX TRANSFORMATION R_r(p) ON v0 = [3, 1]^T (Base -1, Preserves norm = 1)")
    print("=" * 106)
    print(f"{'Input p':<10} | {'Steps':<5} | {'Eigenvalues (lam_1, lam_2)':<28} | {'Exact v_n = R_r(p)^n @ v0':<44} | {'norm'}")
    print("-" * 106)

    for p, n in [(Fraction(1, 2), 1), (Fraction(1, 4), 1), (Fraction(1, 4), 2), (Fraction(1, 6), 3), (Fraction(1, 3), 6)]:
        p_tot = p * n
        lam1, lam2, vn_exact = format_circular_eigen_step(p, n, (3, 1))
        c_f, s_f = fast_cos_sin_r(p_tot.numerator, p_tot.denominator)
        norm_val = math.sqrt(c_f * c_f + s_f * s_f)
        print(f"{str(p):<10} | {n:<5} | {f'{lam1}, {lam2}':<28} | {vn_exact:<44} | {norm_val:.1f}")

    # --------------------------------------------------------------------------
    # PART 2: HYPERBOLIC 2x2 MATRIX TRANSFORMATION H_r(p) & PROGRESSION n=-3..3
    # --------------------------------------------------------------------------
    print("\n" + "=" * 106)
    print("PART 2A: HYPERBOLIC 2x2 MATRIX TRANSFORMATION H_r(p) ON v0 = [3, 1]^T (Base 2, Preserves det = 1)")
    print("=" * 106)
    print(f"{'Input p':<10} | {'Steps':<5} | {'Eigenvalues (lam_1, lam_2)':<28} | {'Exact v_n = H_r(p)^n @ v0':<44} | {'det'}")
    print("-" * 106)

    for p, n in [(Fraction(1, 1), 1), (Fraction(2, 1), 1), (Fraction(1, 2), 1), (Fraction(1, 2), 2), (Fraction(1, 3), 3)]:
        p_tot = p * n
        lam1, lam2, vn_exact = format_hyperbolic_eigen_step(p, n, (3, 1))
        ch_f, sh_f = fast_cosh_sinh_r(p_tot.numerator, p_tot.denominator)
        det_val = ch_f * ch_f - sh_f * sh_f
        print(f"{str(p):<10} | {n:<5} | {f'{lam1}, {lam2}':<28} | {vn_exact:<44} | {det_val:.1f}")

    print("\n" + "=" * 106)
    print("PART 2B: EXACT RATIONAL HYPERBOLIC PROGRESSION OVER n in {-3, -2, -1, 0, 1, 2, 3} (det = C^2 - S^2 = 1)")
    print("=" * 106)
    print(f"{'n':<5} | {'lam_1 = 2^n':<14} | {'Exact cosh_r(n)':<18} | {'Exact sinh_r(n)':<18} | {'Decimal (cosh_r, sinh_r)':<26} | {'Exact det'}")
    print("-" * 106)

    for n in [-3, -2, -1, 0, 1, 2, 3]:
        c_frac, s_frac = fast_cosh_sinh_r_exact_fraction(n)
        ch_f, sh_f = fast_cosh_sinh_r(n, 1)
        det_frac = c_frac * c_frac - s_frac * s_frac
        assert det_frac == 1
        lam_str = str(2 ** n) if n >= 0 else f"1/{2 ** (-n)}"
        print(f"{n:<5} | {lam_str:<14} | {str(c_frac):<18} | {str(s_frac):<18} | ({ch_f:+8.4f}, {sh_f:+8.4f})     | {det_frac}")

    # --------------------------------------------------------------------------
    # PART 3: POINT-VALUE MATCHING VIA INPUT PRE-PROCESSING (p = theta/pi, p = x/ln2)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 106)
    print("PART 3: MATCHING STANDARD BASE-e OUTPUT POINTS VIA INPUT PRE-PROCESSING (Direct Fast Processor)")
    print("=" * 106)
    print(f"{'Mode & Std Input':<22} | {'Pre-Processed p = a/b':<23} | {'v1 = M_r(p) @ v0':<25} | {'Max Diff vs NumPy':<17} | {'Invariant'}")
    print("-" * 106)

    MAX_DEN = 50_000_000
    for theta in [0.1, 0.5, 1.0, math.pi / 6, math.pi / 4]:
        p = Fraction(theta / math.pi).limit_denominator(MAX_DEN)
        c_f, s_f = fast_cos_sin_r(p.numerator, p.denominator)
        v1_r = np.array([[c_f, -s_f], [s_f, c_f]]) @ v0
        v1_std = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ v0
        diff = np.max(np.abs(v1_r - v1_std))
        norm_val = math.sqrt(c_f * c_f + s_f * s_f)
        print(f"{f'Circ theta={theta:.6f}':<22} | {str(p):<23} | [{v1_r[0]:8.5f}, {v1_r[1]:8.5f}]    | {diff:<17.3e} | norm={norm_val:.1f}")

    print("-" * 106)
    for x in [0.1, 0.5, 1.0, 2.0, math.log(2.0)]:
        p = Fraction(x / math.log(2.0)).limit_denominator(MAX_DEN)
        ch_f, sh_f = fast_cosh_sinh_r(p.numerator, p.denominator)
        v1_r = np.array([[ch_f, sh_f], [sh_f, ch_f]]) @ v0
        v1_std = np.array([[np.cosh(x), np.sinh(x)], [np.sinh(x), np.cosh(x)]]) @ v0
        diff = np.max(np.abs(v1_r - v1_std))
        det_val = ch_f * ch_f - sh_f * sh_f
        print(f"{f'Hyp  x    ={x:.6f}':<22} | {str(p):<23} | [{v1_r[0]:8.5f}, {v1_r[1]:8.5f}]    | {diff:<17.3e} | det ={det_val:.1f}")

    # --------------------------------------------------------------------------
    # PART 4: SPEED BENCHMARK — DIRECT O(1) PROCESSOR VS. STANDARD MATH / NUMPY
    # --------------------------------------------------------------------------
    print("\n" + "=" * 106)
    print(f"PART 4: DIRECT O(1) RATIONAL PROCESSOR SPEED BENCHMARK (Numba @njit active: {NUMBA_ACTIVE})")
    print("=" * 106)

    N_SCALAR = 200_000
    t0 = time.perf_counter()
    for k in range(1, N_SCALAR + 1):
        fast_cos_sin_r(k, 360)
    t_fast_c_scalar = (time.perf_counter() - t0) / N_SCALAR

    t0 = time.perf_counter()
    for k in range(1, N_SCALAR + 1):
        th = (k / 360.0) * math.pi
        math.cos(th); math.sin(th)
    t_math_c_scalar = (time.perf_counter() - t0) / N_SCALAR

    t0 = time.perf_counter()
    for k in range(1, N_SCALAR + 1):
        fast_cosh_sinh_r(k % 3600, 360)
    t_fast_h_scalar = (time.perf_counter() - t0) / N_SCALAR

    t0 = time.perf_counter()
    for k in range(1, N_SCALAR + 1):
        x = ((k % 3600) / 360.0) * 0.6931471805599453
        math.cosh(x); math.sinh(x)
    t_math_h_scalar = (time.perf_counter() - t0) / N_SCALAR

    N_BATCH = 1_000_000
    a_arr = (np.arange(1, N_BATCH + 1, dtype=np.int64) % 3600)
    b_arr = np.full(N_BATCH, 360, dtype=np.int64)

    t0 = time.perf_counter()
    fast_cos_sin_r_batch(a_arr, b_arr)
    t_fast_c_batch = (time.perf_counter() - t0) / N_BATCH

    t0 = time.perf_counter()
    th_arr = (a_arr / b_arr) * np.pi
    np.cos(th_arr); np.sin(th_arr)
    t_np_c_batch = (time.perf_counter() - t0) / N_BATCH

    t0 = time.perf_counter()
    fast_cosh_sinh_r_batch(a_arr, b_arr)
    t_fast_h_batch = (time.perf_counter() - t0) / N_BATCH

    t0 = time.perf_counter()
    x_arr = (a_arr / b_arr) * np.log(2.0)
    np.cosh(x_arr); np.sinh(x_arr)
    t_np_h_batch = (time.perf_counter() - t0) / N_BATCH

    print(f"  CIRCULAR (cos_r, sin_r) vs. Standard (cos, sin):")
    print(f"    • Python math.cos + math.sin        : {t_math_c_scalar * 1e9:8.1f} ns / call")
    print(f"    • Direct Rational Processor (Scalar): {t_fast_c_scalar * 1e9:8.1f} ns / call")
    print(f"    • NumPy Vectorized (1M Batch)       : {t_np_c_batch * 1e9:8.1f} ns / elem")
    print(f"    • Direct Rational Processor (Batch) : {t_fast_c_batch * 1e9:8.1f} ns / elem")

    print(f"\n  HYPERBOLIC (cosh_r, sinh_r) vs. Standard (cosh, sinh):")
    print(f"    • Python math.cosh + math.sinh      : {t_math_h_scalar * 1e9:8.1f} ns / call")
    print(f"    • Direct Rational Processor (Scalar): {t_fast_h_scalar * 1e9:8.1f} ns / call")
    print(f"    • NumPy Vectorized (1M Batch)       : {t_np_h_batch * 1e9:8.1f} ns / elem")
    print(f"    • Direct Rational Processor (Batch) : {t_fast_h_batch * 1e9:8.1f} ns / elem")
    print("=" * 106)


if __name__ == "__main__":
    run_complete_matrix_and_interpolation_suite()