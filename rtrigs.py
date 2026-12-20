# ==============================================================================
# rtrigs (v1.1) — COMPLETE RATIONAL TRIGONOMETRY & HYPERBOLIC SUITE
#
# Class name: rtrigs
# Covers all 16 Circular (Base -1) and Hyperbolic (Base 2) Functions:
#   • Circular Forward  : rtrigs.cos_r, sin_r, cos_sin_r, tan_r, R_matrix
#   • Circular Inverse  : rtrigs.arccos_r, arcsin_r, arctan_r, atan2_r (100% pi-free!)
#   • Hyperbolic Forward: rtrigs.cosh_r, sinh_r, cosh_sinh_r, tanh_r, H_matrix
#   • Hyperbolic Inverse: rtrigs.arccosh_r, arcsinh_r, arctanh_r (100% e-free!)
#   • Exact Rational API: rtrigs.exact_hyperbolic_int(n), exact_arctanh_fraction(T)
#   • Vectorized Batch  : @njit 1M-element batch processors for all functions
# ==============================================================================

import math
import time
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
# 1. PI-FREE & E-FREE ALGEBRAIC DYADIC TABLES (COMPUTED ONCE AT MODULE LOAD)
# ==============================================================================

def _build_pi_free_dyadic_tables(N_coarse=4096):
    """
    Constructs a 100% pi-free, e-free algebraic table of (-1)^(k / (4 * N_coarse))
    for the first octant p in [0, 1/4] via pure half-angle square-root subdivision:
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
_INV_SCALE_4N = 1.0 / _SCALE_4N
_INV_ALG_RATE = 1.0 / _ALG_RATE
_SQRT_HALF = 0.5 ** 0.5
_SQRT_3_4 = 0.75 ** 0.5


# ==============================================================================
# 2. CORE @njit KERNELS — FORWARD & INVERSE ("ARC") FUNCTIONS
# ==============================================================================

@njit(fastmath=True)
def _kernel_cos_sin_r_rat(a: int, b: int) -> tuple[float, float]:
    """O(1) circular cos_r(a/b), sin_r(a/b) on base (-1) to full 16-digit float64 precision."""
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
    df2 = df * df

    ec = _E_COARSE[idx]
    oc = _O_COARSE[idx]
    # 4th-order algebraic chord step (error < 1e-24, well below float64 1e-16)
    e_df = 1.0 - 0.5 * df2 * (1.0 - df2 * (1.0 / 12.0))
    o_df = df * (1.0 - df2 * (1.0 / 6.0))
    E_cur = ec * e_df - oc * o_df
    O_cur = ec * o_df + oc * e_df

    if swap_cs:
        E_cur, O_cur = O_cur, E_cur

    return sign_re * E_cur, sign_im * O_cur


@njit(fastmath=True)
def _kernel_cos_sin_r_flt(p: float) -> tuple[float, float]:
    """O(1) circular cos_r(p), sin_r(p) for float/continuous p."""
    p_mod = ((p + 1.0) % 2.0) - 1.0
    if p_mod == 0.0:
        return 1.0, 0.0
    if p_mod == -1.0 or p_mod == 1.0:
        return -1.0, 0.0

    sign_im = 1.0 if p_mod > 0.0 else -1.0
    f = abs(p_mod)

    sign_re = 1.0
    if f > 0.5:
        f = 1.0 - f
        sign_re = -1.0

    if f == 0.5:
        return 0.0, sign_im
    if f == 0.25:
        return sign_re * _SQRT_HALF, sign_im * _SQRT_HALF

    swap_cs = False
    if f > 0.25:
        f = 0.5 - f
        swap_cs = True

    scaled = f * _SCALE_4N
    idx = int(scaled + 0.5)
    df = (scaled - float(idx)) * _ALG_RATE
    df2 = df * df

    ec = _E_COARSE[idx]
    oc = _O_COARSE[idx]
    e_df = 1.0 - 0.5 * df2 * (1.0 - df2 * (1.0 / 12.0))
    o_df = df * (1.0 - df2 * (1.0 / 6.0))
    E_cur = ec * e_df - oc * o_df
    O_cur = ec * o_df + oc * e_df

    if swap_cs:
        E_cur, O_cur = O_cur, E_cur

    return sign_re * E_cur, sign_im * O_cur


@njit(fastmath=True)
def _kernel_tan_r_rat(a: int, b: int) -> float:
    """O(1) circular tan_r(a/b) = sin_r(a/b) / cos_r(a/b)."""
    c, s = _kernel_cos_sin_r_rat(a, b)
    return s / c


@njit(fastmath=True)
def _kernel_atan2_r(y: float, x: float) -> float:
    """
    100% Pi-Free O(1) Inverse Circular Engine: atan2_r(y, x) -> p in [-1, 1].
    Finds rational half-turn exponent p such that (-1)^p = (x + i*y) / norm
    using octant folding + 12-step binary LUT search + algebraic un-rotation.
    """
    if y == 0.0:
        return 0.0 if x >= 0.0 else 1.0
    if x == 0.0:
        return 0.5 if y > 0.0 else -0.5

    sign_y = 1.0 if y > 0.0 else -1.0
    ax = abs(x)
    ay = abs(y)

    # Fold into first octant: 0 <= s <= c
    swap_xy = False
    if ay > ax:
        ax, ay = ay, ax
        swap_xy = True

    # Normalize to unit circle: norm = sqrt(ax^2 + ay^2)
    inv_norm = 1.0 / math.sqrt(ax * ax + ay * ay)
    c = ax * inv_norm
    s = ay * inv_norm

    # Exact special-ratio short-circuits (p = 1/4, 1/6)
    if abs(s - _SQRT_HALF) < 1e-15:
        p_oct = 0.25
    elif abs(s - 0.5) < 1e-15:
        p_oct = 1.0 / 6.0
    else:
        # 12-step binary search in monotonic _O_COARSE[0..4096]
        lo = 0
        hi = 4096
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if _O_COARSE[mid] <= s:
                lo = mid
            else:
                hi = mid
        idx = lo if (s - _O_COARSE[lo]) <= (_O_COARSE[hi] - s) else hi
        ec = _E_COARSE[idx]
        oc = _O_COARSE[idx]

        # Un-rotate (c + i*s) by (ec - i*oc) -> residual angle in [-1/32768, +1/32768]
        s_rem = s * ec - c * oc
        s_rem2 = s_rem * s_rem
        # 5th-order algebraic chord inversion on tiny residual (error < 1e-24)
        df = s_rem * (1.0 + s_rem2 * ((1.0 / 6.0) + s_rem2 * (3.0 / 40.0)))
        p_oct = (float(idx) + df * _INV_ALG_RATE) * _INV_SCALE_4N

    p_quad = (0.5 - p_oct) if swap_xy else p_oct
    p_half = (1.0 - p_quad) if x < 0.0 else p_quad
    return sign_y * p_half


@njit(fastmath=True)
def _kernel_arccos_r(c: float) -> float:
    """100% Pi-Free arccos_r(c) -> p in [0, 1] such that cos_r(p) = c."""
    if c >= 1.0:
        return 0.0
    if c <= -1.0:
        return 1.0
    s = math.sqrt(1.0 - c * c)
    return _kernel_atan2_r(s, c)


@njit(fastmath=True)
def _kernel_arcsin_r(s: float) -> float:
    """100% Pi-Free arcsin_r(s) -> p in [-1/2, 1/2] such that sin_r(p) = s."""
    if s >= 1.0:
        return 0.5
    if s <= -1.0:
        return -0.5
    c = math.sqrt(1.0 - s * s)
    return _kernel_atan2_r(s, c)


@njit(fastmath=True)
def _kernel_arctan_r(t: float) -> float:
    """100% Pi-Free arctan_r(t) -> p in (-1/2, 1/2) such that tan_r(p) = t."""
    return _kernel_atan2_r(t, 1.0)


@njit(fastmath=True)
def _kernel_cosh_sinh_r_rat(a: int, b: int) -> tuple[float, float]:
    """O(1) hyperbolic cosh_r(a/b), sinh_r(a/b) on base 2."""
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


@njit(fastmath=True)
def _kernel_tanh_r_rat(a: int, b: int) -> float:
    """O(1) hyperbolic tanh_r(a/b) = (2^(2p) - 1) / (2^(2p) + 1)."""
    if a == 0:
        return 0.0
    if b == 1 and -29 <= a <= 29:
        n = abs(a)
        two_2n = 1 << (2 * n)
        res = float(two_2n - 1) / float(two_2n + 1)
        return res if a > 0 else -res
    two_2p = 2.0 ** (2.0 * float(a) / float(b))
    return (two_2p - 1.0) / (two_2p + 1.0)


@njit(fastmath=True)
def _kernel_arccosh_r(ch: float) -> float:
    """100% e-Free arccosh_r(C) = log2(C + sqrt(C^2 - 1))."""
    if ch <= 1.0:
        return 0.0
    return math.log2(ch + math.sqrt(ch * ch - 1.0))


@njit(fastmath=True)
def _kernel_arcsinh_r(sh: float) -> float:
    """100% e-Free arcsinh_r(S) = sign(S) * log2(|S| + sqrt(S^2 + 1))."""
    if sh == 0.0:
        return 0.0
    a = abs(sh)
    res = math.log2(a + math.sqrt(a * a + 1.0))
    return res if sh > 0.0 else -res


@njit(fastmath=True)
def _kernel_arctanh_r(th: float) -> float:
    """100% e-Free arctanh_r(T) = 0.5 * log2((1 + T) / (1 - T))."""
    if th == 0.0:
        return 0.0
    return 0.5 * math.log2((1.0 + th) / (1.0 - th))


# ==============================================================================
# 3. VECTORIZED BATCH @njit KERNELS (1M+ ELEMENTS)
# ==============================================================================

@njit(fastmath=True)
def _batch_cos_sin_tan_r(a_arr: np.ndarray, b_arr: np.ndarray):
    n = a_arr.shape[0]
    c_out = np.empty(n, dtype=np.float64)
    s_out = np.empty(n, dtype=np.float64)
    t_out = np.empty(n, dtype=np.float64)
    for i in range(n):
        c, s = _kernel_cos_sin_r_rat(a_arr[i], b_arr[i])
        c_out[i] = c
        s_out[i] = s
        t_out[i] = s / c
    return c_out, s_out, t_out


@njit(fastmath=True)
def _batch_cosh_sinh_tanh_r(a_arr: np.ndarray, b_arr: np.ndarray):
    n = a_arr.shape[0]
    ch_out = np.empty(n, dtype=np.float64)
    sh_out = np.empty(n, dtype=np.float64)
    th_out = np.empty(n, dtype=np.float64)
    for i in range(n):
        ch, sh = _kernel_cosh_sinh_r_rat(a_arr[i], b_arr[i])
        ch_out[i] = ch
        sh_out[i] = sh
        th_out[i] = sh / ch
    return ch_out, sh_out, th_out


@njit(fastmath=True)
def _batch_arctan_r(t_arr: np.ndarray):
    n = t_arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _kernel_atan2_r(t_arr[i], 1.0)
    return out


@njit(fastmath=True)
def _batch_arctanh_r(th_arr: np.ndarray):
    n = th_arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _kernel_arctanh_r(th_arr[i])
    return out


# ==============================================================================
# 4. UNIFIED CLASS: rtrigs
# ==============================================================================

class rtrigs:
    """
    Complete Rational Trigonometry & Hyperbolic Suite (Base -1 and Base 2).
    Accepts Fraction(a, b), tuple (a, b), int, or float for all inputs.
    """

    @staticmethod
    def _parse_p(p) -> tuple[int, int, bool]:
        """Parses p into (a, b, is_rational)."""
        if isinstance(p, tuple) and len(p) == 2:
            return int(p[0]), int(p[1]), True
        if isinstance(p, Fraction):
            return int(p.numerator), int(p.denominator), True
        if isinstance(p, (int, np.integer)):
            return int(p), 1, True
        return 0, 1, False

    # --- Circular Forward Functions (Base -1, Preserves norm = 1) ---

    @classmethod
    def cos_sin_r(cls, p) -> tuple[float, float]:
        a, b, is_rat = cls._parse_p(p)
        if is_rat:
            return _kernel_cos_sin_r_rat(a, b)
        return _kernel_cos_sin_r_flt(float(p))

    @classmethod
    def cos_r(cls, p) -> float:
        return cls.cos_sin_r(p)[0]

    @classmethod
    def sin_r(cls, p) -> float:
        return cls.cos_sin_r(p)[1]

    @classmethod
    def tan_r(cls, p) -> float:
        c, s = cls.cos_sin_r(p)
        return s / c

    @classmethod
    def R_matrix(cls, p) -> np.ndarray:
        """Returns 2x2 rotation matrix R_r(p) with norm = 1 and det = 1."""
        c, s = cls.cos_sin_r(p)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    # --- Circular Inverse ("Arc") Functions (Returns p in half-turns, Pi-Free!) ---

    @staticmethod
    def arccos_r(c: float) -> float:
        return _kernel_arccos_r(float(c))

    @staticmethod
    def arcsin_r(s: float) -> float:
        return _kernel_arcsin_r(float(s))

    @staticmethod
    def arctan_r(t: float) -> float:
        return _kernel_arctan_r(float(t))

    @staticmethod
    def atan2_r(y: float, x: float) -> float:
        return _kernel_atan2_r(float(y), float(x))

    # --- Hyperbolic Forward Functions (Base 2, Preserves det = 1) ---

    @classmethod
    def cosh_sinh_r(cls, p) -> tuple[float, float]:
        a, b, is_rat = cls._parse_p(p)
        if is_rat:
            return _kernel_cosh_sinh_r_rat(a, b)
        lam1 = 2.0 ** float(p)
        lam2 = 1.0 / lam1
        return 0.5 * (lam1 + lam2), 0.5 * (lam1 - lam2)

    @classmethod
    def cosh_r(cls, p) -> float:
        return cls.cosh_sinh_r(p)[0]

    @classmethod
    def sinh_r(cls, p) -> float:
        return cls.cosh_sinh_r(p)[1]

    @classmethod
    def tanh_r(cls, p) -> float:
        a, b, is_rat = cls._parse_p(p)
        if is_rat:
            return _kernel_tanh_r_rat(a, b)
        two_2p = 2.0 ** (2.0 * float(p))
        return (two_2p - 1.0) / (two_2p + 1.0)

    @classmethod
    def H_matrix(cls, p) -> np.ndarray:
        """Returns 2x2 hyperbolic matrix H_r(p) with rhombus area det = 1."""
        ch, sh = cls.cosh_sinh_r(p)
        return np.array([[ch, sh], [sh, ch]], dtype=np.float64)

    # --- Hyperbolic Inverse ("Arc") Functions (Returns base-2 exponent p, e-Free!) ---

    @staticmethod
    def arccosh_r(ch: float) -> float:
        return _kernel_arccosh_r(float(ch))

    @staticmethod
    def arcsinh_r(sh: float) -> float:
        return _kernel_arcsinh_r(float(sh))

    @staticmethod
    def arctanh_r(th: float) -> float:
        return _kernel_arctanh_r(float(th))

    # --- 100% Exact Rational / Fraction Methods (Zero Floats!) ---

    @staticmethod
    def exact_hyperbolic_int(n: int) -> dict:
        """
        Returns exact Python Fractions for cosh_r(n), sinh_r(n), tanh_r(n)
        for any integer n via pure bit-shifts:
          cosh_r(n) = (2^(2|n|) + 1) / 2^(|n|+1)
          sinh_r(n) = sign(n) * (2^(2|n|) - 1) / 2^(|n|+1)
          tanh_r(n) = sign(n) * (2^(2|n|) - 1) / (2^(2|n|) + 1)
        """
        if n == 0:
            return {
                "n": 0,
                "cosh_r": Fraction(1, 1),
                "sinh_r": Fraction(0, 1),
                "tanh_r": Fraction(0, 1),
                "det": Fraction(1, 1),
            }
        k = abs(n)
        two_2k = 1 << (2 * k)
        den = 1 << (k + 1)
        sgn = 1 if n > 0 else -1
        ch = Fraction(two_2k + 1, den)
        sh = Fraction(sgn * (two_2k - 1), den)
        th = Fraction(sgn * (two_2k - 1), two_2k + 1)
        return {"n": n, "cosh_r": ch, "sinh_r": sh, "tanh_r": th, "det": ch * ch - sh * sh}

    @staticmethod
    def exact_arctanh_fraction(th_frac: Fraction) -> Fraction | None:
        """
        If (1 + T)/(1 - T) = 2^(2p) is a rational power of 2, returns the
        100% exact Fraction p = a/b with zero floating-point arithmetic!
        """
        T = Fraction(th_frac)
        if T == 0:
            return Fraction(0, 1)
        ratio = (1 + T) / (1 - T)
        if ratio <= 0:
            return None
        num, den = ratio.numerator, ratio.denominator
        if (num & (num - 1)) == 0 and (den & (den - 1)) == 0:
            k_num = num.bit_length() - 1
            k_den = den.bit_length() - 1
            return Fraction(k_num - k_den, 2)
        return None

    # --- Vectorized Batch Methods ---
    cos_sin_tan_batch = staticmethod(_batch_cos_sin_tan_r)
    cosh_sinh_tanh_batch = staticmethod(_batch_cosh_sinh_tanh_r)
    arctan_batch = staticmethod(_batch_arctan_r)
    arctanh_batch = staticmethod(_batch_arctanh_r)


# ==============================================================================
# 5. VERIFICATION & BENCHMARK OF rtrigs
# ==============================================================================

def run_rtrigs_demo():
    # Warm up @njit kernels
    _ = rtrigs.cos_sin_r((1, 3)); _ = rtrigs.tan_r((1, 4)); _ = rtrigs.atan2_r(1.0, 1.0)
    _ = rtrigs.arccos_r(0.5); _ = rtrigs.arcsin_r(0.5); _ = rtrigs.arctan_r(1.0)
    _ = rtrigs.cosh_sinh_r((1, 2)); _ = rtrigs.tanh_r((1, 1))
    _ = rtrigs.arccosh_r(1.25); _ = rtrigs.arcsinh_r(0.75); _ = rtrigs.arctanh_r(0.6)
    dummy_a = np.array([1, 2], dtype=np.int64)
    dummy_b = np.array([3, 5], dtype=np.int64)
    dummy_f = np.array([0.2, 0.5], dtype=np.float64)
    _ = rtrigs.cos_sin_tan_batch(dummy_a, dummy_b)
    _ = rtrigs.cosh_sinh_tanh_batch(dummy_a, dummy_b)
    _ = rtrigs.arctan_batch(dummy_f)
    _ = rtrigs.arctanh_batch(dummy_f)

    print("=" * 108)
    print(f"rtrigs v1.1 — COMPLETE FORWARD & ARC VERIFICATION SUITE (Numba @njit: {NUMBA_ACTIVE})")
    print("=" * 108)

    # 1. Circular Forward & Inverse Round-Trip: p -> (cos_r, sin_r, tan_r) -> (arccos_r, arcsin_r, arctan_r)
    print("\n[1] CIRCULAR FORWARD & INVERSE ('ARC') ROUND-TRIP (Base -1, 100% Pi-Free):")
    print("-" * 108)
    print(f"{'Input p':<10} | {'cos_r(p)':<11} | {'sin_r(p)':<11} | {'tan_r(p)':<11} || {'arccos_r':<11} | {'arcsin_r':<11} | {'arctan_r':<11} | {'Max Round-Trip Err'}")
    print("-" * 108)

    for a, b in [(0, 1), (1, 6), (1, 4), (11, 36), (1, 3), (3, 7), (-1, 6), (-3, 8)]:
        p_true = a / b
        c, s = rtrigs.cos_sin_r((a, b))
        t = rtrigs.tan_r((a, b))
        p_ac = rtrigs.arccos_r(c) if p_true >= 0 else -rtrigs.arccos_r(c)
        p_as = rtrigs.arcsin_r(s)
        p_at = rtrigs.arctan_r(t)
        p_at2 = rtrigs.atan2_r(s, c)
        err = max(abs(p_ac - p_true), abs(p_as - p_true), abs(p_at - p_true), abs(p_at2 - p_true))
        assert err < 1e-15, f"Failed for {a}/{b}: err={err}"
        print(f"{f'{a}/{b}':<10} | {c:+11.6f} | {s:+11.6f} | {t:+11.6f} || {p_ac:+11.6f} | {p_as:+11.6f} | {p_at:+11.6f} | {err:.3e}")

    # 2. Hyperbolic Exact Integer & Inverse Round-Trip: n -> (cosh_r, sinh_r, tanh_r) -> (arccosh_r, arcsinh_r, arctanh_r)
    print("\n[2] HYPERBOLIC FORWARD, EXACT tanh_r, & INVERSE ('ARC') ROUND-TRIP (Base 2, 100% e-Free):")
    print("-" * 108)
    print(f"{'Input p':<10} | {'Exact cosh_r':<13} | {'Exact sinh_r':<13} | {'Exact tanh_r':<13} || {'arccosh_r':<10} | {'arcsinh_r':<10} | {'arctanh_r':<10} | {'Round-Trip Err'}")
    print("-" * 108)

    for n in [-3, -2, -1, 0, 1, 2, 3]:
        ex = rtrigs.exact_hyperbolic_int(n)
        ch, sh = rtrigs.cosh_sinh_r(n)
        th = rtrigs.tanh_r(n)
        p_ach = rtrigs.arccosh_r(ch) if n >= 0 else -rtrigs.arccosh_r(ch)
        p_ash = rtrigs.arcsinh_r(sh)
        p_ath = rtrigs.arctanh_r(th)
        exact_p = rtrigs.exact_arctanh_fraction(ex["tanh_r"])
        err = max(abs(p_ach - n), abs(p_ash - n), abs(p_ath - n))
        assert err < 1e-15 and exact_p == n
        print(
            f"{n:<10} | {str(ex['cosh_r']):<13} | {str(ex['sinh_r']):<13} | {str(ex['tanh_r']):<13} || "
            f"{p_ach:+10.6f} | {p_ash:+10.6f} | {p_ath:+10.6f} | {err:.3e} (Exact p={exact_p})"
        )

    # 3. Batch Speed Benchmark (Forward + Arc Functions vs. NumPy)
    print("\n[3] 1,000,000-ELEMENT BATCH SPEED BENCHMARK (rtrigs vs. NumPy):")
    print("-" * 108)
    N = 1_000_000
    a_arr = (np.arange(1, N + 1, dtype=np.int64) % 700) - 350
    b_arr = np.full(N, 1000, dtype=np.int64)

    t0 = time.perf_counter()
    c_arr, s_arr, t_arr = rtrigs.cos_sin_tan_batch(a_arr, b_arr)
    t_rt_circ = (time.perf_counter() - t0) / N

    t0 = time.perf_counter()
    th_np = (a_arr / b_arr) * np.pi
    np.cos(th_np); np.sin(th_np); np.tan(th_np)
    t_np_circ = (time.perf_counter() - t0) / N

    t0 = time.perf_counter()
    ch_arr, sh_arr, th_arr = rtrigs.cosh_sinh_tanh_batch(a_arr, b_arr)
    t_rt_hyp = (time.perf_counter() - t0) / N

    t0 = time.perf_counter()
    x_np = (a_arr / b_arr) * np.log(2.0)
    np.cosh(x_np); np.sinh(x_np); np.tanh(x_np)
    t_np_hyp = (time.perf_counter() - t0) / N

    t0 = time.perf_counter()
    rtrigs.arctan_batch(t_arr)
    t_rt_atan = (time.perf_counter() - t0) / N

    t0 = time.perf_counter()
    np.arctan(t_arr) / np.pi
    t_np_atan = (time.perf_counter() - t0) / N

    t0 = time.perf_counter()
    rtrigs.arctanh_batch(th_arr)
    t_rt_atanh = (time.perf_counter() - t0) / N

    t0 = time.perf_counter()
    np.arctanh(th_arr) / np.log(2.0)
    t_np_atanh = (time.perf_counter() - t0) / N

    print(f"  • Circular (cos + sin + tan)     : rtrigs = {t_rt_circ * 1e9:6.1f} ns/elem  vs  NumPy = {t_np_circ * 1e9:6.1f} ns/elem")
    print(f"  • Hyperbolic (cosh + sinh + tanh): rtrigs = {t_rt_hyp * 1e9:6.1f} ns/elem  vs  NumPy = {t_np_hyp * 1e9:6.1f} ns/elem")
    print(f"  • Inverse Circular (arctan_r)    : rtrigs = {t_rt_atan * 1e9:6.1f} ns/elem  vs  NumPy = {t_np_atan * 1e9:6.1f} ns/elem")
    print(f"  • Inverse Hyperbolic (arctanh_r) : rtrigs = {t_rt_atanh * 1e9:6.1f} ns/elem  vs  NumPy = {t_np_atanh * 1e9:6.1f} ns/elem")
    print("=" * 108)


if __name__ == "__main__":
    run_rtrigs_demo()
