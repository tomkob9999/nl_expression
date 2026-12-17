import math
import time
from decimal import Decimal, getcontext
import mpmath


def nl_int(n: int) -> NLExpression:
    """Expose prime factors of integer n > 1 so NLExpression cancels inverses horizontally."""
    if n <= 1:
        return NLExpression(n)
    factors, d, temp = [], 2, n
    while d * d <= temp:
        exp = 0
        while temp % d == 0:
            exp += 1
            temp //= d
        if exp > 0:
            factors.append(f"({d}^{exp})" if exp > 1 else f"{d}")
        d += 1
    if temp > 1:
        factors.append(f"{temp}")
    return NLExpression(" * ".join(factors))


# =============================================================================
# PART 1: Curved Geometry in NLExpression (Using Turn Circumference C and r)
# =============================================================================
def nl_curved_geometry_suite(C_val: int, r_val: int, h_val: int, b_val: int, c_val: int, C_a_val: int, C_major: int):
    """
    Build and reduce exact NL Algebra expressions for curved 2D and 3D shapes
    in terms of circumference C (or C_a, C_major) and straight dimensions (r, h, b, c).
    """
    C   = nl_int(C_val)
    r   = nl_int(r_val)
    h   = nl_int(h_val)
    b   = nl_int(b_val)
    c   = nl_int(c_val)
    C_a = nl_int(C_a_val)
    C_R = nl_int(C_major)

    inv2 = NLExpression(2) ** NLExpression(-1)
    inv3 = NLExpression(3) ** NLExpression(-1)
    turn_45_360 = nl_int(45) * (nl_int(360) ** NLExpression(-1))

    return [
        ("Circle Area (2^-1*C*r)",             (inv2 * C * r).reduce()),
        ("Sector Area 45/360 (2^-1*C*r*k/M)",  (inv2 * C * r * turn_45_360).reduce()),
        ("Sector Arc  45/360 (C*k*M^-1)",      (C * turn_45_360).reduce()),
        ("Cylinder Vol (2^-1*C*r*h)",          (inv2 * C * r * h).reduce()),
        ("Cone Volume  (2^-1*3^-1*C*r*h)",     (inv2 * inv3 * C * r * h).reduce()),
        ("Sphere Area  (2*C*r)",               (NLExpression(2) * C * r).reduce()),
        ("Sphere Vol   (2*3^-1*C*r^2)",        (NLExpression(2) * inv3 * C * (r ** NLExpression(2))).reduce()),
        ("Ellipsoid Vol(2*3^-1*C_a*b*c)",      (NLExpression(2) * inv3 * C_a * b * c).reduce()),
        ("Torus Area   (C_R*C_r)",             (C_R * C).reduce()),
        ("Torus Volume (2^-1*C_R*C_r*r)",      (inv2 * C_R * C * r).reduce()),
    ]


# =============================================================================
# PART 2: Exact Finite-M Inscribed Polygon Geometry From Straight Radius r Alone
# =============================================================================
def nl_exact_inscribed_polygon(M: int, r_val: int):
    """
    Exact Area and Semi-Perimeter of an inscribed regular M-gon of radius r
    built purely from (-1)^(2^(-1)), M, and r via Vertical & Horizontal Reduction.
    """
    u_root = NLExpression("(-1)^(2^(-1))")
    i_inv  = u_root ** NLExpression(-1)
    M_expr = NLExpression(M)
    r_expr = NLExpression(r_val)

    fwd_a = (u_root ** (NLExpression(4) * (M_expr ** NLExpression(-1)))).reduce()
    inv_a = (fwd_a ** NLExpression(-1)).reduce()
    area_expr = (
        M_expr * (NLExpression(4) ** NLExpression(-1)) * (r_expr ** NLExpression(2))
        * i_inv * (fwd_a - inv_a)
    ).reduce()

    fwd_p = (u_root ** (NLExpression(2) * (M_expr ** NLExpression(-1)))).reduce()
    inv_p = (fwd_p ** NLExpression(-1)).reduce()
    semi_expr = (
        M_expr * (NLExpression(2) ** NLExpression(-1)) * r_expr
        * i_inv * (fwd_p - inv_p)
    ).reduce()

    return fwd_a, area_expr, semi_expr


# =============================================================================
# PART 3: 1,000-Digit Computation of Unit Circle Area (pi) via Pure 2^(-1) Halving
#         Starting from M = 4: (-1)^(2/4) = (-1)^(2^(-1)) = 0 + 1i  (Area_4 = 2)
# =============================================================================
def compute_nl_unit_circle_area_digits(num_digits: int = 1000):
    """
    Evaluate the NL Algebra M-gon unit-circle area formula for M = 2^(k+2)
    using ONLY Decimal 2^(-1) powers (.sqrt()) and multiplication/inversion.
    """
    guard = 40
    getcontext().prec = num_digits + guard

    half = Decimal(1) / Decimal(2)
    one  = Decimal(1)

    A_re   = Decimal(0)
    area_M = Decimal(2)

    num_halvings = int(num_digits * 1.68) + 20
    for _ in range(num_halvings):
        A_re   = (half * (one + A_re)).sqrt()
        area_M = area_M / A_re

    getcontext().prec = num_digits + 5
    return +area_M, num_halvings


def run_pi_free_geometry_benchmark():
    total_checks = 0

    # -------------------------------------------------------------------------
    # PART 1A: Symbolic / Rational Input Verification in NLExpression
    # -------------------------------------------------------------------------
    C_v, r_v, h_v, b_v, c_v, Ca_v, CR_v = 24, 3, 5, 5, 7, 24, 40
    expected_rational_vals = [
        0.5 * C_v * r_v,                        # 36.0
        0.5 * C_v * r_v * (45.0 / 360.0),       # 4.5
        C_v * (45.0 / 360.0),                   # 3.0
        0.5 * C_v * r_v * h_v,                  # 180.0
        (1.0 / 6.0) * C_v * r_v * h_v,          # 60.0
        2.0 * C_v * r_v,                        # 144.0
        (2.0 / 3.0) * C_v * (r_v ** 2),         # 144.0
        (2.0 / 3.0) * Ca_v * b_v * c_v,         # 560.0
        CR_v * C_v,                             # 960.0
        0.5 * CR_v * C_v * r_v,                 # 1440.0
    ]

    print("=" * 124)
    print("PART 1A: RATIONAL INPUT REDUCTION IN NLExpression (C = 24, r = 3, h = 5, b = 5, c = 7, C_a = 24, C_R = 40)")
    print("=" * 124)
    hdr1a = f"{'Geometric Quantity':<36} | {'Reduced .nl_fixed_point':>36} | {'Reduced .common':>28} | {'NL Value':>10}"
    print(hdr1a)
    print("-" * len(hdr1a))

    suite = nl_curved_geometry_suite(C_v, r_v, h_v, b_v, c_v, Ca_v, CR_v)
    for (label, expr), exp_val in zip(suite, expected_rational_vals):
        nl_val = complex(expr.eval_numeric()).real
        assert abs(nl_val - exp_val) < 1e-14
        total_checks += 1
        print(f"{label:<36} | {expr.nl_fixed_point:>36} | {expr.common:>28} | {nl_val:>10.4f}")

    # -------------------------------------------------------------------------
    # PART 1B: Euclidean Circle Cross-Check (C = 2*pi*r vs Traditional pi Formulas)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PART 1B: EUCLIDEAN CROSS-CHECK (r = 3, a = 4, b = 5, c = 7, R = 10; C = 2*pi*r vs TRADITIONAL pi FORMULAS)")
    print("=" * 124)
    r_real, h_real, a_real, b_real, c_real, R_real = 3.0, 5.0, 4.0, 5.0, 7.0, 10.0
    C_real  = 2.0 * math.pi * r_real
    Ca_real = 2.0 * math.pi * a_real
    CR_real = 2.0 * math.pi * R_real

    cross_checks = [
        ("Circle Area",         0.5 * C_real * r_real,                        math.pi * (r_real ** 2)),
        ("Sector Area (45/360)",0.5 * C_real * r_real * (45.0 / 360.0),       math.pi * (r_real ** 2) * (45.0 / 360.0)),
        ("Sector Arc  (45/360)",C_real * (45.0 / 360.0),                      2.0 * math.pi * r_real * (45.0 / 360.0)),
        ("Cylinder Volume",     0.5 * C_real * r_real * h_real,               math.pi * (r_real ** 2) * h_real),
        ("Cone Volume",         (1.0 / 6.0) * C_real * r_real * h_real,       (1.0 / 3.0) * math.pi * (r_real ** 2) * h_real),
        ("Sphere Surface Area", 2.0 * C_real * r_real,                        4.0 * math.pi * (r_real ** 2)),
        ("Sphere Volume",       (2.0 / 3.0) * C_real * (r_real ** 2),         (4.0 / 3.0) * math.pi * (r_real ** 3)),
        ("Ellipsoid Volume",    (2.0 / 3.0) * Ca_real * b_real * c_real,      (4.0 / 3.0) * math.pi * a_real * b_real * c_real),
        ("Torus Surface Area",  CR_real * C_real,                             4.0 * (math.pi ** 2) * R_real * r_real),
        ("Torus Volume",        0.5 * CR_real * C_real * r_real,              2.0 * (math.pi ** 2) * R_real * (r_real ** 2)),
    ]

    hdr1b = f"{'Geometric Quantity':<24} | {'C-Based Formula Value':>22} | {'Traditional pi Formula':>22} | {'Abs Diff':>12}"
    print(hdr1b)
    print("-" * len(hdr1b))
    for name, c_form_val, trad_pi_val in cross_checks:
        diff = abs(c_form_val - trad_pi_val)
        assert diff < 1e-12
        total_checks += 1
        print(f"{name:<24} | {c_form_val:>22.8f} | {trad_pi_val:>22.8f} | {diff:>12.2e}")

    # -------------------------------------------------------------------------
    # PART 2: Exact Finite-M Inscribed Polygons From Straight Radius r = 5 Alone
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PART 2: EXACT FINITE-M INSCRIBED POLYGONS FROM STRAIGHT RADIUS r = 5 ALONE (BASE -1 IN NLExpression)")
    print("=" * 124)
    hdr2 = f"{'Inscribed Regular M-gon':<28} | {'Step Base (-1)^(2/M)':>20} | {'Exact Area (NL)':>18} | {'Exact Semi-Peri (NL)':>22} | {'Exact Formula':>15}"
    print(hdr2)
    print("-" * len(hdr2))

    r_test = 5
    finite_cases = [
        ("M = 4  (Inscribed Square)",     4,  2 * (r_test ** 2), None,          "Area = 2*r^2 = 50"),
        ("M = 6  (Inscribed Hexagon)",    6,  None,              3 * r_test,    "Semi = 3*r   = 15"),
        ("M = 12 (Inscribed Dodecagon)",  12, 3 * (r_test ** 2), None,          "Area = 3*r^2 = 75"),
    ]

    for label, M_val, exp_area, exp_semi, note in finite_cases:
        st_e, area_e, semi_e = nl_exact_inscribed_polygon(M_val, r_test)
        a_val = complex(area_e.eval_numeric()).real
        p_val = complex(semi_e.eval_numeric()).real

        if exp_area is not None:
            assert abs(a_val - exp_area) < 1e-13
            total_checks += 1
        if exp_semi is not None:
            assert abs(p_val - exp_semi) < 1e-13
            total_checks += 1

        print(f"{label:<28} | {st_e.common:>20} | {a_val:>18.8f} | {p_val:>22.8f} | {note:>15}")

    # -------------------------------------------------------------------------
    # PART 3: 1,000-Digit Unit Circle Area (pi) From (-1)^(2^(-1)) Halving Alone
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PART 3: 1,000-DIGIT UNIT CIRCLE AREA (pi) FROM (-1)^(2^(-1)) REPEATED 2^(-1) HALVING vs mpmath.pi")
    print("=" * 124)
    target_digits = 1000
    t0 = time.perf_counter()
    nl_pi_dec, halvings = compute_nl_unit_circle_area_digits(target_digits)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    mpmath.mp.dps = target_digits + 20
    ref_pi_str = mpmath.nstr(mpmath.mp.pi, target_digits + 1)
    nl_pi_str  = str(nl_pi_dec)[:target_digits + 2]
    ref_pi_cut = ref_pi_str[:target_digits + 2]

    matching_digits = 0
    for ch_nl, ch_ref in zip(nl_pi_str[2:], ref_pi_cut[2:]):
        if ch_nl == ch_ref:
            matching_digits += 1
        else:
            break

    assert matching_digits == target_digits
    total_checks += 1

    print(f"Subdivision Depth     : M = 2^{halvings + 2}  ({halvings} repeated 2^(-1) square-root halvings from Area_4 = 2)")
    print(f"Computation Time      : {elapsed_ms:.2f} ms")
    print(f"First 100 Digits (NL) : {nl_pi_str[:102]}")
    print(f"First 100 Digits (Ref): {ref_pi_cut[:102]}")
    print(f"Last  100 Digits (NL) : ...{nl_pi_str[-100:]}")
    print(f"Last  100 Digits (Ref): ...{ref_pi_cut[-100:]}")
    print(f"Exact Matching Digits : {matching_digits} / {target_digits} decimal digits after '3.'")

    print("=" * 124)
    print(f"GEOMETRY VERIFICATION COMPLETE: {total_checks}/{total_checks} CHECKS PASSED (INCLUDING 1,000-DIGIT pi MATCH).")
    print("=" * 124)


run_pi_free_geometry_benchmark()
