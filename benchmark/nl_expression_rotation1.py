import cmath
import math
import numpy as np


# ==============================================================================
# PART 1: 2-Slot Vector (a, b) & 2x2 Matrix Arithmetic for a + b*sqrt(r)
#         Works identically for r = +2, r = -1 (Complex), and r = -5!
# ==============================================================================
def to_2x2_matrix(a: int, b: int, r: int):
    """2x2 matrix representation [[a, b*r], [b, a]] of a + b*sqrt(r)."""
    return np.array([[a, b * r], [b, a]], dtype=np.int64)


def vec_mul_2slot(a1: int, b1: int, a2: int, b2: int, r: int):
    """
    Exact product (a1 + b1*sqrt(r)) * (a2 + b2*sqrt(r)):
      Slot 0 (integer) = a1*a2 + r*b1*b2   (since (sqrt(r))^2 = r)
      Slot 1 (sqrt(r)) = a1*b2 + a2*b1
    """
    return a1 * a2 + r * b1 * b2, a1 * b2 + a2 * b1


def vec_div_2slot(a1: int, b1: int, a2: int, b2: int, r: int):
    """
    Exact division (a1 + b1*sqrt(r)) / (a2 + b2*sqrt(r)):
      Multiply numerator by conjugate (a2 - b2*sqrt(r))
      and divide by exact integer denominator D = a2^2 - r*b2^2.
    """
    D = a2 * a2 - r * b2 * b2
    num_a, num_b = vec_mul_2slot(a1, b1, a2, -b2, r)
    return num_a, num_b, D


def eval_2slot_float(a: int, b: int, r: int, denom: int = 1):
    """Evaluate (a + b*sqrt(r)) / denom in floating-point only at the end."""
    root_r = math.sqrt(r) if r >= 0 else cmath.sqrt(r)
    return (a + b * root_r) / denom


def fmt_2slot(a: int, b: int, r: int, denom: int = 1):
    rad = "i" if r == -1 else f"√({r})" if r < 0 else f"√{r}"
    sign = "+" if b >= 0 else "-"
    core = f"{a} {sign} {abs(b)}*{rad}"
    return core if denom == 1 else f"({core}) / {denom}"


# ==============================================================================
# PART 2 HELPERS: Multi-Radical Reduction on [1, √3, √5] --> [1, √3, √5, √15]
#   Multiplying √3 and √5 creates the cross-slot √15. Once Slot 3 (√15) is added,
#   the 4-slot basis [1, √3, √5, √15] is 100% CLOSED under multiplication & division:
#     (√3)^2 = 3,  (√5)^2 = 5,  (√15)^2 = 15,  √3*√15 = 3√5,  √5*√15 = 5√3
# ==============================================================================
def to_4x4_matrix(v):
    """
    4x4 integer multiplication matrix for v = [a, b, c, d]
    representing a + b*√3 + c*√5 + d*√15.
    """
    a, b, c, d = int(v[0]), int(v[1]), int(v[2]), int(v[3])
    return np.array([
        [a,  3*b,  5*c, 15*d],
        [b,    a,  5*d,  5*c],
        [c,  3*d,    a,  3*b],
        [d,    c,    b,    a],
    ], dtype=object)


def vec_mul_4slot(v1, v2):
    """Exact vector-by-vector multiplication on [1, √3, √5, √15] via 4x4 matrix."""
    return to_4x4_matrix(v1) @ v2


def vec_div_4slot(v_num, v_den):
    """
    Exact vector division v_num / v_den on [1, √3, √5, √15]:
      Step 1: Multiply by √3-conjugate [a, -b, c, -d] to clear √3 and √15 slots.
      Step 2: Multiply by √5-conjugate [A, 0, -C, 0] to clear √5 slot, leaving integer D!
    """
    a, b, c, d = v_den
    c1 = np.array([a, -b, c, -d], dtype=object)
    step1 = vec_mul_4slot(v_den, c1)          # Reduces to [A, 0, C, 0]
    A, _, C, _ = step1
    c2 = np.array([A, 0, -C, 0], dtype=object)
    D = int(vec_mul_4slot(step1, c2)[0])      # Pure integer denominator D = A^2 - 5*C^2
    num_prod = vec_mul_4slot(vec_mul_4slot(v_num, c1), c2)
    return np.array([int(x) // D for x in num_prod], dtype=object), D


def run_liberating_vectors_benchmark():
    print("=" * 118)
    print("PART 1A: ADDITION, MULTIPLICATION, DIVISION & 2x2 MATRIX ISOMORPHISM FOR a + b*√r")
    print("=" * 118)

    test_bases = [
        ("Positive Root Basis {1, √2}",     2,  (3, 1), (2,  4)),
        ("Complex Basis {1, √(-1)}",       -1,  (3, 4), (2, -1)),
        ("General Negative {1, √(-5)}",    -5,  (3, 1), (4, -2)),
    ]

    for label, r, (a1, b1), (a2, b2) in test_bases:
        print(f"\n--- {label} (r = {r}) ---")
        add_a, add_b = a1 + a2, b1 + b2
        sub_a, sub_b = a1 - a2, b1 - b2
        val_sum_direct = eval_2slot_float(a1, b1, r) + eval_2slot_float(a2, b2, r)
        val_sum_vec    = eval_2slot_float(add_a, add_b, r)
        assert abs(val_sum_direct - val_sum_vec) < 1e-14

        conj_int, conj_rad = vec_mul_2slot(a1, b1, a1, -b1, r)
        assert conj_rad == 0

        M1 = to_2x2_matrix(a1, b1, r)
        M2 = to_2x2_matrix(a2, b2, r)
        M_prod = M1 @ M2
        prod_a, prod_b = vec_mul_2slot(a1, b1, a2, b2, r)
        det_M1 = int(round(np.linalg.det(M1)))

        val_prod_direct = eval_2slot_float(a1, b1, r) * eval_2slot_float(a2, b2, r)
        val_prod_vec    = eval_2slot_float(prod_a, prod_b, r)

        assert M_prod[0, 0] == prod_a and M_prod[1, 0] == prod_b
        assert det_M1 == conj_int
        assert abs(val_prod_direct - val_prod_vec) < 1e-13

        div_num_a, div_num_b, div_D = vec_div_2slot(prod_a, prod_b, a2, b2, r)
        rec_a, rec_b = div_num_a // div_D, div_num_b // div_D
        assert (rec_a, rec_b) == (a1, b1)

        print(f"  Element u1 = ({a1}, {b1})             : {fmt_2slot(a1, b1, r):<24} | 2x2 Matrix M1 = [{M1[0].tolist()}, {M1[1].tolist()}]")
        print(f"  Element u2 = ({a2}, {b2})             : {fmt_2slot(a2, b2, r):<24} | 2x2 Matrix M2 = [{M2[0].tolist()}, {M2[1].tolist()}]")
        print(f"  1) Add u1 + u2 / Sub u1 - u2    : ({add_a}, {add_b}) / ({sub_a}, {sub_b})        | Diff vs float: {abs(val_sum_direct - val_sum_vec):.2e}")
        print(f"  2) Conjugate Product u1 * u1*   : {conj_int:<24d} | = a1^2 - ({r})*b1^2 = {det_M1} == det(M1)")
        print(f"  3) Multiply p = u1 * u2         : {fmt_2slot(prod_a, prod_b, r):<24} | M1 @ M2 col0 = [{M_prod[0,0]}, {M_prod[1,0]}] (Diff: {abs(val_prod_direct - val_prod_vec):.2e})")
        print(f"  4) Divide p / u2 (Denom D={div_D:<4d}) : {fmt_2slot(rec_a, rec_b, r):<24} | Exact recovery of u1 = ({rec_a}, {rec_b})")

    # --------------------------------------------------------------------------
    # PART 1B: Exact Inversion 1 / (a + b*√r) With Large Denominators & Pell Pair
    # --------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("PART 1B: EXACT INVERSION 1 / (a + b*√r) WITH LARGE DENOMINATORS & PELL NEAR-ZERO CANCELLATION")
    print("=" * 118)

    inversion_cases = [
        ("Large Denom (r = -5)",  -5,  12345,    6789),
        ("Large Denom (r = -1)",  -1,  99991,   88883),
        ("Near-Zero Inv (r = +2)", 2, 665857, -470832),
    ]

    for desc, r, a, b in inversion_cases:
        inv_a, inv_b, D = vec_div_2slot(1, 0, a, b, r)
        num_a, num_b = vec_mul_2slot(a, b, inv_a, inv_b, r)
        assert num_a == D and num_b == 0

        val_inv_vec = eval_2slot_float(inv_a, inv_b, r, denom=D)
        val_inv_flt = 1.0 / eval_2slot_float(a, b, r)

        print(f"{desc:<23} | a={a}, b={b}, r={r}")
        print(f"  Exact Denom D = a^2 - r*b^2 : {D:,d}")
        print(f"  Exact Vector Inverse        : {fmt_2slot(inv_a, inv_b, r, denom=D)}")
        print(f"  Exact Check (u * u^-1)      : (1, 0)  |  Float 1.0/u Error vs Exact: {abs(val_inv_vec - val_inv_flt):.2e}")

    # --------------------------------------------------------------------------
    # PART 2: Multi-Radical Multiplication Reduction ([1, √3, √5] -> [1, √3, √5, √15])
    #         & 10-Variable Full Arithmetic Juggling (+, -, Vector *, Vector /)
    # --------------------------------------------------------------------------
    BASIS_4 = np.array([1.0, math.sqrt(3.0), math.sqrt(5.0), math.sqrt(15.0)])

    # Start with 10 variables on [1, √3, √5] (Slot 3 for √15 starts at 0, and is
    # automatically populated as soon as √3 and √5 multiply!)
    V_INIT_4 = np.array([
        [ 3,  2, -1, 0],
        [-5,  1,  4, 0],
        [ 7, -3,  2, 0],
        [ 2,  5, -3, 0],
        [-4, -2,  6, 0],
        [ 8,  1, -5, 0],
        [-6,  4,  1, 0],
        [ 9, -5,  3, 0],
        [ 1, -1, -2, 0],
        [-3,  6, -4, 0],
    ], dtype=object)

    # Show single-step exact reduction of v[0] * v[2] spawning the 4th slot √15,
    # and exact division (v[0] * v[2]) / v[2] recovering v[0]:
    prod_02 = vec_mul_4slot(V_INIT_4[0], V_INIT_4[2])
    rec_0, D_02 = vec_div_4slot(prod_02, V_INIT_4[2])
    assert list(rec_0) == list(V_INIT_4[0])

    print("\n" + "=" * 118)
    print("PART 2A: MULTI-RADICAL MULTIPLICATION & DIVISION REDUCTION ([1, √3, √5] SPAWNS 4TH SLOT √15)")
    print("=" * 118)
    print(f"  v[0] (3-slot input, d=0)        : {V_INIT_4[0].tolist()}  -->  3 + 2√3 - 1√5")
    print(f"  v[2] (3-slot input, d=0)        : {V_INIT_4[2].tolist()}  -->  7 - 3√3 + 2√5")
    print(f"  Exact Product p = v[0] * v[2]   : {prod_02.tolist()}  -->  {prod_02[0]} + {prod_02[1]}√3 + {prod_02[2]}√5 + {prod_02[3]}√15")
    print(f"  Exact Division p / v[2] (D={D_02}) : {rec_0.tolist()}  -->  Exact recovery of v[0]!")

    # Now run 15 coupled rounds of full 4-slot Vector Multiply + Add + Subtract + Vector Divide
    # using the multi-radical multiplier w = 4 + 1√3 + 1√5 (where D = 44):
    w_mul = np.array([4, 1, 1, 0], dtype=object)
    w_flt = float(w_mul @ BASIS_4)

    N_ROUNDS = 15
    v_vec = V_INIT_4.copy()
    v_flt = np.array([float(row @ BASIS_4) for row in V_INIT_4], dtype=np.float64)
    v_ref = v_flt.copy()

    # Forward Pass: In every round, multiply by multi-radical w = (4 + √3 + √5)
    # (which mixes all 4 slots [1, √3, √5, √15] via 4x4 matrix!) and couple neighbors:
    for rnd in range(N_ROUNDS):
        for i in range(10):
            p1 = (i + 1) % 10
            p2 = (i + 3) % 10
            # Full 4-slot vector multiplication + addition/subtraction + exact 4-slot division:
            delta_vec, _ = vec_div_4slot(vec_mul_4slot(v_vec[p1] - v_vec[p2], w_mul), w_mul)
            v_vec[i] = vec_mul_4slot(v_vec[i], w_mul) + delta_vec
            v_flt[i] = (v_flt[i] * w_flt) + ((v_flt[p1] - v_flt[p2]) * w_flt) / w_flt

    peak_slot_3 = max(abs(int(row[3])) for row in v_vec)

    # Reverse Pass: Undo all 15 rounds using exact 4-slot vector division by w = (4 + √3 + √5)
    for rnd in range(N_ROUNDS - 1, -1, -1):
        for i in range(9, -1, -1):
            p1 = (i + 1) % 10
            p2 = (i + 3) % 10
            delta_vec, _ = vec_div_4slot(vec_mul_4slot(v_vec[p1] - v_vec[p2], w_mul), w_mul)
            v_vec[i], _  = vec_div_4slot(v_vec[i] - delta_vec, w_mul)
            v_flt[i]     = (v_flt[i] - ((v_flt[p1] - v_flt[p2]) * w_flt) / w_flt) / w_flt

    v_vec_eval = np.array([float(row @ BASIS_4) for row in v_vec], dtype=np.float64)

    print("\n" + "=" * 118)
    print(f"PART 2B: 10-VARIABLE FULL 4-SLOT [1, √3, √5, √15] JUGGLING (+, -, VEC *, VEC / ACROSS {N_ROUNDS} ROUNDS)")
    print(f"         (Peak √15 cross-slot integer coefficient reached at midpoint: {peak_slot_3:,d})")
    print("=" * 118)
    print(f"{'Var':<5} | {'Initial [1,√3,√5,√15]':<21} | {'Final [1,√3,√5,√15]':<21} | "
          f"{'Vec Final Eval':>18} | {'Float64 Final':>24} | {'Vec Err':>9} | {'Float Err':>9}")
    print("-" * 118)

    for i in range(10):
        vec_err = abs(v_vec_eval[i] - v_ref[i])
        flt_err = abs(v_flt[i]      - v_ref[i])
        assert list(v_vec[i]) == list(V_INIT_4[i])
        assert vec_err == 0.0
        print(f"v[{i}]  | {str(V_INIT_4[i].tolist()):<21} | {str(v_vec[i].tolist()):<21} | "
              f"{v_vec_eval[i]:>+18.12f} | {v_flt[i]:>+24.12f} | {vec_err:>9.2e} | {flt_err:>9.2e}")

    # --------------------------------------------------------------------------
    # APPENDIX: Direct Evaluation via 3x3 Metric Matrix G = outer(BASIS, BASIS)
    # --------------------------------------------------------------------------
    BASIS_3 = np.array([1.0, math.sqrt(3.0), math.sqrt(5.0)])
    G       = np.outer(BASIS_3, BASIS_3)
    v1_3 = np.array([ 3,  2, -1], dtype=np.int64)
    v2_3 = np.array([ 7, -3,  2], dtype=np.int64)

    prod_eval_G = float(v1_3 @ G @ v2_3)
    norm_eval_G = math.sqrt(float(v1_3 @ G @ v1_3))
    prod_reduce = float(prod_02 @ BASIS_4)
    norm_direct = abs(float(v1_3 @ BASIS_3))
    ortho_wrong = math.sqrt(float(v1_3 @ v1_3))

    print("\n" + "=" * 118)
    print("APPENDIX: DIRECT 3-SLOT EVALUATION VIA METRIC MATRIX G vs. 4-SLOT EXACT REDUCTION")
    print("=" * 118)
    print("Metric Matrix G = outer([1, √3, √5], [1, √3, √5]):")
    print(np.array2string(G, formatter={'float_kind': lambda x: f"{x:10.6f}"}))
    print(f"Product via 4-Slot Exact Reduce (prod_02) : {prod_reduce:+.12f}")
    print(f"Product via 3-Slot Metric Matrix v1@G@v2  : {prod_eval_G:+.12f}  (Diff vs Reduce: {abs(prod_eval_G - prod_reduce):.2e})")
    print(f"Norm via √(v1 @ G @ v1)                   : {norm_eval_G:+.12f}  (Diff vs Exact : {abs(norm_eval_G - norm_direct):.2e})")
    print(f"Naive Orthogonal √(v1 @ v1)               : {ortho_wrong:+.12f}  <-- WRONG (ignores off-diagonal cross-terms!)")
    print("=" * 118)
    print("VERIFICATION COMPLETE: ALL 2-SLOT, 4-SLOT, AND METRIC MATRIX BENCHMARKS PASSED.")
    print("=" * 118)


if __name__ == "__main__":
    run_liberating_vectors_benchmark()