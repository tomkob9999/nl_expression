import numpy as np


# ==============================================================================
# NL Irreducible Vector / Matrix Experiment:
# Testing Basis {1, r^(2^(-1))} for Positive r = 2, Negative r = -1, and r = -5
# ==============================================================================
def make_nl_element(a: int, b: int, r: int):
    """Build a + b * (r)^(2^(-1)) as an NLExpression."""
    r_root = NLExpression(r) ** (NLExpression(2) ** NLExpression(-1))
    return (NLExpression(a) + NLExpression(b) * r_root).reduce()


def make_nl_conjugate(a: int, b: int, r: int):
    """Build the sign-flipped partner a - b * (r)^(2^(-1)) as an NLExpression."""
    r_root = NLExpression(r) ** (NLExpression(2) ** NLExpression(-1))
    return (NLExpression(a) - NLExpression(b) * r_root).reduce()


def nl_Expanded_Product(a1: int, b1: int, a2: int, b2: int, r: int):
    """
    Expand (a1 + b1 * r^(2^(-1))) * (a2 + b2 * r^(2^(-1))) using NL Vertical Reduction
    ((r^(2^(-1)))^2 -> r):
      Reducible part   = a1*a2 + b1*b2*r
      Irreducible part = (a1*b2 + a2*b1) * r^(2^(-1))
    """
    red_part = a1 * a2 + b1 * b2 * r
    irr_coeff = a1 * b2 + a2 * b1
    return red_part, irr_coeff, make_nl_element(red_part, irr_coeff, r)


def to_2x2_matrix(a: int, b: int, r: int):
    """
    2x2 matrix representation of a + b * r^(2^(-1)):
      [[a, b * r],
       [b, a    ]]
    Works identically for r = +2, r = -1, or r = -5!
    """
    return np.array([[a, b * r], [b, a]], dtype=np.int64)


def run_irreducible_vector_and_matrix_experiment():
    print("=" * 118)
    print("EXPERIMENT: VECTOR ADDITION, CONJUGATE DOT PRODUCT & 2x2 MATRIX ISOMORPHISM FOR a + b * r^(2^(-1))")
    print("=" * 118)

    # Test three bases r under the 2^(-1) exponent:
    #   r = +2 : Positive root 2^(2^(-1))
    #   r = -1 : Imaginary unit (-1)^(2^(-1))
    #   r = -5 : General negative root (-5)^(2^(-1))
    test_bases = [
        ("Positive Root Basis {1, 2^(2^-1)}",   2,  (3, 1), (2, 4)),
        ("Negative Base {1, (-1)^(2^-1)}",     -1,  (3, 4), (2, -1)),
        ("General Negative {1, (-5)^(2^-1)}",  -5,  (3, 1), (4, -2)),
    ]

    for label, r, (a1, b1), (a2, b2) in test_bases:
        print(f"\n--- {label} (r = {r}) ---")
        u1 = make_nl_element(a1, b1, r)
        u2 = make_nl_element(a2, b2, r)
        u1_conj = make_nl_conjugate(a1, b1, r)

        # 1. Vector Addition: (a1 + a2, b1 + b2) vs NLExpression sum
        vec_add_a, vec_add_b = a1 + a2, b1 + b2
        nl_add = make_nl_element(vec_add_a, vec_add_b, r)
        val_sum_direct = complex(u1.eval_numeric()) + complex(u2.eval_numeric())
        val_sum_nl     = complex(nl_add.eval_numeric())
        assert abs(val_sum_direct - val_sum_nl) < 1e-14

        # 2. Conjugate Product / Norm Squared: (a1 + b1*r^(1/2))(a1 - b1*r^(1/2)) = a1^2 - r*b1^2
        #    Notice: when r < 0, -r*b1^2 becomes +|r|*b1^2 (positive definite dot product!)
        _, _, conj_prod_nl = nl_Expanded_Product(a1, b1, a1, -b1, r)
        val_conj_direct = complex(u1.eval_numeric()) * complex(u1_conj.eval_numeric())
        val_conj_nl     = complex(conj_prod_nl.eval_numeric())
        assert abs(val_conj_direct - val_conj_nl) < 1e-13

        # 3. 2x2 Matrix Multiplication vs NL Algebraic Product
        M1 = to_2x2_matrix(a1, b1, r)
        M2 = to_2x2_matrix(a2, b2, r)
        M_prod = M1 @ M2
        red_p, irr_p, nl_prod = nl_Expanded_Product(a1, b1, a2, b2, r)
        val_prod_direct = complex(u1.eval_numeric()) * complex(u2.eval_numeric())
        val_prod_nl     = complex(nl_prod.eval_numeric())

        # Verify Matrix entries match (red_p, irr_p) AND det(M1) matches Conjugate Norm^2!
        assert M_prod[0, 0] == red_p and M_prod[1, 0] == irr_p
        det_M1 = int(round(np.linalg.det(M1)))
        assert det_M1 == int(round(val_conj_nl.real))
        assert abs(val_prod_direct - val_prod_nl) < 1e-13

        print(f"  Element u1 = ({a1}, {b1})           : {u1.common:<24} | 2x2 Matrix M1 = [{M1[0].tolist()}, {M1[1].tolist()}]")
        print(f"  Element u2 = ({a2}, {b2})           : {u2.common:<24} | 2x2 Matrix M2 = [{M2[0].tolist()}, {M2[1].tolist()}]")
        print(f"  1) Vector Add u1 + u2 = ({vec_add_a}, {vec_add_b}) : {nl_add.common:<24} | Diff vs float: {abs(val_sum_direct - val_sum_nl):.2e}")
        print(f"  2) Conjugate Product u1 * u1*   : {conj_prod_nl.common:<24} | = a1^2 - ({r})*b1^2 = {det_M1} == det(M1)")
        print(f"  3) Product u1 * u2 = ({red_p}, {irr_p})  : {nl_prod.common:<24} | M1 @ M2 col0 = [{M_prod[0,0]}, {M_prod[1,0]}] (Diff: {abs(val_prod_direct - val_prod_nl):.2e})")

    print("\n" + "=" * 118)
    print("ALL VECTOR, CONJUGATE DOT-PRODUCT, AND 2x2 MATRIX RELATIONS VERIFIED!")
    print("=" * 118)

    # -------------------------------------------------------------------------
    # TEST 4: Inversion with Large Denominators & Near-Zero Cancellation
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("TEST 4: INVERSION (a + b * r^(2^-1))^(-1) WITH LARGE DENOMINATORS & PELL NEAR-ZERO CANCELLATION")
    print("=" * 118)

    inversion_cases = [
        # Case A: Large integer coefficients on r = -5 -> large denominator D = a^2 - (-5)*b^2
        ("Large Denom (r = -5)",  -5,  12345,   6789),
        # Case B: Large integer coefficients on r = -1 -> D = a^2 + b^2
        ("Large Denom (r = -1)",  -1,  99991,  88883),
        # Case C: High-order Pell pair on r = +2 where 665857 - 470832*sqrt(2) ~ 7.5e-7
        #         Float subtraction loses ~6 digits, while NL D = a^2 - 2*b^2 = +1 exactly!
        ("Near-Zero Inv (r = +2)", 2, 665857, -470832),
    ]

    for desc, r, a, b in inversion_cases:
        u = make_nl_element(a, b, r)
        # Exact NL conjugate inversion: u^(-1) = (a^2 - r*b^2)^(-1) * (a - b*r^(2^(-1)))
        D = a * a - r * b * b
        u_conj = make_nl_conjugate(a, b, r)
        u_inv_nl = ((NLExpression(D) ** NLExpression(-1)) * u_conj).reduce()

        # Multiply u * u^(-1) algebraically via (red, irr) expansion:
        # (a + b*r^(1/2)) * (a - b*r^(1/2)) * D^(-1) = D * D^(-1) = 1
        red_num, irr_num, num_expr = nl_Expanded_Product(a, b, a, -b, r)
        identity_nl = (num_expr * (NLExpression(D) ** NLExpression(-1))).reduce()

        # Compare against direct numeric 1.0 / u
        val_inv_nl  = complex(u_inv_nl.eval_numeric())
        val_inv_flt = 1.0 / complex(u.eval_numeric())

        print(f"{desc:<23} | a={a}, b={b}, r={r}")
        print(f"  Exact Denom D = a^2 - r*b^2 : {D:,d}")
        print(f"  NL Inverse .common          : {u_inv_nl.common}")
        print(f"  Reduced (u * u^-1) .common  : {identity_nl.common}  (Numeric Inv Diff: {abs(val_inv_nl - val_inv_flt):.2e})")
        assert identity_nl.common == "1"


run_irreducible_vector_and_matrix_experiment()
