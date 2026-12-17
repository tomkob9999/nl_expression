import time


def run_dissolving_i_benchmark():
    total_assertions = 0
    u_str = "((-1)^(2^(-1)))"   # Pure NL representation of sqrt(-1): no 'i' in input!

    # =========================================================================
    # PART 1: The Power & Inverse Cycle of (-1)^(2^(-1)) via Vertical Reduction
    # =========================================================================
    print("=" * 120)
    print("PART 1: POWER & INVERSE CYCLE OF (-1)^(2^(-1)) VIA PURE VERTICAL REDUCTION")
    print("=" * 120)
    hdr1 = f"{'Exponent n':>12} | {'Raw .nl_encrypted':>34} | {'Reduced .nl_fixed_point':>28} | {'Reduced .common':>16} | {'Numeric Eval':>16}"
    print(hdr1)
    print("-" * len(hdr1))

    expected_cycle = {
        0:  1.0 + 0.0j,
        1:  0.0 + 1.0j,
        2: -1.0 + 0.0j,
        3:  0.0 - 1.0j,
        4:  1.0 + 0.0j,
        5:  0.0 + 1.0j,
       -1:  0.0 - 1.0j,
       -2: -1.0 + 0.0j,
       -3:  0.0 + 1.0j,
    }

    for n, exp_val in expected_cycle.items():
        expr = (NLExpression(u_str) ** NLExpression(n)).reduce()
        num_val = complex(expr.eval_numeric())
        assert abs(num_val - exp_val) < 1e-14, f"Cycle mismatch at n={n}: {num_val} != {exp_val}"
        total_assertions += 1
        print(f"{n:>12d} | {expr.nl_encrypted:>34} | {expr.nl_fixed_point:>28} | {expr.common:>16} | {str(num_val):>16}")

    # =========================================================================
    # PART 2: Same Footing — (-1)^(2^(-1)) vs 2^(2^(-1)) vs 5^(3^(-1))
    # =========================================================================
    print("\n" + "=" * 120)
    print("PART 2: UNIFIED SCALAR ROOT REDUCTION — (-1)^(2^(-1)) BEHAVES IDENTICALLY TO REAL ROOTS")
    print("=" * 120)
    root_cases = [
        ("Square of sqrt(2)",          "((2)^(2^(-1)))^2",                                 2.0 + 0.0j),
        ("Square of sqrt(-1)",         f"({u_str})^2",                                    -1.0 + 0.0j),
        ("Cube of cbrt(5)",            "((5)^(3^(-1)))^3",                                 5.0 + 0.0j),
        ("Fourth power of sqrt(-1)",   f"({u_str})^4",                                     1.0 + 0.0j),
        ("Nested cancellation (real)", "((((7)^(93^(-1)))^(46))^(23^(-1)))^(93)",         49.0 + 0.0j),
        ("Nested cancellation (-1)",   f"(((({u_str})^(93^(-1)))^(46))^(23^(-1)))^(93)",  -1.0 + 0.0j),
        ("Product of roots of -1",     f"(({u_str})^(1/3)) * (({u_str})^(5/3))",          -1.0 + 0.0j),
    ]

    hdr2 = f"{'Test Case':<28} | {'Reduced .nl_fixed_point':>32} | {'Reduced .common':>18} | {'Eval Numeric':>16} | {'Passes':>6}"
    print(hdr2)
    print("-" * len(hdr2))

    for label, expr_str, target in root_cases:
        e = NLExpression(expr_str).reduce()
        val = complex(e.eval_numeric())
        assert abs(val - target) < 1e-12, f"Failed {label}: {val} vs {target}"
        total_assertions += 1
        print(f"{label:<28} | {e.nl_fixed_point:>32} | {e.common:>18} | {str(round(val.real, 6) + round(val.imag, 6)*1j):>16} | {e.stats['reduction_passes']:>6d}")

    # =========================================================================
    # PART 3: Eliminating Complex Conjugates in Radical/Quotient Reduction (C4)
    # =========================================================================
    print("\n" + "=" * 120)
    print("PART 3: COMPLEX BASE REDUCTION WITHOUT CONJUGATES (PRESERVING (a + b*(-1)^(2^(-1))) AS BASE)")
    print("=" * 120)
    z_base = f"(2 + 3 * {u_str})"
    w_base = f"(4 - 5 * {u_str})"

    conjugate_free_cases = [
        ("Quotient (2+3i)^5 / (2+3i)^4",
         f"({z_base}^5) * ({z_base}^4)^(-1)",
         complex(2, 3) ** 1),

        ("Half-Power Cancellation",
         f"(({z_base}^(2^(-1)))^3) * (({z_base}^(2^(-1)))^(-1))",
         complex(2, 3) ** 1),

        ("Fractional Root Tower (4-5i)",
         f"(((({w_base}^(93^(-1)))^(23))^(23^(-1)))^(93))",
         complex(4, -5) ** 1),

        ("Benchmark C4 (7th-Root Quotient)",
         f"((({z_base}) * ((({z_base}^3)^(7^(-1)))^(-1)))^5) * (((({z_base}^6)^(7^(-1)))^(-1)))",
         complex(2, 3) ** 2),
    ]

    hdr3 = f"{'Test Case':<34} | {'Reduced .nl_fixed_point':>38} | {'Reduced .common':>20} | {'Eval vs Exact':>14}"
    print(hdr3)
    print("-" * len(hdr3))

    for label, expr_str, target in conjugate_free_cases:
        e = NLExpression(expr_str).reduce()
        val = complex(e.eval_numeric())
        diff = abs(val - target)
        assert diff < 1e-12, f"Failed {label}: {val} vs {target}"
        total_assertions += 1
        print(f"{label:<34} | {e.nl_fixed_point:>38} | {e.common:>20} | {diff:>14.2e}")

    print("=" * 120)
    print(f"DISSOLVING 'i' VERIFICATION COMPLETE: {total_assertions}/{total_assertions} ASSERTIONS PASSED.")
    print("=" * 120)


run_dissolving_i_benchmark()
