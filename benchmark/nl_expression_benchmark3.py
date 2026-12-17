"""Edge-Case Torture Test Suite for NLExpression.
Designed to probe for hidden bugs without modifying the article unless a serious flaw is found.
"""

def run_torture_tests():
    edge_cases = [
        (
            "E1. Negative power of i: i^(-3) -> i",
            "i^(-3)",
            1.0j,
        ),
        (
            "E2. Imaginary identity annihilation: (i^2 + 1) * 12345 -> 0",
            "(i^2 + 1) * 12345",
            0.0,
        ),
        (
            "E3. Symbolic + Complex मिक्स: ((x^(2/3) * i)^6) / (x^4) -> -1",
            "((x^(2/3) * i)^6) / (x^4)",
            -1.0,
        ),
        (
            "E4. Triple Nested Reciprocal of i: 1 / (1 / (1 / i)) -> -i",
            "1 / (1 / (1 / i))",
            -1.0j,
        ),
        (
            "E5. Large 3-Digit Prime Exponent Cancellation: ((11^(101/997))^(997/101))^2 -> 121",
            "(((11^(101/997))^(997/101)))^2",
            121.0,
        ),
        (
            "E6. Fourth roots of unity product: i^0 * i^1 * i^2 * i^3 -> -1",
            "(i^0) * (i^1) * (i^2) * (i^3)",
            -1.0,
        ),
        (
            "E7. Inverse of Gaussian Hunk Cancel: ((2 + 3*i)^4) * ((2 + 3*i)^(-3)) -> 2 + 3i",
            "((2 + 3*i)^4) * ((2 + 3*i)^(-3))",
            2.0 + 3.0j,
        ),
        (
            "E8. Reciprocal Root of i: 1 / (root(i, 5)^15) -> i",
            "1 / (root(i, 5)^15)",
            1.0j,
        ),
    ]

    print("=" * 88)
    print("TORTURE & EDGE-CASE AUDIT FOR NLExpression")
    print("=" * 88)

    passed = 0
    warnings = []

    for name, expr_str, expected_val in edge_cases:
        try:
            expr = NLExpression(expr_str)
            common_out = expr.common
            num_val = expr.eval_numeric()
            err = abs(complex(num_val) - complex(expected_val))
            status = "PASS" if err < 1e-15 else f"FAIL (Err: {err:.3e})"
            if status == "PASS":
                passed += 1
            else:
                warnings.append((name, common_out, num_val, expected_val))
            print(f"\n{name}")
            print(f"  NL Fixed Point : {expr.nl_fixed_point}")
            print(f"  Common Output  : {common_out}")
            print(f"  Numeric Value  : {num_val!r}  (Expected: {expected_val!r}) -> [{status}]")
        except Exception as e:
            warnings.append((name, "EXCEPTION", str(e), expected_val))
            print(f"\n{name} -> [EXCEPTION]: {e}")

    print("\n" + "=" * 88)
    print(f"AUDIT SUMMARY: {passed}/{len(edge_cases)} edge cases passed.")
    if warnings:
        print("Items to inspect:")
        for w in warnings:
            print("  -", w)
    else:
        print("ZERO FLAWS FOUND — Engine passed all 8 torture tests!")
    print("=" * 88)

if __name__ == "__main__":
    run_torture_tests()
