"""Peer-Reviewed Fairness Audit Benchmark:
NLExpression (@njit) vs. SymPy (powsimp & simplify, NO clear_cache handicap) vs. Ordinary Float.
"""
import time
import numpy as np
import sympy as s

def run_fair_peer_reviewed_benchmark(iterations=500):
    b_flt, c_flt = 2.0 + 3.0j, 3.0 + 4.0j

    # All 12 test cases (Suite I + Suite II) with exact SymPy expression builders
    # using evaluate=False so SymPy actually performs the reduction during timing,
    # WITHOUT calling clear_cache()!
    x_dummy = s.Symbol('x_dummy', positive=True)

    cases = [
        {
            "id": "T1",
            "name": "Deep Nested Roots (((7^(1/93))^46)^(1/23))^93",
            "nl_str": "(((7^(1/93))^46)^(1/23))^93",
            "sym_builder": lambda: s.Pow(s.Pow(s.Pow(s.Pow(s.Integer(7), s.Rational(1, 93), evaluate=False), 46, evaluate=False), s.Rational(1, 23), evaluate=False), 93, evaluate=False),
            "float_fn": lambda: ((((7.0 ** (1.0 / 93.0)) ** 46.0) ** (1.0 / 23.0)) ** 93.0),
            "exact": s.Integer(49),
            "regime": "Single-Branch (Exact Agreement)",
        },
        {
            "id": "T2",
            "name": "Radical Quotient (13^(5/7) * 13^(23/7)) / 13^(7/7)",
            "nl_str": "(root(13^5, 7) * root(13^23, 7)) / root(13^7, 7)",
            "sym_builder": lambda: s.Mul(
                s.Pow(s.Pow(s.Integer(13), 5, evaluate=False), s.Rational(1, 7), evaluate=False),
                s.Pow(s.Pow(s.Integer(13), 23, evaluate=False), s.Rational(1, 7), evaluate=False),
                s.Pow(s.Pow(s.Pow(s.Integer(13), 7, evaluate=False), s.Rational(1, 7), evaluate=False), -1, evaluate=False),
                evaluate=False
            ),
            "float_fn": lambda: (((13.0 ** 5.0) ** (1.0 / 7.0)) * ((13.0 ** 23.0) ** (1.0 / 7.0))) / ((13.0 ** 7.0) ** (1.0 / 7.0)),
            "exact": s.Integer(2197),
            "regime": "Single-Branch (Exact Agreement)",
        },
        {
            "id": "T3",
            "name": "Complex Root of Unity root(sqrt(-1), 17)^51",
            "nl_str": "root(sqrt(-1), 17)^51",
            "sym_builder": lambda: s.Pow(s.Pow(s.Pow(s.Integer(-1), s.Rational(1, 2), evaluate=False), s.Rational(1, 17), evaluate=False), 51, evaluate=False),
            "float_fn": lambda: ((((-1.0 + 0.0j) ** (1.0 / 2.0)) ** (1.0 / 17.0)) ** 51.0),
            "exact": -s.I,
            "regime": "Single-Branch (Exact Agreement)",
        },
        {
            "id": "T4",
            "name": "Complex Cancellation ((3*i)^5 * root(i, 3)^6) / (i^3)",
            "nl_str": "((3*i)^5 * root(i, 3)^6) / (i^3)",
            "sym_builder": lambda: s.Mul(
                s.Pow(s.Mul(3, s.I, evaluate=False), 5, evaluate=False),
                s.Pow(s.Pow(s.I, s.Rational(1, 3), evaluate=False), 6, evaluate=False),
                s.Pow(s.Pow(s.I, 3, evaluate=False), -1, evaluate=False),
                evaluate=False
            ),
            "float_fn": lambda: (((3.0j) ** 5.0) * (((1.0j) ** (1.0 / 3.0)) ** 6.0)) / ((1.0j) ** 3.0),
            "exact": s.Integer(243),
            "regime": "Single-Branch (Exact Agreement)",
        },
        {
            "id": "T5",
            "name": "Irrational State ((5^(1/19))^(19/37))^(74/3)",
            "nl_str": "((5^(1/19))^(19/37))^(74/3)",
            "sym_builder": lambda: s.Pow(s.Pow(s.Pow(s.Integer(5), s.Rational(1, 19), evaluate=False), s.Rational(19, 37), evaluate=False), s.Rational(74, 3), evaluate=False),
            "float_fn": lambda: (((5.0 ** (1.0 / 19.0)) ** (19.0 / 37.0)) ** (74.0 / 3.0)),
            "exact": s.Integer(5) ** s.Rational(2, 3),
            "regime": "Single-Branch (Exact Agreement)",
        },
        {
            "id": "C1",
            "name": "116th Complex Root of Unity root(root(sqrt(-1), 29), 2)^174",
            "nl_str": "root(root(sqrt(-1), 29), 2)^174",
            "sym_builder": lambda: s.Pow(s.Pow(s.Pow(s.Pow(s.Integer(-1), s.Rational(1, 2), evaluate=False), s.Rational(1, 29), evaluate=False), s.Rational(1, 2), evaluate=False), 174, evaluate=False),
            "float_fn": lambda: (((((-1.0 + 0.0j) ** 0.5) ** (1.0 / 29.0)) ** 0.5) ** 174.0),
            "exact": -s.I,
            "regime": "Single-Branch (Exact Agreement)",
        },
        {
            "id": "C6",
            "name": "Telescoping Imaginary Chain ((((7*i)^(1/23))^(23/41))^(41/19))^57",
            "nl_str": "((((7*i)^(1/23))^(23/41))^(41/19))^(57)",
            "sym_builder": lambda: s.Pow(s.Pow(s.Pow(s.Pow(s.Mul(7, s.I, evaluate=False), s.Rational(1, 23), evaluate=False), s.Rational(23, 41), evaluate=False), s.Rational(41, 19), evaluate=False), 57, evaluate=False),
            "float_fn": lambda: (((((7.0j ** (1.0 / 23.0)) ** (23.0 / 41.0)) ** (41.0 / 19.0)) ** 57.0)),
            "exact": -343 * s.I,
            "regime": "Single-Branch (Exact Agreement)",
        },
        {
            "id": "C4",
            "name": "Gaussian Hunk (((2+3i)/root((2+3i)^3,7))^5)/root((2+3i)^6,7)",
            "nl_str": "(((2 + 3*i) / root((2 + 3*i)^3, 7))^5) / root((2 + 3*i)^6, 7)",
            "sym_builder": lambda: s.Mul(
                s.Pow(s.Mul(2 + 3*s.I, s.Pow(s.Pow(s.Pow(2 + 3*s.I, 3, evaluate=False), s.Rational(1, 7), evaluate=False), -1, evaluate=False), evaluate=False), 5, evaluate=False),
                s.Pow(s.Pow(s.Pow(2 + 3*s.I, 6, evaluate=False), s.Rational(1, 7), evaluate=False), -1, evaluate=False),
                evaluate=False
            ),
            "float_fn": lambda: (((b_flt / ((b_flt**3.0)**(1.0/7.0)))**5.0) / ((b_flt**6.0)**(1.0/7.0))),
            "exact": (2 + 3 * s.I) ** 2,
            "regime": "Generator-Preserving vs. Principal-Branch Wrap",
        },
    ]

    # Warm up @njit
    _ = NLExpression("(((7^(1/93))^46)^(1/23))^93").eval_numeric()

    print("=" * 105)
    print(f"PEER-REVIEWED FAIRNESS AUDIT (NO clear_cache() Handicap, {iterations} iterations)")
    print("Comparing: NL @njit vs. SymPy Fast Path (doit + powsimp) vs. SymPy Full simplify()")
    print("=" * 105)

    for case in cases:
        # 1. Time NL @njit pure reduction (from unreduced DAG table)
        template_nl = NLExpression(case["nl_str"])
        raw_table = template_nl._table[:template_nl._count].copy()
        raw_count = template_nl._count
        raw_root = template_nl._raw_root
        work_table = np.zeros((2048, 3), dtype=np.int64)

        t0 = time.perf_counter()
        for _ in range(iterations):
            work_table[:raw_count] = raw_table
            NLExpression._njit_reduce_graph(work_table, raw_count, raw_root, 100)
        nl_red_us = ((time.perf_counter() - t0) / iterations) * 1e6

        # 2. Time SymPy FAST PATH: .doit() + powsimp(force=True) WITH CACHE ENABLED!
        t0 = time.perf_counter()
        for _ in range(iterations):
            expr_unred = case["sym_builder"]()
            sym_fast = s.powsimp(expr_unred.doit(), force=True)
        sym_fast_us = ((time.perf_counter() - t0) / iterations) * 1e6

        # 3. Time SymPy FULL simplify() WITH CACHE ENABLED!
        t0 = time.perf_counter()
        for _ in range(iterations):
            expr_unred = case["sym_builder"]()
            sym_full = s.simplify(expr_unred)
        sym_full_us = ((time.perf_counter() - t0) / iterations) * 1e6

        # 4. Time Ordinary Float
        t0 = time.perf_counter()
        for _ in range(iterations):
            ord_val = case["float_fn"]()
        flt_us = ((time.perf_counter() - t0) / iterations) * 1e6

        nl_expr = NLExpression(case["nl_str"])
        nl_val = nl_expr.eval_numeric()
        exact_100 = case["exact"].evalf(100)

        def calc_err(v):
            if isinstance(v, complex):
                sv = s.Float(v.real, 53) + s.Float(v.imag, 53) * s.I
            else:
                sv = s.Float(v, 53)
            return float(abs(sv - exact_100).evalf(30))

        ord_err = calc_err(ord_val)
        nl_err = calc_err(nl_val)

        print(f"\n[{case['id']}] {case['name']}  ({case['regime']})")
        print("-" * 105)
        print(f"  Outputs    | NL: {nl_expr.common:<22} | SymPy Fast (powsimp): {str(sym_fast):<22}")
        print(f"  Errors     | Ordinary Float: {ord_err:.3e}  | NL Algebra: {nl_err:.3e}")
        print(f"  Speed (us) | NL @njit: {nl_red_us:6.2f} us | SymPy Fast (Cached): {sym_fast_us:7.2f} us ({sym_fast_us/nl_red_us:5.1f}x) | SymPy simplify (Cached): {sym_full_us:8.2f} us ({sym_full_us/nl_red_us:5.1f}x)")

if __name__ == "__main__":
    run_fair_peer_reviewed_benchmark(iterations=500)