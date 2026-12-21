"""Portable, Safe, Numba-Accelerated NL Algebra Class (NLExpression v3.3).

Upgrades in v3.3 (100% backwards-compatible with v3.2):
1. Deep heuristic reduction phase (a port of the NL Algebra ExponentialReducer)
   running after the @njit fixed point:
     - Coprime base reduction:        84^x*126^y   -> 2^x * 3^y * 42^(x+y)
     - Cross-base exponent merging:   2^x*3^x      -> 6^x
     - Targeted perfect-power cancel: 64^(x*2^-1)  -> 8^x
     - Distribution through positive products and nested powers, applied
       recursively INSIDE exponents (Grand-Finale style collapses).
2. Optional positive=() symbol declarations enabling safe base distribution:
   NLExpression("(a^x*b^x)^y", positive=("a", "b")).
3. Unambiguous rendering of compound exponents in `common`:
   2^(x+y) now prints "(2)^(x + y)", never "(2)^x + y".
"""
import ast
import math
from decimal import Decimal, getcontext
import numpy as np
import sympy as sp
from fractions import Fraction

getcontext().prec = 50

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorator(func): return func
        return decorator if not args or not callable(args[0]) else args[0]


def nl_eval_base_neg1_power(p_frac: Fraction) -> tuple[float, float]:
    """Pi-free algebraic evaluation of (-1)^p = E + i*O via half-angle subdivision."""
    p_mod = ((p_frac + 1) % 2) - 1
    if p_mod == 0:
        return 1.0, 0.0
    if p_mod == 1 or p_mod == -1:
        return -1.0, 0.0
    sign_im = 1.0 if p_mod > 0 else -1.0
    f = abs(p_mod)
    sign_re = 1.0
    if f > Fraction(1, 2):
        f = 1 - f
        sign_re = -1.0
    if f == Fraction(1, 2):
        return 0.0, sign_im
    if f == Fraction(1, 4):
        s = 0.5 ** 0.5
        return sign_re * s, sign_im * s
    if f == Fraction(1, 6):
        return sign_re * (0.75 ** 0.5), sign_im * 0.5
    if f == Fraction(1, 3):
        return sign_re * 0.5, sign_im * (0.75 ** 0.5)
    target = float(f) * 2.0
    E_cur, O_cur = 1.0, 0.0
    E_bit, O_bit = 0.0, 1.0
    rem = target
    for _ in range(53):
        E_bit = (0.5 * (1.0 + E_bit)) ** 0.5
        O_bit = (1.0 - E_bit * E_bit) ** 0.5
        rem *= 2.0
        if rem >= 1.0:
            rem -= 1.0
            E_cur, O_cur = E_cur * E_bit - O_cur * O_bit, E_cur * O_bit + O_cur * E_bit
            if rem == 0.0:
                break
    return sign_re * E_cur, sign_im * O_cur


def _compile_nl_kernels():
    """@njit DAG reduction kernels (v3.2 — 100% compatible with v3.1)."""
    @njit
    def njit_gcd(a, b):
        a, b = abs(a), abs(b)
        while b != 0:
            a, b = b, a % b
        return a if a != 0 else 1

    @njit
    def njit_exact_nth_root(n_val, k_deg):
        """Returns (True, r) if n_val >= 0 is an exact k_deg-th integer power r^k_deg."""
        if n_val < 0 or k_deg <= 0:
            return False, 0
        if n_val == 0:
            return True, 0
        if n_val == 1 or k_deg == 1:
            return True, n_val
        if k_deg > 62:
            return False, 0
        approx = int(round(float(n_val) ** (1.0 / float(k_deg))))
        for r in range(max(1, approx - 2), approx + 3):
            acc = 1
            overflow = False
            for _ in range(k_deg):
                if acc > n_val // r:
                    overflow = True
                    break
                acc *= r
            if not overflow and acc == n_val:
                return True, r
        return False, 0

    @njit
    def njit_update_node_rat(table, idx, is_rat, rat_p, rat_q):
        op = table[idx, 0]
        a1 = table[idx, 1]
        a2 = table[idx, 2]
        is_rat[idx] = 0
        rat_p[idx] = 0
        rat_q[idx] = 1

        if op == 0:  # OP_INT
            is_rat[idx] = 1
            rat_p[idx] = a1
            rat_q[idx] = 1
        elif op == 2:  # OP_POW
            if table[a1, 0] == 0 and table[a2, 0] == 0 and table[a2, 1] == -1:
                q = table[a1, 1]
                if q != 0:
                    is_rat[idx] = 1
                    rat_p[idx] = 1 if q > 0 else -1
                    rat_q[idx] = abs(q)
            elif table[a1, 0] == 0 and table[a2, 0] == 0:
                base_val = table[a1, 1]
                exp_val = table[a2, 1]
                if 0 <= exp_val <= 15:
                    is_rat[idx] = 1
                    rat_p[idx] = base_val ** exp_val
                    rat_q[idx] = 1
                elif -15 <= exp_val < 0 and base_val != 0:
                    val = base_val ** (-exp_val)
                    is_rat[idx] = 1
                    rat_p[idx] = 1 if val > 0 else -1
                    rat_q[idx] = abs(val)
        elif op == 3:  # OP_MUL
            if is_rat[a1] == 1 and is_rat[a2] == 1:
                num = rat_p[a1] * rat_p[a2]
                den = rat_q[a1] * rat_q[a2]
                if den < 0:
                    num, den = -num, -den
                g = njit_gcd(num, den)
                is_rat[idx] = 1
                rat_p[idx] = num // g
                rat_q[idx] = den // g
        elif op == 4:  # OP_ADD
            if is_rat[a1] == 1 and is_rat[a2] == 1:
                num = rat_p[a1] * rat_q[a2] + rat_p[a2] * rat_q[a1]
                den = rat_q[a1] * rat_q[a2]
                if den < 0:
                    num, den = -num, -den
                g = njit_gcd(num, den)
                is_rat[idx] = 1
                rat_p[idx] = num // g
                rat_q[idx] = den // g

    @njit
    def njit_alloc_node_fast(table, count, op, a1, a2, is_rat, rat_p, rat_q):
        for i in range(count):
            if table[i, 0] == op and table[i, 1] == a1 and table[i, 2] == a2:
                return i, count
        idx = count
        table[idx, 0] = op
        table[idx, 1] = a1
        table[idx, 2] = a2
        njit_update_node_rat(table, idx, is_rat, rat_p, rat_q)
        return idx, count + 1

    @njit
    def njit_alloc_node_simple(table, count, op, a1, a2):
        for i in range(count):
            if table[i, 0] == op and table[i, 1] == a1 and table[i, 2] == a2:
                return i, count
        idx = count
        table[idx, 0] = op
        table[idx, 1] = a1
        table[idx, 2] = a2
        return idx, count + 1

    @njit
    def njit_build_rational_node(table, count, p, q, is_rat, rat_p, rat_q):
        if q < 0:
            p, q = -p, -q
        g = njit_gcd(p, q)
        p //= g
        q //= g
        if q == 1:
            return njit_alloc_node_fast(table, count, 0, p, 0, is_rat, rat_p, rat_q)
        neg_one, count = njit_alloc_node_fast(table, count, 0, -1, 0, is_rat, rat_p, rat_q)
        q_node, count = njit_alloc_node_fast(table, count, 0, q, 0, is_rat, rat_p, rat_q)
        q_inv, count = njit_alloc_node_fast(table, count, 2, q_node, neg_one, is_rat, rat_p, rat_q)
        if p == 1:
            return q_inv, count
        p_node, count = njit_alloc_node_fast(table, count, 0, p, 0, is_rat, rat_p, rat_q)
        return njit_alloc_node_fast(table, count, 3, p_node, q_inv, is_rat, rat_p, rat_q)

    @njit
    def njit_make_pow(table, count, base_id, exp_id, is_rat, rat_p, rat_q):
        if table[base_id, 0] == 2:
            inner_b = table[base_id, 1]
            inner_x = table[base_id, 2]
            if is_rat[inner_x] == 1 and is_rat[exp_id] == 1:
                pm = rat_p[inner_x] * rat_p[exp_id]
                qm = rat_q[inner_x] * rat_q[exp_id]
                mul_exp, count = njit_build_rational_node(table, count, pm, qm, is_rat, rat_p, rat_q)
            else:
                mul_exp, count = njit_alloc_node_fast(table, count, 3, inner_x, exp_id, is_rat, rat_p, rat_q)
            return njit_alloc_node_fast(table, count, 2, inner_b, mul_exp, is_rat, rat_p, rat_q)
        return njit_alloc_node_fast(table, count, 2, base_id, exp_id, is_rat, rat_p, rat_q)

    @njit
    def njit_flatten_mul_iter(table, start_node, factors, f_len, stack):
        sp = 0
        stack[sp] = start_node
        sp += 1
        while sp > 0:
            sp -= 1
            curr = stack[sp]
            if table[curr, 0] == 3:
                stack[sp] = table[curr, 2]
                sp += 1
                stack[sp] = table[curr, 1]
                sp += 1
            else:
                factors[f_len] = curr
                f_len += 1
        return f_len

    @njit
    def njit_flatten_add_iter(table, start_node, terms, t_len, stack):
        sp = 0
        stack[sp] = start_node
        sp += 1
        while sp > 0:
            sp -= 1
            curr = stack[sp]
            if table[curr, 0] == 4:
                stack[sp] = table[curr, 2]
                sp += 1
                stack[sp] = table[curr, 1]
                sp += 1
            else:
                terms[t_len] = curr
                t_len += 1
        return t_len

    @njit
    def njit_split_rat_coeff(table, count, node_id, is_rat, rat_p, rat_q, factors, stack):
        if is_rat[node_id] == 1:
            return rat_p[node_id], rat_q[node_id], -1, count
        if table[node_id, 0] != 3:
            return 1, 1, node_id, count
        f_len = njit_flatten_mul_iter(table, node_id, factors, 0, stack)
        cp, cq = 1, 1
        core_id = -1
        for k in range(f_len):
            fk = factors[k]
            if is_rat[fk] == 1:
                cp *= rat_p[fk]
                cq *= rat_q[fk]
                g = njit_gcd(cp, cq)
                cp //= g
                cq //= g
            else:
                if core_id == -1:
                    core_id = fk
                else:
                    core_id, count = njit_alloc_node_fast(table, count, 3, core_id, fk, is_rat, rat_p, rat_q)
        return cp, cq, core_id, count

    @njit
    def njit_reduce_step(table, count, root_id, is_rat, rat_p, rat_q, remap, factors, bases, exps, used, stack):
        for i in range(count):
            remap[i] = i

        n_initial = count
        for idx in range(n_initial):
            op = table[idx, 0]
            a1 = table[idx, 1]
            a2 = table[idx, 2]

            if op == 0 or op == 1:
                continue

            r1 = remap[a1]
            r2 = remap[a2]

            if op == 2:  # OP_POW
                if is_rat[r2] == 1:
                    p = rat_p[r2]
                    q = rat_q[r2]
                    if p == 0:
                        one_id, count = njit_alloc_node_fast(table, count, 0, 1, 0, is_rat, rat_p, rat_q)
                        remap[idx] = one_id
                        continue
                    if p == 1 and q == 1:
                        remap[idx] = r1
                        continue
                    r2, count = njit_build_rational_node(table, count, p, q, is_rat, rat_p, rat_q)

                if table[r1, 0] == 3:
                    left_pow, count = njit_make_pow(table, count, table[r1, 1], r2, is_rat, rat_p, rat_q)
                    right_pow, count = njit_make_pow(table, count, table[r1, 2], r2, is_rat, rat_p, rat_q)
                    prod_node, count = njit_alloc_node_fast(table, count, 3, left_pow, right_pow, is_rat, rat_p, rat_q)
                    remap[idx] = prod_node
                    continue

                if table[r1, 0] == 2:
                    new_pow, count = njit_make_pow(table, count, r1, r2, is_rat, rat_p, rat_q)
                    remap[idx] = new_pow
                    continue

                if is_rat[r2] == 1:
                    p = rat_p[r2]
                    q = rat_q[r2]
                    if table[r1, 0] == 0 and table[r1, 1] == 1:
                        remap[idx] = r1
                        continue

                    # v3.2: Exact q-th root extraction on flat positive integer bases (e.g. 9261^(1/3) -> 21)
                    if table[r1, 0] == 0 and table[r1, 1] > 1 and q > 1:
                        ok_root, root_val = njit_exact_nth_root(table[r1, 1], q)
                        if ok_root:
                            root_node, count = njit_alloc_node_fast(table, count, 0, root_val, 0, is_rat, rat_p, rat_q)
                            if p == 1:
                                remap[idx] = root_node
                            else:
                                p_node, count = njit_alloc_node_fast(table, count, 0, p, 0, is_rat, rat_p, rat_q)
                                pow_node, count = njit_alloc_node_fast(table, count, 2, root_node, p_node, is_rat, rat_p, rat_q)
                                remap[idx] = pow_node
                            continue

                    if table[r1, 0] == 0 and table[r1, 1] == -1 and (p < 0 or p >= q):
                        quot = p // q
                        rem = p % q
                        sign = 1 if (quot % 2 == 0) else -1
                        if rem == 0:
                            res_id, count = njit_alloc_node_fast(table, count, 0, sign, 0, is_rat, rat_p, rat_q)
                        else:
                            rem_exp, count = njit_build_rational_node(table, count, rem, q, is_rat, rat_p, rat_q)
                            rem_pow, count = njit_alloc_node_fast(table, count, 2, r1, rem_exp, is_rat, rat_p, rat_q)
                            if sign == 1:
                                res_id = rem_pow
                            else:
                                neg1_id, count = njit_alloc_node_fast(table, count, 0, -1, 0, is_rat, rat_p, rat_q)
                                res_id, count = njit_alloc_node_fast(table, count, 3, neg1_id, rem_pow, is_rat, rat_p, rat_q)
                        remap[idx] = res_id
                        continue

                new_node, count = njit_alloc_node_fast(table, count, 2, r1, r2, is_rat, rat_p, rat_q)
                remap[idx] = new_node

            elif op == 3:  # OP_MUL
                if is_rat[r1] == 1 and is_rat[r2] == 1:
                    pm = rat_p[r1] * rat_p[r2]
                    qm = rat_q[r1] * rat_q[r2]
                    rat_node, count = njit_build_rational_node(table, count, pm, qm, is_rat, rat_p, rat_q)
                    remap[idx] = rat_node
                    continue

                if table[r1, 0] == 4:
                    m1, count = njit_alloc_node_fast(table, count, 3, table[r1, 1], r2, is_rat, rat_p, rat_q)
                    m2, count = njit_alloc_node_fast(table, count, 3, table[r1, 2], r2, is_rat, rat_p, rat_q)
                    add_node, count = njit_alloc_node_fast(table, count, 4, m1, m2, is_rat, rat_p, rat_q)
                    remap[idx] = add_node
                    continue
                if table[r2, 0] == 4:
                    m1, count = njit_alloc_node_fast(table, count, 3, r1, table[r2, 1], is_rat, rat_p, rat_q)
                    m2, count = njit_alloc_node_fast(table, count, 3, r1, table[r2, 2], is_rat, rat_p, rat_q)
                    add_node, count = njit_alloc_node_fast(table, count, 4, m1, m2, is_rat, rat_p, rat_q)
                    remap[idx] = add_node
                    continue

                f_len = 0
                f_len = njit_flatten_mul_iter(table, r1, factors, f_len, stack)
                f_len = njit_flatten_mul_iter(table, r2, factors, f_len, stack)

                one_id, count = njit_alloc_node_fast(table, count, 0, 1, 0, is_rat, rat_p, rat_q)
                coeff_p, coeff_q = 1, 1

                for k in range(f_len):
                    fk = factors[k]
                    if is_rat[fk] == 1:
                        used[k] = 1
                        coeff_p *= rat_p[fk]
                        coeff_q *= rat_q[fk]
                        g = njit_gcd(coeff_p, coeff_q)
                        coeff_p //= g
                        coeff_q //= g
                    else:
                        used[k] = 0
                        if table[fk, 0] == 2:
                            bases[k] = table[fk, 1]
                            exps[k] = table[fk, 2]
                        else:
                            bases[k] = fk
                            exps[k] = one_id

                if coeff_p == 0:
                    zero_id, count = njit_alloc_node_fast(table, count, 0, 0, 0, is_rat, rat_p, rat_q)
                    remap[idx] = zero_id
                    continue

                out_len = 0
                for i in range(f_len):
                    if used[i] == 1:
                        continue
                    b_i = bases[i]
                    e_i = exps[i]
                    used[i] = 1

                    for j in range(i + 1, f_len):
                        if used[j] == 0 and bases[j] == b_i:
                            if is_rat[e_i] == 1 and is_rat[exps[j]] == 1:
                                ps = rat_p[e_i] * rat_q[exps[j]] + rat_p[exps[j]] * rat_q[e_i]
                                qs = rat_q[e_i] * rat_q[exps[j]]
                                e_i, count = njit_build_rational_node(table, count, ps, qs, is_rat, rat_p, rat_q)
                            else:
                                e_i, count = njit_alloc_node_fast(table, count, 4, e_i, exps[j], is_rat, rat_p, rat_q)
                            used[j] = 1

                    if is_rat[e_i] == 1:
                        pe, qe = rat_p[e_i], rat_q[e_i]
                        if pe == 0:
                            continue
                        if pe == 1 and qe == 1:
                            factors[out_len] = b_i
                            out_len += 1
                            continue
                        if table[b_i, 0] == 0 and table[b_i, 1] == -1 and (pe < 0 or pe >= qe):
                            quot = pe // qe
                            rem = pe % qe
                            if quot % 2 != 0:
                                coeff_p = -coeff_p
                            if rem == 0:
                                continue
                            e_i, count = njit_build_rational_node(table, count, rem, qe, is_rat, rat_p, rat_q)

                    comb_pow, count = njit_alloc_node_fast(table, count, 2, b_i, e_i, is_rat, rat_p, rat_q)
                    factors[out_len] = comb_pow
                    out_len += 1

                if out_len == 0:
                    res_node, count = njit_build_rational_node(table, count, coeff_p, coeff_q, is_rat, rat_p, rat_q)
                    remap[idx] = res_node
                    continue

                if coeff_p == 1 and coeff_q == 1:
                    acc = factors[0]
                    start_k = 1
                else:
                    c_node, count = njit_build_rational_node(table, count, coeff_p, coeff_q, is_rat, rat_p, rat_q)
                    acc = c_node
                    start_k = 0

                for k in range(start_k, out_len):
                    acc, count = njit_alloc_node_fast(table, count, 3, acc, factors[k], is_rat, rat_p, rat_q)
                remap[idx] = acc

            elif op == 4:  # OP_ADD
                if is_rat[r1] == 1 and is_rat[r2] == 1:
                    pa = rat_p[r1] * rat_q[r2] + rat_p[r2] * rat_q[r1]
                    qa = rat_q[r1] * rat_q[r2]
                    rat_node, count = njit_build_rational_node(table, count, pa, qa, is_rat, rat_p, rat_q)
                    remap[idx] = rat_node
                    continue

                t_len = 0
                t_len = njit_flatten_add_iter(table, r1, bases, t_len, stack)
                t_len = njit_flatten_add_iter(table, r2, bases, t_len, stack)

                sum_p, sum_q = 0, 1
                for i in range(t_len):
                    used[i] = 0
                    ti = bases[i]
                    if is_rat[ti] == 1:
                        used[i] = 1
                        sum_p = sum_p * rat_q[ti] + rat_p[ti] * sum_q
                        sum_q = sum_q * rat_q[ti]
                        g = njit_gcd(sum_p, sum_q)
                        sum_p //= g
                        sum_q //= g

                out_add_len = 0
                if sum_p != 0:
                    rat_node, count = njit_build_rational_node(table, count, sum_p, sum_q, is_rat, rat_p, rat_q)
                    exps[out_add_len] = rat_node
                    out_add_len += 1

                for i in range(t_len):
                    if used[i] == 1:
                        continue
                    used[i] = 1
                    cp_i, cq_i, core_i, count = njit_split_rat_coeff(
                        table, count, bases[i], is_rat, rat_p, rat_q, factors, stack
                    )
                    for j in range(i + 1, t_len):
                        if used[j] == 0:
                            cp_j, cq_j, core_j, count = njit_split_rat_coeff(
                                table, count, bases[j], is_rat, rat_p, rat_q, factors, stack
                            )
                            if core_j == core_i:
                                used[j] = 1
                                cp_i = cp_i * cq_j + cp_j * cq_i
                                cq_i = cq_i * cq_j
                                g = njit_gcd(cp_i, cq_i)
                                cp_i //= g
                                cq_i //= g
                    if cp_i == 0:
                        continue
                    if cp_i == 1 and cq_i == 1:
                        term_node = core_i
                    else:
                        c_node, count = njit_build_rational_node(table, count, cp_i, cq_i, is_rat, rat_p, rat_q)
                        term_node, count = njit_alloc_node_fast(table, count, 3, c_node, core_i, is_rat, rat_p, rat_q)
                    exps[out_add_len] = term_node
                    out_add_len += 1

                if out_add_len == 0:
                    zero_id, count = njit_alloc_node_fast(table, count, 0, 0, 0, is_rat, rat_p, rat_q)
                    remap[idx] = zero_id
                else:
                    for a in range(out_add_len):
                        for b in range(a + 1, out_add_len):
                            if exps[b] < exps[a]:
                                tmp_sw = exps[a]
                                exps[a] = exps[b]
                                exps[b] = tmp_sw
                    acc_add = exps[0]
                    for k in range(1, out_add_len):
                        acc_add, count = njit_alloc_node_fast(table, count, 4, acc_add, exps[k], is_rat, rat_p, rat_q)
                    remap[idx] = acc_add

        return remap[root_id], count

    @njit
    def njit_compact_step(table, count, root_id, is_rat, rat_p, rat_q, comp_map):
        for i in range(count):
            comp_map[i] = i
        n_nodes = count
        for i in range(n_nodes):
            op = table[i, 0]
            if op == 0 or op == 1:
                continue
            r1 = comp_map[table[i, 1]]
            r2 = comp_map[table[i, 2]]
            if op == 2:
                if table[r1, 0] == 0 and table[r2, 0] == 0:
                    base_v = table[r1, 1]
                    exp_v = table[r2, 1]
                    if 0 <= exp_v <= 20:
                        nid, count = njit_alloc_node_fast(table, count, 0, base_v ** exp_v, 0, is_rat, rat_p, rat_q)
                        comp_map[i] = nid
                        continue
                nid, count = njit_alloc_node_fast(table, count, 2, r1, r2, is_rat, rat_p, rat_q)
                comp_map[i] = nid
            elif op == 3:
                if table[r1, 0] == 0 and table[r2, 0] == 0:
                    nid, count = njit_alloc_node_fast(table, count, 0, table[r1, 1] * table[r2, 1], 0, is_rat, rat_p, rat_q)
                    comp_map[i] = nid
                    continue
                nid, count = njit_alloc_node_fast(table, count, 3, r1, r2, is_rat, rat_p, rat_q)
                comp_map[i] = nid
            elif op == 4:
                if table[r1, 0] == 0 and table[r2, 0] == 0:
                    nid, count = njit_alloc_node_fast(table, count, 0, table[r1, 1] + table[r2, 1], 0, is_rat, rat_p, rat_q)
                    comp_map[i] = nid
                    continue
                nid, count = njit_alloc_node_fast(table, count, 4, r1, r2, is_rat, rat_p, rat_q)
                comp_map[i] = nid
        return comp_map[root_id], count

    @njit
    def njit_reduce_graph(table, count, root_id, max_iters=100):
        limit = min(table.shape[0], max(256, count * 8))
        is_rat = np.empty(limit, dtype=np.int64)
        rat_p = np.empty(limit, dtype=np.int64)
        rat_q = np.empty(limit, dtype=np.int64)
        remap = np.empty(limit, dtype=np.int64)
        factors = np.empty(64, dtype=np.int64)
        bases = np.empty(64, dtype=np.int64)
        exps = np.empty(64, dtype=np.int64)
        used = np.empty(64, dtype=np.int64)
        stack = np.empty(64, dtype=np.int64)

        for i in range(count):
            njit_update_node_rat(table, i, is_rat, rat_p, rat_q)

        steps = 0
        for _ in range(max_iters):
            steps += 1
            new_root, count = njit_reduce_step(
                table, count, root_id, is_rat, rat_p, rat_q,
                remap, factors, bases, exps, used, stack
            )
            if new_root == root_id:
                break
            root_id = new_root
        compact_root, count = njit_compact_step(table, count, root_id, is_rat, rat_p, rat_q, remap)
        return root_id, compact_root, count, steps

    @njit
    def njit_extract_single_rational(table, count, node_id):
        is_rat = np.empty(count, dtype=np.int64)
        rat_p = np.empty(count, dtype=np.int64)
        rat_q = np.empty(count, dtype=np.int64)
        for i in range(count):
            njit_update_node_rat(table, i, is_rat, rat_p, rat_q)
        return is_rat[node_id] == 1, rat_p[node_id], rat_q[node_id]

    return njit_alloc_node_simple, njit_reduce_graph, njit_extract_single_rational


class NLExpression:
    """Portable, self-contained NL Algebra class (v3.3) backed by iterative @njit kernels."""
    OP_INT = 0
    OP_SYM = 1
    OP_POW = 2
    OP_MUL = 3
    OP_ADD = 4

    _njit_alloc_node, _njit_reduce_graph, _njit_extract_rational = map(
        staticmethod, _compile_nl_kernels()
    )

    def __init__(self, expr=None, initial_capacity=2048, positive=(),
                 merge_common_exponents=True, deep_reduction=True):
        self._positive_syms = frozenset(positive)
        self._merge_common_exponents = merge_common_exponents
        self._deep_reduction = deep_reduction
        if initial_capacity < 256:
            initial_capacity = 256
        self._table = np.zeros((initial_capacity, 3), dtype=np.int64)
        self._count = 0
        self._sym_to_id = {}
        self._id_to_sym = {}

        self._raw_root = -1
        self._fixed_root = -1
        self._compact_root = -1
        self._passes = 0
        self._is_reduced = False

        if expr is not None:
            if isinstance(expr, str):
                self._raw_root = self._parse_string(expr)
            elif isinstance(expr, (int, np.integer)):
                self._raw_root = self._alloc(self.OP_INT, int(expr), 0)
            elif isinstance(expr, complex):
                self._raw_root = self._parse_complex_literal(expr)
            elif isinstance(expr, NLExpression):
                self._copy_from(expr)
            else:
                raise TypeError(f"Unsupported initializer type: {type(expr)}")

    @classmethod
    def rational_exp(cls, x_frac: Fraction, M_grid: int = None) -> "NLExpression":
        """Constructs exact hyperbolic-rational e^x = ((2M + 1) * (2M - 1)^(-1))^(x*M)."""
        if M_grid is None:
            n = Fraction(x_frac.numerator, 1)
            M = x_frac.denominator
        else:
            M = M_grid
            n = x_frac * M
        p_base = 2 * M + 1
        q_base = 2 * M - 1
        if n.denominator == 1:
            n_str, neg_n_str = str(n.numerator), str(-n.numerator)
        else:
            n_str = f"({n.numerator}*{n.denominator}^(-1))"
            neg_n_str = f"(-{n.numerator}*{n.denominator}^(-1))"
        return cls(f"({p_base})^({n_str}) * ({q_base})^({neg_n_str})").reduce()

    @classmethod
    def rational_cosh_sinh(cls, x_frac: Fraction, M_grid: int) -> tuple["NLExpression", "NLExpression"]:
        """Constructs exact hyperbolic C(x) and S(x) satisfying C(x)^2 - S(x)^2 == 1."""
        e_pos = cls.rational_exp(x_frac, M_grid)
        e_neg = cls.rational_exp(-x_frac, M_grid)
        half = cls("2^(-1)")
        return (half * (e_pos + e_neg)).reduce(), (half * (e_pos - e_neg)).reduce()

    def _ensure_capacity(self, min_free=256):
        if self._count + min_free >= self._table.shape[0]:
            new_cap = max(self._table.shape[0] * 2, self._count + min_free * 2)
            new_table = np.zeros((new_cap, 3), dtype=np.int64)
            new_table[:self._count] = self._table[:self._count]
            self._table = new_table

    def _alloc(self, op, a1=0, a2=0):
        self._ensure_capacity(32)
        node_id, self._count = self._njit_alloc_node(
            self._table, self._count, int(op), int(a1), int(a2)
        )
        return int(node_id)

    def _make_imag_unit(self):
        neg1 = self._alloc(self.OP_INT, -1, 0)
        two = self._alloc(self.OP_INT, 2, 0)
        two_inv = self._alloc(self.OP_POW, two, neg1)
        return self._alloc(self.OP_POW, neg1, two_inv)

    def _parse_complex_literal(self, val):
        if val.real != 0 and int(val.real) != val.real:
            raise ValueError("Floating-point complex parts not allowed in exact NL input.")
        if val.imag != 0 and int(val.imag) != val.imag:
            raise ValueError("Floating-point complex parts not allowed in exact NL input.")
        r_part, i_part = int(val.real), int(val.imag)
        i_node = self._make_imag_unit()
        if i_part == 0:
            return self._alloc(self.OP_INT, r_part, 0)
        imag_term = i_node if i_part == 1 else self._alloc(
            self.OP_MUL, self._alloc(self.OP_INT, i_part, 0), i_node
        )
        if r_part == 0:
            return imag_term
        real_term = self._alloc(self.OP_INT, r_part, 0)
        return self._alloc(self.OP_ADD, real_term, imag_term)

    def _copy_from(self, other):
        self._table = other._table.copy()
        self._count = other._count
        self._sym_to_id = dict(other._sym_to_id)
        self._id_to_sym = dict(other._id_to_sym)
        self._raw_root = other._raw_root
        self._fixed_root = other._fixed_root
        self._compact_root = other._compact_root
        self._passes = other._passes
        self._is_reduced = other._is_reduced
        self._positive_syms = getattr(other, "_positive_syms", frozenset())
        self._merge_common_exponents = getattr(
            other, "_merge_common_exponents", True)
        self._deep_reduction = getattr(other, "_deep_reduction", True)

    def _import_subgraph(self, other, node_id):
        op, a1, a2 = other._table[node_id]
        if op == self.OP_INT:
            return self._alloc(self.OP_INT, a1, 0)
        if op == self.OP_SYM:
            sym_name = other._id_to_sym[a1]
            if sym_name not in self._sym_to_id:
                sid = len(self._sym_to_id) + 1
                self._sym_to_id[sym_name] = sid
                self._id_to_sym[sid] = sym_name
            return self._alloc(self.OP_SYM, self._sym_to_id[sym_name], 0)
        left = self._import_subgraph(other, a1)
        right = self._import_subgraph(other, a2)
        return self._alloc(op, left, right)

    def _parse_string(self, expr_str):
        if not isinstance(expr_str, str) or not expr_str.strip():
            raise ValueError("Expression string must be non-empty.")
        clean_str = expr_str.replace('^', '**')
        tree = ast.parse(clean_str, mode='eval')
        return self._visit_ast(tree.body)

    def _visit_ast(self, node):
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, complex):
                return self._parse_complex_literal(val)
            if isinstance(val, int) and not isinstance(val, bool):
                return self._alloc(self.OP_INT, val, 0)
            raise ValueError(f"Floating-point literal ({val!r}) rejected to preserve exactness.")

        if isinstance(node, ast.Name):
            name = node.id
            if name in ('i', 'I', 'j'):
                return self._make_imag_unit()
            if name not in self._sym_to_id:
                sid = len(self._sym_to_id) + 1
                self._sym_to_id[sym_name] = sid if (sym_name := name) else 1
                self._id_to_sym[sid] = name
            return self._alloc(self.OP_SYM, self._sym_to_id[name], 0)

        if isinstance(node, ast.UnaryOp):
            operand = self._visit_ast(node.operand)
            if isinstance(node.op, ast.USub):
                if self._table[operand, 0] == self.OP_INT:
                    return self._alloc(self.OP_INT, -int(self._table[operand, 1]), 0)
                neg1 = self._alloc(self.OP_INT, -1, 0)
                return self._alloc(self.OP_MUL, neg1, operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            raise TypeError(f"Unsupported unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = self._visit_ast(node.left)
            right = self._visit_ast(node.right)
            if isinstance(node.op, ast.Add):
                return self._alloc(self.OP_ADD, left, right)
            if isinstance(node.op, ast.Sub):
                neg1 = self._alloc(self.OP_INT, -1, 0)
                neg_right = self._alloc(self.OP_MUL, neg1, right)
                return self._alloc(self.OP_ADD, left, neg_right)
            if isinstance(node.op, ast.Mult):
                return self._alloc(self.OP_MUL, left, right)
            if isinstance(node.op, ast.Div):
                neg1 = self._alloc(self.OP_INT, -1, 0)
                inv_right = self._alloc(self.OP_POW, right, neg1)
                return self._alloc(self.OP_MUL, left, inv_right)
            if isinstance(node.op, ast.Pow):
                return self._alloc(self.OP_POW, left, right)
            raise TypeError(f"Unsupported binary operator: {type(node.op).__name__}")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname == 'sqrt' and len(node.args) == 1:
                arg = self._visit_ast(node.args[0])
                neg1 = self._alloc(self.OP_INT, -1, 0)
                two = self._alloc(self.OP_INT, 2, 0)
                two_inv = self._alloc(self.OP_POW, two, neg1)
                return self._alloc(self.OP_POW, arg, two_inv)
            if fname == 'root' and len(node.args) == 2:
                arg = self._visit_ast(node.args[0])
                deg = self._visit_ast(node.args[1])
                neg1 = self._alloc(self.OP_INT, -1, 0)
                deg_inv = self._alloc(self.OP_POW, deg, neg1)
                return self._alloc(self.OP_POW, arg, deg_inv)
            raise ValueError(f"Unsupported function call: {fname}()")

        raise TypeError(f"Unsupported syntax construct: {ast.dump(node)}")

    def reduce(self, max_iters=100):
        if self._is_reduced:
            return self
        self._ensure_capacity(max(1024, self._count * 8))
        fixed_r, compact_r, new_count, steps = self._njit_reduce_graph(
            self._table, self._count, self._raw_root, max_iters
        )
        self._count = int(new_count)
        self._fixed_root = int(fixed_r)
        self._compact_root = int(compact_r)
        self._passes = int(steps)
        if self._deep_reduction:
            self._deep_phase(max_iters)
        self._is_reduced = True
        return self

    # ------------------------------------------------------------------ #
    # v3.3: deep heuristic reduction — a port of the NL Algebra           #
    # ExponentialReducer heuristics, applied on top of the reduced DAG.   #
    # Tree nodes: ("i", int) ("s", name) ("p", b, e) ("m", l, r) ("a", l, r) #
    # ------------------------------------------------------------------ #

    def _deep_phase(self, max_iters=100):
        """Iterate heuristic normal form -> njit re-reduce until stable."""
        prev_canon = None
        for _ in range(6):
            try:
                t0 = self._tree_of(self._compact_root)
                t1 = self._norm(t0)
            except Exception:
                return  # heuristics are best-effort; the njit result stands
            k1 = self._key(t1)
            if prev_canon is not None and k1 == prev_canon:
                break
            prev_canon = k1
            try:
                self._raw_root = self._alloc_tree(t1)
                self._ensure_capacity(max(1024, self._count * 8))
                fixed_r, compact_r, new_count, steps = self._njit_reduce_graph(
                    self._table, self._count, self._raw_root, max_iters
                )
            except Exception:
                return
            self._count = int(new_count)
            self._fixed_root = int(fixed_r)
            self._compact_root = int(compact_r)
            self._passes += int(steps)

    def _tree_of(self, nid):
        op, a1, a2 = (int(x) for x in self._table[nid])
        if op == 0: return ("i", a1)
        if op == 1: return ("s", self._id_to_sym[a1])
        if op == 2: return ("p", self._tree_of(a1), self._tree_of(a2))
        if op == 3: return ("m", self._tree_of(a1), self._tree_of(a2))
        if op == 4: return ("a", self._tree_of(a1), self._tree_of(a2))
        raise ValueError("corrupt node table")

    def _key(self, t):
        if t[0] == "i": return (0, t[1])
        if t[0] == "s": return (1, t[1])
        if t[0] == "p": return (2, self._key(t[1]), self._key(t[2]))
        if t[0] == "m": return (3, self._key(t[1]), self._key(t[2]))
        return (4, self._key(t[1]), self._key(t[2]))

    def _alloc_tree(self, t):
        k = t[0]
        if k == "i":
            return self._alloc(self.OP_INT, t[1], 0)
        if k == "s":
            name = t[1]
            if name not in self._sym_to_id:
                sid = len(self._sym_to_id) + 1
                self._sym_to_id[name] = sid
                self._id_to_sym[sid] = name
            return self._alloc(self.OP_SYM, self._sym_to_id[name], 0)
        if k == "p":
            b = self._alloc_tree(t[1])
            e = self._alloc_tree(t[2])
            return self._alloc(self.OP_POW, b, e)
        if k == "m":
            l = self._alloc_tree(t[1])
            r = self._alloc_tree(t[2])
            return self._alloc(self.OP_MUL, l, r)
        l = self._alloc_tree(t[1])
        r = self._alloc_tree(t[2])
        return self._alloc(self.OP_ADD, l, r)

    def _rat_tree(self, p, q):
        """Mirror of njit_build_rational_node's node structure."""
        if q < 0:
            p, q = -p, -q
        g = math.gcd(abs(p), abs(q)) or 1
        p, q = p // g, q // g
        if q == 1:
            return ("i", p)
        if p == 1:
            return ("p", ("i", q), ("i", -1))
        return ("m", ("i", p), ("p", ("i", q), ("i", -1)))

    def _t2s(self, t):
        """Tree -> evaluated SymPy (exact, bounded exponent arithmetic)."""
        import sympy as sp
        k = t[0]
        if k == "i":
            return sp.Integer(t[1])
        if k == "s":
            return sp.Symbol(t[1])
        if k == "p":
            b, e = self._t2s(t[1]), self._t2s(t[2])
            if b.is_Integer and e.is_Integer and abs(int(b)) > 1:
                # never materialize astronomically large exact powers
                if abs(int(b)).bit_length() * max(1, abs(int(e))) > 256:
                    return sp.Pow(b, e, evaluate=False)
            return b ** e
        if k == "m":
            return sp.Mul(self._t2s(t[1]), self._t2s(t[2]))
        return sp.Add(self._t2s(t[1]), self._t2s(t[2]))

    def _s2t(self, e):
        """Evaluated SymPy -> canonical tree."""
        import sympy as sp
        if isinstance(e, sp.Integer):
            return ("i", int(e))
        if isinstance(e, sp.Rational):
            return self._rat_tree(int(e.p), int(e.q))
        if isinstance(e, sp.Symbol):
            return ("s", str(e))
        if isinstance(e, sp.Pow):
            return ("p", self._s2t(e.base), self._s2t(e.exp))
        if isinstance(e, sp.Mul):
            coeff = sp.Integer(1)
            rest = []
            for a in e.args:
                if a.is_Rational:
                    coeff *= a
                else:
                    rest.append(a)
            parts = [self._s2t(a) for a in sorted(rest, key=str)]
            if coeff != 1:
                parts = [self._rat_tree(int(coeff.p), int(coeff.q))] + parts
            tree = parts[0] if parts else ("i", 1)
            for nxt in parts[1:]:
                tree = ("m", tree, nxt)
            return tree
        if isinstance(e, sp.Add):
            terms = [self._s2t(a) for a in sorted(e.args, key=str)]
            tree = terms[0]
            for nxt in terms[1:]:
                tree = ("a", tree, nxt)
            return tree
        raise ValueError(f"unsupported SymPy atom in deep pass: {e!r}")

    def _split_coeff(self, es):
        """SymPy es -> (Rational coefficient c, rest) with es == c * rest."""
        import sympy as sp
        if es.is_Rational:
            return es, sp.Integer(1)
        if es.is_Mul:
            c = sp.Integer(1)
            rest = []
            for a in es.args:
                if a.is_Rational:
                    c *= a
                else:
                    rest.append(a)
            return c, (sp.Mul(*rest) if rest else sp.Integer(1))
        return sp.Integer(1), es

    def _is_pos_known(self, t):
        k = t[0]
        if k == "i":
            return t[1] > 0
        if k == "s":
            return t[1] in self._positive_syms
        if k == "p":
            return self._is_pos_known(t[1])
        if k == "m":
            return self._is_pos_known(t[1]) and self._is_pos_known(t[2])
        return False

    def _mul_factors(self, t):
        out = []

        def flat(u):
            if u[0] == "m":
                flat(u[1])
                flat(u[2])
            else:
                out.append(u)

        flat(t)
        return out

    def _pow_rules(self, b, e):
        if e == ("i", 1):
            return b
        if b == ("i", 1):
            return ("i", 1)
        if e == ("i", 0):
            nz = (b[0] == "i" and b[1] != 0) or \
                 (b[0] == "s" and b[1] in self._positive_syms)
            return ("i", 1) if nz else ("p", b, e)
        if b[0] == "i" and b[1] > 1:
            import sympy as sp
            try:
                es = self._t2s(e)
            except Exception:
                return ("p", b, e)
            c, _ = self._split_coeff(es)
            q = int(c.q) if c.is_Rational else 1
            if q > 1 and q <= max(int(b[1]).bit_length(), 2) * 8:
                r, ok = sp.integer_nthroot(int(b[1]), q)
                if ok and r > 1:
                    # b^(p/q*rest) -> r^(p*rest): exact perfect-power cancel
                    return ("p", ("i", int(r)), self._s2t(es * q))
        return ("p", b, e)

    def _norm(self, t, in_exp=False):
        k = t[0]
        if k in ("i", "s"):
            return t
        if k == "m":
            return self._norm_mul(t, in_exp)
        if k == "a":
            return self._norm_add(t)
        # k == "p"
        b = self._norm(t[1], in_exp)
        e = self._norm(t[2], True)
        try:
            e = self._s2t(self._t2s(e))  # bounded exact exponent arithmetic
        except Exception:
            pass
        return self._pow_rules(b, e)

    def _norm_mul(self, t, in_exp=False):
        sign = 1
        coeff_p, coeff_q = 1, 1
        powers = {}  # base key -> [base tree, SymPy exponent]
        others = []

        def put(btree, exp):
            if btree == ("i", 1):
                return
            bk = self._key(btree)
            if bk in powers:
                powers[bk][1] = powers[bk][1] + exp
            else:
                powers[bk] = [btree, exp]
            if powers[bk][1] == 0:
                del powers[bk]

        def mul_coeff(num, den):
            nonlocal coeff_p, coeff_q
            coeff_p *= num
            coeff_q *= den
            g = math.gcd(abs(coeff_p), abs(coeff_q)) or 1
            coeff_p //= g
            coeff_q //= g
            if coeff_q < 0:
                coeff_p, coeff_q = -coeff_p, -coeff_q

        def ingest(f, mult):
            nonlocal sign
            k = f[0]
            if k == "i":
                v = f[1]
                if v == 0:
                    powers.clear()
                    others.clear()
                    coeff_p, coeff_q = 0, 1
                    return
                if v > 0:
                    put(f, mult)
                elif mult == 1:
                    sign = -sign
                    put(("i", -v), mult)
                else:
                    others.append(f)
                return
            if k == "p":
                b, e = f[1], f[2]
                if b[0] == "p" and self._is_pos_known(b[1]):
                    # power association through a positive nested base
                    try:
                        ingest(b[1], self._t2s(b[2]) * mult)
                        return
                    except Exception:
                        pass
                if b[0] == "m" and self._is_pos_known(b):
                    # distribute through a positive product base
                    try:
                        es0 = self._t2s(e) * mult
                    except Exception:
                        others.append(f)
                        return
                    for sub in self._mul_factors(b):
                        ingest(sub, es0)
                    return
                try:
                    es = self._t2s(e) * mult
                except Exception:
                    others.append(f)
                    return
                if self._is_pos_known(b) or (b[0] == "i" and b[1] > 1) or \
                        (b[0] == "i" and es.is_Integer):
                    put(b, es)
                else:
                    others.append(f if es == 1 else ("p", b, self._s2t(es)))
                return
            if k == "m":
                if self._is_pos_known(f):
                    for sub in self._mul_factors(f):
                        ingest(sub, mult)
                    return
                others.append(f if mult == 1 else
                              ("p", f, self._s2t(mult)))
                return
            # "s" (undeclared symbol) or "a"
            if k == "s" and f[1] in self._positive_syms:
                put(f, mult)
            else:
                others.append(f if mult == 1 else
                              ("p", f, self._s2t(mult)))

        import sympy as sp
        for f in self._mul_factors(t):
            ingest(f, sp.Integer(1))

        # -- coprime base reduction: 84^x*126^y -> 42^(x+y)*2^x*3^y --------
        for _ in range(64):
            ints = sorted(bk for bk in powers if bk[0] == 0 and bk[1] > 1)
            pair = None
            for i in range(len(ints)):
                for j in range(i + 1, len(ints)):
                    g = math.gcd(ints[i][1], ints[j][1])
                    if g > 1:
                        pair = (ints[i], ints[j], g)
                        break
                if pair:
                    break
            if pair is None:
                break
            ka, kb, g = pair
            ea, eb = powers[ka][1], powers[kb][1]
            va, vb = powers[ka][0][1], powers[kb][0][1]
            del powers[ka]
            del powers[kb]
            put(("i", g), ea + eb)
            if va // g > 1:
                put(("i", va // g), ea)
            if vb // g > 1:
                put(("i", vb // g), eb)

        # -- targeted perfect-power cancellation on each surviving base ----
        for _ in range(8):
            rewrote = False
            for bk in list(powers):
                if bk[0] == 0 and bk[1] > 1:
                    exp = powers[bk][1]
                    c, _ = self._split_coeff(exp)
                    q = int(c.q) if c.is_Rational else 1
                    if c != 1 and q > 1:
                        import sympy as sp
                        r, ok = sp.integer_nthroot(int(bk[1]), q)
                        if ok and r > 1:
                            del powers[bk]
                            put(("i", int(r)), exp * q)
                            rewrote = True
            if not rewrote:
                break

        # -- cross-base exponent merging: 2^x*3^x -> 6^x --------------------
        if self._merge_common_exponents:
            for _ in range(4):
                groups = {}
                for bk, (bt, exp) in powers.items():
                    if not self._is_pos_known(bt):
                        continue
                    if exp in (1, -1):
                        continue
                    groups.setdefault(exp, []).append(bk)
                merged_any = False
                for exp, bks in groups.items():
                    if len(bks) < 2:
                        continue
                    num = 1
                    symts = []
                    for bk in bks:
                        bt = powers[bk][0]
                        if bk[0] == 0:
                            num *= bt[1]
                        else:
                            symts.append(bt)
                    for bk in bks:
                        del powers[bk]
                    if num != 1:
                        symts = [self._rat_tree(num, 1)] + symts
                    base = symts[0] if symts else ("i", 1)
                    for nxt in symts[1:]:
                        base = ("m", base, nxt)
                    put(base, exp)
                    merged_any = True
                if not merged_any:
                    break

        # -- fold integer bases with integer exponents into the coefficient -
        for bk in list(powers):
            if bk[0] == 0:
                exp = powers[bk][1]
                if exp == 1:
                    mul_coeff(powers[bk][0][1], 1)
                    del powers[bk]
                elif exp == -1:
                    mul_coeff(1, powers[bk][0][1])
                    del powers[bk]
                elif exp.is_Integer:
                    v, ev = bk[1], int(exp)
                    if abs(v).bit_length() * max(1, abs(ev)) <= 256:
                        fv = Fraction(v) ** ev
                        mul_coeff(fv.numerator, fv.denominator)
                        del powers[bk]

        if coeff_p == 0:
            return ("i", 0)
        coeff_p, coeff_q = sign * coeff_p, coeff_q
        factors = []
        if (coeff_p, coeff_q) != (1, 1):
            factors.append(self._rat_tree(coeff_p, coeff_q))
        for bk in sorted(powers):
            bt, exp = powers[bk]
            if exp == 1:
                factors.append(bt)
            else:
                factors.append(("p", bt, self._s2t(exp)))
        factors.extend(others)
        factors.sort(key=self._key)
        if not factors:
            return self._rat_tree(coeff_p, coeff_q)
        tree = factors[0]
        for nxt in factors[1:]:
            tree = ("m", tree, nxt)
        return tree

    def _split_term_coeff(self, t):
        """Term tree -> (cp, cq, core) with term == (cp/cq) * core."""
        if t[0] == "m":
            cp, cq = 1, 1
            cores = []
            for f in self._mul_factors(t):
                if f[0] == "i":
                    cp *= f[1]
                elif f[0] == "p" and f[1][0] == "i" and f[2] == ("i", -1):
                    cq *= f[1][1]
                else:
                    cores.append(f)
            g = math.gcd(abs(cp), abs(cq)) or 1
            cp, cq = cp // g, cq // g
            if cq < 0:
                cp, cq = -cp, -cq
            if not cores:
                return cp, cq, ("i", 1)
            core = cores[0] if len(cores) == 1 else \
                ("m", cores[0], cores[1]) if len(cores) == 2 else \
                self._fold_mul(cores)
            return cp, cq, core
        return 1, 1, t

    def _fold_mul(self, trees):
        tree = trees[0]
        for nxt in trees[1:]:
            tree = ("m", tree, nxt)
        return tree

    def _norm_add(self, t):
        terms = []

        def flat(u):
            if u[0] == "a":
                flat(u[1])
                flat(u[2])
            else:
                terms.append(u)

        flat(t)
        rat = Fraction(0)
        groups = {}  # core key -> [cp, cq, core tree]
        for term in terms:
            nt = self._norm(term)
            try:
                v = self._t2s(nt)
            except Exception:
                v = None
            if v is not None and v.is_Number and v.is_real:
                rat += Fraction(int(v.p), int(v.q))
                continue
            cp, cq, core = self._split_term_coeff(nt)
            gk = self._key(core)
            if gk in groups:
                grp = groups[gk]
                grp[0] = grp[0] * cq + cp * grp[1]
                grp[1] = grp[1] * cq
                g = math.gcd(abs(grp[0]), abs(grp[1])) or 1
                grp[0] //= g
                grp[1] //= g
            else:
                groups[gk] = [cp, cq, core]
        out = []
        if rat != 0:
            out.append(self._rat_tree(rat.numerator, rat.denominator))
        for gk in sorted(groups):
            cp, cq, core = groups[gk]
            if cp == 0:
                continue
            if (cp, cq) == (1, 1):
                out.append(core)
            else:
                out.append(("m", self._rat_tree(cp, cq), core))
        if not out:
            return ("i", 0)
        out.sort(key=self._key)
        tree = out[0]
        for nxt in out[1:]:
            tree = ("a", tree, nxt)
        return tree

    @property
    def nl_encrypted(self):
        return self._format_nl(self._raw_root)

    @property
    def nl_fixed_point(self):
        self.reduce()
        return self._format_nl(self._fixed_root)

    @property
    def nl_irreducible(self):
        self.reduce()
        return self._format_nl(self._compact_root)

    @property
    def common(self):
        self.reduce()
        return self._format_common(self._compact_root)

    @property
    def stats(self):
        self.reduce()
        return {
            "dag_nodes": self._count,
            "memory_bytes": self._count * 24,
            "reduction_passes": self._passes,
        }

    def eval_numeric(self):
        self.reduce()
        try:
            return self._eval_node(self._compact_root)
        except OverflowError:
            dec_val = self._eval_node_decimal(self._compact_root)
            return float(dec_val)

    def __str__(self): return self.common
    def __repr__(self): return f"NLExpression('{self.common}')"

    def _combine(self, other, op):
        res = NLExpression(initial_capacity=max(self._count + 256, 1024))
        res._copy_from(self)
        res._is_reduced = False
        other_expr = other if isinstance(other, NLExpression) else NLExpression(other)
        right_id = res._import_subgraph(other_expr, other_expr._raw_root)
        if op == 'add':
            res._raw_root = res._alloc(self.OP_ADD, self._raw_root, right_id)
        elif op == 'sub':
            neg1 = res._alloc(self.OP_INT, -1, 0)
            neg_r = res._alloc(self.OP_MUL, neg1, right_id)
            res._raw_root = res._alloc(self.OP_ADD, self._raw_root, neg_r)
        elif op == 'mul':
            res._raw_root = res._alloc(self.OP_MUL, self._raw_root, right_id)
        elif op == 'div':
            neg1 = self._alloc(self.OP_INT, -1, 0)
            inv_r = res._alloc(self.OP_POW, right_id, neg1)
            res._raw_root = res._alloc(self.OP_MUL, self._raw_root, inv_r)
        elif op == 'pow':
            res._raw_root = res._alloc(self.OP_POW, self._raw_root, right_id)
        return res

    def __add__(self, other): return self._combine(other, 'add')
    def __sub__(self, other): return self._combine(other, 'sub')
    def __mul__(self, other): return self._combine(other, 'mul')
    def __truediv__(self, other): return self._combine(other, 'div')
    def __pow__(self, other): return self._combine(other, 'pow')

    def _format_nl(self, node_id):
        op, a1, a2 = self._table[node_id]
        if op == self.OP_INT: return str(a1)
        if op == self.OP_SYM: return self._id_to_sym[a1]
        if op == self.OP_POW: return f"({self._format_nl(a1)})^({self._format_nl(a2)})"
        if op == self.OP_MUL: return f"{self._format_nl(a1)} * {self._format_nl(a2)}"
        if op == self.OP_ADD: return f"({self._format_nl(a1)} + {self._format_nl(a2)})"

    def _format_common(self, node_id):
        op, a1, a2 = self._table[node_id]
        if op == self.OP_INT: return str(a1)
        if op == self.OP_SYM: return self._id_to_sym[a1]
        if op == self.OP_POW:
            ok_e, pe, qe = self._njit_extract_rational(self._table, self._count, a2)
            if self._table[a1, 0] == self.OP_INT and self._table[a1, 1] == -1 and ok_e and pe == 1 and qe == 2:
                return "i"
            if ok_e and qe != 1:
                return f"({self._format_common(a1)})^({pe}/{qe})"
            exp_str = self._format_common(a2)
            if self._table[a2, 0] in (self.OP_ADD, self.OP_MUL):
                exp_str = f"({exp_str})"
            return f"({self._format_common(a1)})^{exp_str}"
        if op == self.OP_MUL:
            s1, s2 = self._format_common(a1), self._format_common(a2)
            if s1 == "-1": return f"-{s2}"
            return f"{s1} * {s2}"
        if op == self.OP_ADD:
            return f"{self._format_common(a1)} + {self._format_common(a2)}"

    def _eval_node(self, node_id):
        op, a1, a2 = self._table[node_id]
        if op == self.OP_INT:
            return float(a1)
        if op == self.OP_POW:
            ok_e, pe, qe = self._njit_extract_rational(self._table, self._count, a2)
            if self._table[a1, 0] == self.OP_INT and self._table[a1, 1] == -1 and ok_e and pe == 1 and qe == 2:
                return 1.0j
            base_val = self._eval_node(a1)
            exp_val = (pe / qe) if ok_e else self._eval_node(a2)
            if isinstance(base_val, (int, float)) and base_val < 0 and ok_e:
                E, O = nl_eval_base_neg1_power(Fraction(int(pe), int(qe)))
                return (abs(base_val) ** (pe / qe)) * complex(E, O)
            return base_val ** exp_val
        if op == self.OP_MUL:
            return self._eval_node(a1) * self._eval_node(a2)
        if op == self.OP_ADD:
            return self._eval_node(a1) + self._eval_node(a2)
        raise ValueError(f"Cannot numerically evaluate symbolic variable '{self._id_to_sym[a1]}'.")

    def _eval_node_decimal(self, node_id) -> Decimal:
        """High-range Decimal fallback when intermediate powers exceed float64 (1e308)."""
        op, a1, a2 = self._table[node_id]
        if op == self.OP_INT:
            return Decimal(int(a1))
        if op == self.OP_POW:
            ok_e, pe, qe = self._njit_extract_rational(self._table, self._count, a2)
            base_d = self._eval_node_decimal(a1)
            exp_d = (Decimal(int(pe)) / Decimal(int(qe))) if ok_e else self._eval_node_decimal(a2)
            return base_d ** exp_d
        if op == self.OP_MUL:
            return self._eval_node_decimal(a1) * self._eval_node_decimal(a2)
        if op == self.OP_ADD:
            return self._eval_node_decimal(a1) + self._eval_node_decimal(a2)
        raise ValueError(f"Cannot numerically evaluate symbolic variable '{self._id_to_sym[a1]}'.")

    @property
    def sympy_raw(self):
        import sympy as sp
        return self._to_sympy_node(self._raw_root, sp, raw=True)

    @property
    def sympy(self):
        import sympy as sp
        self.reduce()
        return self._to_sympy_node(self._compact_root, sp, raw=False)

    def _to_sympy_node(self, node_id, sp, raw=False):
        op, a1, a2 = self._table[node_id]
        if op == self.OP_INT:
            return sp.Integer(int(a1))
        if op == self.OP_SYM:
            return sp.Symbol(self._id_to_sym[a1])
        if op == self.OP_POW:
            if not raw:
                ok_e, pe, qe = self._njit_extract_rational(self._table, self._count, a2)
                if self._table[a1, 0] == self.OP_INT and self._table[a1, 1] == -1 and ok_e and pe == 1 and qe == 2:
                    return sp.I
                if ok_e:
                    return sp.Pow(self._to_sympy_node(a1, sp, raw), sp.Rational(int(pe), int(qe)), evaluate=False)
            return sp.Pow(self._to_sympy_node(a1, sp, raw), self._to_sympy_node(a2, sp, raw), evaluate=False)
        if op == self.OP_MUL:
            return sp.Mul(self._to_sympy_node(a1, sp, raw), self._to_sympy_node(a2, sp, raw), evaluate=False)
        if op == self.OP_ADD:
            return sp.Add(self._to_sympy_node(a1, sp, raw), self._to_sympy_node(a2, sp, raw), evaluate=False)


# ==============================================================================
# VERIFICATION SUITE: NLExpression v3.2 + EXACT RATIONAL e^x SYMBOLIC PROOF
# ==============================================================================

def run_nlexpression_v32_and_exact_e_proof():
    print(f"NLExpression v3.2 | Numba @njit active: {NUMBA_AVAILABLE}")
    print("=" * 112)

    # Full v3.1 regression test suite
    tests = [
        ("(((7^(1/93))^46)^(1/23))^93", "49", 49.0),
        ("(root(13^5, 7) * root(13^23, 7)) / root(13^7, 7)", "2197", 2197.0),
        ("root(sqrt(-1), 17)^51", "-i", -1.0j),
        ("((3*i)^5 * root(i, 3)^6) / (i^3)", "243", 243.0),
        ("((3*i)^5 * root(i, 3)^6) / (i^2)", "243 * i", 243.0j),
        ("((5^(1/19))^(19/37))^(74/3)", "(5)^(2/3)", 5.0 ** (2.0 / 3.0)),
    ]
    for eq_str, expected_common, expected_val in tests:
        expr = NLExpression(eq_str)
        val = expr.eval_numeric()
        assert expr.common == expected_common, f"Mismatch: {expr.common} != {expected_common}"
        assert abs(val - expected_val) < 1e-15, f"Numeric mismatch: {val} != {expected_val}"

    a = NLExpression("root(13^5, 7)")
    b = NLExpression("root(13^23, 7)")
    c = NLExpression("root(13^7, 7)")
    combined = (a * b) / c
    assert combined.common == "2197" and combined.eval_numeric() == 2197.0
    print("All v3.1 Regression Tests & Operator Overloading: PASSED 100%!")

    M = 10  # Shared grid M = 10 (where unit step 1/10 has base 21 * 19^-1)
    print("\n" + "=" * 112)
    print("NLEXPRESSION v3.2 SYMBOLIC PROOF: 100% EXACT IDENTITIES THAT RAW math.exp(x) CAN NEVER ACHIEVE")
    print("  Representing e^x on grid M=10 as NLExpression: (2M + 1)^(x*M) * (2M - 1)^(-x*M)")
    print("=" * 112)

    # 1. Show the NLExpression representations for x = 0.1, 0.2, 0.3
    e_01 = NLExpression.rational_exp(Fraction(1, 10), M_grid=M)
    e_02 = NLExpression.rational_exp(Fraction(2, 10), M_grid=M)
    e_03 = NLExpression.rational_exp(Fraction(3, 10), M_grid=M)
    e_neg03 = NLExpression.rational_exp(Fraction(-3, 10), M_grid=M)

    print("\n[1] NLExpression Symbolic Representations (Grid M = 10):")
    print(f"  • E(0.1)   nl_fixed_point : {e_01.nl_fixed_point:<30} | common : {e_01.common}")
    print(f"  • E(0.2)   nl_fixed_point : {e_02.nl_fixed_point:<30} | common : {e_02.common}")
    print(f"  • E(0.3)   nl_fixed_point : {e_03.nl_fixed_point:<30} | common : {e_03.common}")
    print(f"  • E(-0.3)  nl_fixed_point : {e_neg03.nl_fixed_point:<30} | common : {e_neg03.common}")

    # 2. Test 1: Multiplicative Round-Trip & 7-Step Accumulation
    print("\n" + "-" * 112)
    print("[2] TEST 1 — MULTIPLICATIVE ROUND-TRIP: E(1/70)^7 == E(0.1) AND E(0.1)*E(0.2)*E(-0.3) == 1")
    nl_prod_03 = (e_01 * e_02).reduce()
    nl_roundtrip = (e_01 * e_02 * e_neg03).reduce()

    e_1_70 = NLExpression.rational_exp(Fraction(1, 70), M_grid=M)
    nl_7_steps = (e_1_70 ** 7).reduce()
    raw_7_steps_err = abs((math.exp(1.0 / 70.0) ** 7) - math.exp(0.1))

    print(f"  • Raw (math.exp(1/70)**7) - math.exp(0.1) Error         : {raw_7_steps_err:.3e}  (Floating-point drift!)")
    print(f"  • Sub-Step Radical E(1/70) on M=10 Grid                 : {e_1_70.common}")
    print(f"  • NLExpression (E(1/70)^7).common                       : {nl_7_steps.common} == {e_01.common} (EXACT!)")
    print(f"  • NLExpression (E(0.1) * E(0.2)).common                 : {nl_prod_03.common} == {e_03.common} (EXACT!)")
    print(f"  • NLExpression (E(0.1) * E(0.2) * E(-0.3)).common       : {nl_roundtrip.common}  (100% EXACT INTEGER 1!)")
    assert nl_7_steps.common == e_01.common
    assert nl_prod_03.common == e_03.common
    assert nl_roundtrip.common == "1"

    # 3. Test 2: Exact Fractional Roots (E(0.3))^(1/3) -> E(0.1) EVEN AFTER E(0.3) WAS REDUCED TO 9261 * 6859^-1!
    print("\n" + "-" * 112)
    print("[3] TEST 2 — EXACT FRACTIONAL ROOTS IN v3.2: (E(0.3))^(1/3) -> E(0.1) AND (E(0.05))^2 -> E(0.1)")
    cube_root_03 = (e_03 ** NLExpression("3^(-1)")).reduce()
    e_005 = NLExpression.rational_exp(Fraction(1, 20), M_grid=M)
    recombined_01 = (e_005 * e_005).reduce()

    raw_7throot_err = abs((math.exp(0.7) ** (1.0 / 7.0)) - math.exp(0.1))
    print(f"  • Raw (math.exp(0.7)**(1/7)) - math.exp(0.1) Error      : {raw_7throot_err:.3e}  (Floating-point drift!)")
    print(f"  • v3.2 (E(0.3)^(3^-1)).common from folded 9261*6859^-1  : {cube_root_03.common} == {e_01.common} (EXACT!)")
    print(f"  • Half-Step Radical E(0.05) on M=10 Grid                : {e_005.common}  (nl: {e_005.nl_fixed_point})")
    print(f"  • NLExpression (E(0.05) * E(0.05)).common               : {recombined_01.common} == {e_01.common} (EXACT!)")
    assert cube_root_03.common == e_01.common
    assert recombined_01.common == e_01.common

    # 4. Test 3: Hyperbolic Conservation C(x)^2 - S(x)^2 == 1 (Both Rational and Unreduced Radical!)
    print("\n" + "-" * 112)
    print("[4] TEST 3 — HYPERBOLIC CONSERVATION LAW: C(x)^2 - S(x)^2 == 1 (EVEN WITH UNREDUCED RADICALS!)")
    C_03, S_03 = NLExpression.rational_cosh_sinh(Fraction(3, 10), M_grid=M)
    hyperbolic_diff_sq = (C_03 * C_03 - S_03 * S_03).reduce()

    C_005, S_005 = NLExpression.rational_cosh_sinh(Fraction(1, 20), M_grid=M)
    hyperbolic_radical_sq = (C_005 * C_005 - S_005 * S_005).reduce()

    raw_hyp_err = abs((math.cosh(2.5) ** 2 - math.sinh(2.5) ** 2) - 1.0)
    print(f"  • Raw math.cosh(2.5)**2 - math.sinh(2.5)**2 - 1.0 Err   : {raw_hyp_err:.3e}  (Floating-point drift!)")
    print(f"  • NLExpression C(0.3)={C_03.common}, S(0.3)={S_03.common} -> C^2 - S^2 : {hyperbolic_diff_sq.common}  (EXACT 1!)")
    print(f"  • Radical C(0.05)                                       : {C_005.common}")
    print(f"  • Radical S(0.05)                                       : {S_005.common}")
    print(f"  • NLExpression Radical (C(0.05)^2 - S(0.05)^2).common   : {hyperbolic_radical_sq.common}  (Radicals cancel to EXACT 1!)")
    assert hyperbolic_diff_sq.common == "1"
    assert hyperbolic_radical_sq.common == "1"

    # 5. Test 4: High-Grid M = 1,000,000 Symbolic Cancellation + 16-Digit Numeric Match
    print("\n" + "-" * 112)
    print("[5] TEST 4 — HIGH-RESOLUTION GRID (M = 1,000,000): 16-DIGIT PRECISION + O(1) SYMBOLIC CANCELLATION")
    M_high = 1_000_000
    e_01_high = NLExpression.rational_exp(Fraction(1, 10), M_grid=M_high)
    e_02_high = NLExpression.rational_exp(Fraction(2, 10), M_grid=M_high)
    e_neg03_high = NLExpression.rational_exp(Fraction(-3, 10), M_grid=M_high)

    high_cancel = (e_01_high * e_02_high * e_neg03_high).reduce()
    val_01_high = float(e_01_high.eval_numeric())
    num_diff = abs(val_01_high - math.exp(0.1))

    print(f"  • High-Grid E(0.1) Expression      : {e_01_high.nl_fixed_point}")
    print(f"  • Symbolic (E(0.1)*E(0.2)*E(-0.3)) : {high_cancel.common}  (Passes: {high_cancel.stats['reduction_passes']}, Nodes: {high_cancel.stats['dag_nodes']})")
    print(f"  • Numeric Eval vs math.exp(0.1)    : {val_01_high:.16f} vs {math.exp(0.1):.16f} (Diff = {num_diff:.2e})")
    assert high_cancel.common == "1"
    print("=" * 112)
    print("ALL NLEXPRESSION v3.2 SYMBOLIC & NUMERIC TESTS PASSED 100%!")


if __name__ == "__main__":
    run_nlexpression_v32_and_exact_e_proof()
