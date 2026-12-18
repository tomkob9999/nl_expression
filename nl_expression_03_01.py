"""Portable, Safe, Numba-Accelerated NL Algebra Class (NLExpression v3.1).

Fixes Numba TypingError by:
1. Binding @njit kernels via closure so Numba never looks up a Python class type.
2. Making all @njit graph passes 100% iterative (bottom-up topological order
   guaranteed by DAG allocation order: children always have index < parent!).
3. O(1) incremental rational tracking, single-pass vertical flattening on product
   powers (A * B)^x, full [0, 1) fractional window normalization on base -1,
   distributivity of OP_MUL over OP_ADD, and like-term cancellation in OP_ADD.
"""
import ast
import math
import numpy as np
import sympy as sp
from fractions import Fraction


try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorator(func): return func
        return decorator if not args or not callable(args[0]) else args[0]


def _compile_nl_kernels():
    """Amended @njit DAG reduction kernels:
    1. O(1) incremental rational tracking.
    2. Single-pass vertical flattening on product powers (A * B)^x.
    3. Full [0, 1) fractional window normalization on base -1 (so (-1)^(-1/2) -> -i).
    4. Distributivity of OP_MUL over OP_ADD, rational folding, and OP_ADD like-term cancellation.
    """
    @njit
    def njit_gcd(a, b):
        a, b = abs(a), abs(b)
        while b != 0:
            a, b = b, a % b
        return a if a != 0 else 1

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

                    # Amended: normalize whenever p < 0 or p >= q so (-1)^(-1/2) -> -1 * (-1)^(1/2)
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

                # Distribute multiplication over addition: A * (B + C) -> A*B + A*C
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
                        # Amended: normalize whenever pe < 0 or pe >= qe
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
                    # Sort terms by core node id for canonical ordering across expressions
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
    """Portable, self-contained NL Algebra class backed by iterative @njit kernels."""
    OP_INT = 0
    OP_SYM = 1
    OP_POW = 2
    OP_MUL = 3
    OP_ADD = 4

    # Bind compiled @njit kernels as static methods
    _njit_alloc_node, _njit_reduce_graph, _njit_extract_rational = map(
        staticmethod, _compile_nl_kernels()
    )

    def __init__(self, expr=None, initial_capacity=2048):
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
                self._sym_to_id[name] = sid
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
        self._is_reduced = True
        return self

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
        return self._eval_node(self._compact_root)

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
            neg1 = res._alloc(self.OP_INT, -1, 0)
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
            return f"({self._format_common(a1)})^{self._format_common(a2)}"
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


if __name__ == "__main__":
    print(f"NLExpression Portable Class | Numba @njit active: {NUMBA_AVAILABLE}")
    print("=" * 78)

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
        st = expr.stats

        print(f"\nInput Equation   : {eq_str}")
        print(f"NL Encrypted DAG : {expr.nl_encrypted}")
        print(f"NL Fixed Point   : {expr.nl_fixed_point}")
        print(f"Common Output    : {expr.common}  (Nodes: {st['dag_nodes']}, Bytes: {st['memory_bytes']}, Passes: {st['reduction_passes']})")
        print(f"Numeric Result   : {val!r}")

        print(f"SymPy Display    : {expr.sympy}  |  LaTeX: {sp.latex(expr.sympy)}")

        assert expr.common == expected_common, f"Mismatch: {expr.common} != {expected_common}"
        assert abs(val - expected_val) < 1e-15, f"Numeric mismatch: {val} != {expected_val}"

    a = NLExpression("root(13^5, 7)")
    b = NLExpression("root(13^23, 7)")
    c = NLExpression("root(13^7, 7)")
    combined = (a * b) / c
    assert combined.common == "2197" and combined.eval_numeric() == 2197.0
    print("\nOperator Overloading Test ((a * b) / c) ->", combined.common, "| Passed!")
    print("=" * 78)
    print("ALL VERIFICATION TESTS PASSED!")

    # Hairy equation test: combines symbolic powers, nested roots of -1,
    # unreduced prime fractional roots, and complex base quotients
    hairy_str = (
        "(((2 + 3*i)^(1/7))^28 / ((2 + 3*i)^(1/7))^14) "
        "+ ((5^(1/19))^(38/3)) * (root(i, 9)^15) "
        "+ ((x^(3/11))^22) / (x^4)"
    )
    hairy_expr = NLExpression(hairy_str)
    print("\n" + "=" * 78)
    print("HAIRY EQUATION DISPLAY TEST")
    print("=" * 78)
    print(f"Input Equation   : {hairy_str}")
    print(f"NL Encrypted DAG : {hairy_expr.nl_encrypted}")
    print(f"NL Fixed Point   : {hairy_expr.nl_fixed_point}")
    print(f"Common Output    : {hairy_expr.common}")
    print(f"SymPy Display    : {hairy_expr.sympy}")
    print(f"SymPy Pretty     :\n{sp.pretty(hairy_expr.sympy, use_unicode=True)}")
    print(f"SymPy LaTeX      : {sp.latex(hairy_expr.sympy)}")
    display(hairy_expr.sympy)
